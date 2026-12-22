# Author: Delia Jasper
# Updated: 2026-12-21

"""Hardware test runner for the EKF (one script for every test session).

Records come live from the master anchor (--port COM5, or auto-detected by
its USB IDs if --port is left out) or from a saved log (--replay
logs/xxx.jsonl). Live runs are ALWAYS saved to logs/<time>.jsonl (one
TrackerReport per line, every wearable) so they can be replayed later with
different settings (config.toml). Anchor positions come from a tape-measured
file (--anchors, default anchors_measured.toml), not self-calibration, so
calibration errors don't mix into the tracking results.

A live run ends after --seconds of the chosen wearable's superframes, on
Ctrl-C, or when the master anchor goes quiet / is unplugged; the results so
far are printed in every case.

Modes:
    static     tag sitting on a tape-measured spot: per-anchor range error and
               filter position error, PASS/FAIL against --pass-cm
    live       print the position while walking (about 2 Hz)
    imu-still  wearable lying still: mean / std of TrackerReport.imu (already SI),
               for [ekf] imu_bias_* (mean) and imu_*_sigma (std)

Examples (run from the repo root):
    python scripts/hw_test.py static --port COM5 --truth 4.0 3.0 --seconds 30
    python scripts/hw_test.py static --replay logs/20261201-140000.jsonl --truth 4.0 3.0
    python scripts/hw_test.py live --port COM5
    python scripts/hw_test.py imu-still --seconds 60
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tractor.exceptions import SourceError, TractorError  # noqa: E402
from tractor.sources import UsbSource  # noqa: E402
from tractor.startup import load_tracker  # noqa: E402
from tractor.tracking.tracker import Tracker  # noqa: E402
from tractor.types import AnchorMessage, TrackerReport  # noqa: E402

BAUDRATE = 115200   # ignored by USB CDC-ACM, but serial.Serial needs a value


# ---------------------------------------------------------------- logs

def report_to_json(r: TrackerReport) -> str:
    """One TrackerReport -> one JSON line (NaN is written as NaN)."""
    return json.dumps(dataclasses.asdict(r))


def report_from_json(line: str) -> TrackerReport:
    """Inverse of report_to_json."""
    d = json.loads(line)
    return TrackerReport(
        superframe=int(d["superframe"]),
        wearableName=str(d["wearableName"]),
        anchors=tuple(AnchorMessage(**a) for a in d["anchors"]),  # type: ignore[arg-type]
        imu=tuple(float(v) for v in d["imu"]),                    # type: ignore[arg-type]
        mag=tuple(float(v) for v in d["mag"]),                    # type: ignore[arg-type]
        battery=int(d["battery"]),
    )


def save_records(records: Iterable[TrackerReport], path: Path) -> Iterator[TrackerReport]:
    """Pass records through unchanged, writing each to ``path`` (JSONL) as it goes.

    Each line is flushed at once, so the log survives a crash or Ctrl-C.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(report_to_json(r) + "\n")
            f.flush()
            yield r


def replay_records(path: str | Path) -> Iterator[TrackerReport]:
    """TrackerReports from a log written by save_records (blank lines skipped)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield report_from_json(line)


# ---------------------------------------------------------------- record streams

def until_source_stops(records: Iterable[TrackerReport]) -> Iterator[TrackerReport]:
    """End the stream quietly when the master anchor goes quiet or away, or on
    Ctrl-C, so the session's results are still printed instead of lost in a
    traceback."""
    try:
        yield from records
    except SourceError as e:
        print(f"\nstream ended: {e}")
    except KeyboardInterrupt:
        print("\nstopped (Ctrl-C)")


def open_usb(args) -> UsbSource:
    """Open the master anchor and wait until it has named all four anchors."""
    port = args.port or UsbSource.find_port()
    usb = UsbSource(port, BAUDRATE)
    usb.openPort()
    print(f"master anchor on {port}, waiting for ANCHORS READY ...")
    try:
        usb.wait_for_anchors()
    except TractorError:
        usb.closePort()
        raise
    return usb


def only_wearable(records: Iterable[TrackerReport], name: str | None) -> Iterator[TrackerReport]:
    """Keep one wearable (the first one heard if name is None)."""
    for r in records:
        if name is None:
            name = r.wearableName
            print(f"wearable: {name}")
        if r.wearableName == name:
            yield r


# ---------------------------------------------------------------- modes

def cmd_static(args, tracker: Tracker, records) -> bool:
    """Per-anchor range error and position error for a tag on a known spot. True = PASS."""
    truth = np.array(args.truth)
    anchors = tracker.layout
    true_r = {a: float(np.linalg.norm(truth - anchors.xy(a))) for a in anchors.ids}
    ranges: dict[str, list[float]] = {a: [] for a in anchors.ids}
    errors, rejected, n = [], {a: 0 for a in anchors.ids}, 0
    for rec in records:
        n += 1
        for a, d in tracker.ranges_from_record(rec).items():
            ranges[a].append(d)
        est = tracker.process(rec)
        if est is None:
            continue
        for a in tracker.filters[rec.wearableName].rejected:
            rejected[a] += 1
        errors.append(np.hypot(est.x - truth[0], est.y - truth[1]))
    if n == 0:
        sys.exit("no records")

    print(f"\n{n} records, truth = ({truth[0]:.3f}, {truth[1]:.3f})")
    print(f"{'anchor':<7}{'true m':>8}{'mean m':>9}{'bias cm':>9}{'std cm':>8}{'missed':>8}{'rejected':>9}")
    for a in anchors.ids:
        r = np.array(ranges[a])
        if len(r):
            print(f"{a:<7}{true_r[a]:8.3f}{r.mean():9.3f}{(r.mean() - true_r[a]) * 100:9.1f}"
                  f"{r.std() * 100:8.1f}{n - len(r):8d}{rejected[a]:9d}")
        else:
            print(f"{a:<7}{true_r[a]:8.3f}   never heard")
    print("  bias  -> constant per anchor: antenna delay (config.toml [ranging] antenna_delay_m)")
    print("          grows with distance:  TWR formula / timesync sign (twr.message_distance_m)")
    print("  std   -> round up and use as [ekf] range_sigma_m")

    warm = int(1.0 / tracker.config.ekf.superframe_period_s)   # skip the first second
    e = np.array(errors[warm:])
    restarts = sum(f.restarts for f in tracker.filters.values())
    if len(e) == 0:
        print("\nfilter never produced a settled estimate (fewer than 3 anchors heard?)")
        return False
    rms = float(np.sqrt(np.mean(e**2)))
    print(f"\nposition error over {len(e)} estimates: mean {e.mean()*100:.1f} cm, RMS {rms*100:.1f} cm, "
          f"95% {np.percentile(e, 95)*100:.1f} cm, max {e.max()*100:.1f} cm, restarts {restarts}")
    ok = rms * 100 < args.pass_cm and restarts == 0
    print(f"{'PASS' if ok else 'FAIL'} (RMS < {args.pass_cm} cm and no restarts)")
    return ok


def cmd_live(args, tracker: Tracker, records) -> bool:
    """Print every 5th estimate (2 Hz at 10 Hz superframes)."""
    for i, est in enumerate(tracker.run(records)):
        if i % 5 == 0:
            f = tracker.filters[est.wearable]
            print(f"{est.wearable} sf={est.superframe:5d}  x={est.x:6.2f}  y={est.y:6.2f}  "
                  f"used={','.join(est.anchors_used):<14} rejected={','.join(f.rejected) or '-'}"
                  f"{'  RESTART' if est.restarted else ''}")
    return True


def cmd_imu_still(args, tracker: Tracker, records) -> bool:
    """Mean / std of each IMU channel for a wearable lying still."""
    rows = np.array([r.imu for r in records])
    if len(rows) == 0:
        sys.exit("no records")
    print(f"\n{len(rows)} samples (m/s^2, m/s^2, rad/s)")
    for name, col in zip(("accel x", "accel y", "gyro z"), rows.T):
        print(f"  {name:<8} mean {col.mean(): .5f}   std {col.std():.5f}")
    print("  mean -> config.toml [ekf] imu_bias_ax_mps2 / imu_bias_ay_mps2 / imu_bias_w_rps"
          "     std -> imu_accel_sigma_mps2 / imu_gyro_sigma_rps")
    return True


MODES = {"static": cmd_static, "live": cmd_live, "imu-still": cmd_imu_still}


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=list(MODES))
    p.add_argument("--port", help="serial port of the master anchor, e.g. COM5 (default: find it by USB ID)")
    p.add_argument("--replay", help="replay a saved .jsonl log instead of live data")
    p.add_argument("--anchors", default="anchors_measured.toml", help="tape-measured anchor positions")
    p.add_argument("--config", default="config.toml")
    p.add_argument("--wearable", help="wearable name to use (default: first one heard)")
    p.add_argument("--seconds", type=float, default=None,
                   help="stop after this many seconds of the wearable's superframes "
                        "(default 30 for live static / imu-still, unlimited otherwise)")
    p.add_argument("--idle-timeout", type=float, default=2.0,
                   help="live: end the run if the master anchor sends nothing for this long (s)")
    p.add_argument("--log-dir", default="logs", help="live: where to save the session log")
    p.add_argument("--truth", type=float, nargs=2, metavar=("X", "Y"), help="static: true tag position (m)")
    p.add_argument("--pass-cm", type=float, default=10.0, help="static: RMS pass threshold")
    args = p.parse_args(argv)
    if args.mode == "static" and args.truth is None:
        p.error("static needs --truth X Y")
    if args.mode != "live" and args.seconds is None and not args.replay:
        args.seconds = 30.0
    return args


def main(argv=None) -> int:
    """Run one session. Returns the exit code: 0 = ran (and PASS in static mode)."""
    args = parse_args(argv)
    tracker = load_tracker(args.config, args.anchors)
    config = tracker.config
    print(f"anchors: {tracker.layout.relativePositions}   use_imu={config.ekf.use_imu}")

    usb = None
    if args.replay:
        records: Iterable[TrackerReport] = replay_records(args.replay)
    else:
        try:
            usb = open_usb(args)
        except TractorError as e:
            print(f"could not start: {e}")
            return 2
        log = Path(args.log_dir) / time.strftime("%Y%m%d-%H%M%S.jsonl")
        print(f"logging to {log}")
        records = save_records(until_source_stops(usb.range_records(idle_timeout=args.idle_timeout)), log)

    records = only_wearable(records, args.wearable)
    if args.seconds:
        # One record per superframe for the chosen wearable.
        records = islice(records, int(round(args.seconds / config.ekf.superframe_period_s)))
    try:
        ok = MODES[args.mode](args, tracker, records)
    except KeyboardInterrupt:
        print("\nstopped")
        ok = True
    finally:
        if usb is not None:
            usb.closePort()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
