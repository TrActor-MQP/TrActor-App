# Author: Delia Jasper
# Updated: 2026-11-28

"""Hardware test runner for the EKF (one script for every test session).

Records come live from the master anchor (--port COM5) or from a saved log
(--replay logs/xxx.jsonl). Live runs are ALWAYS saved to logs/<time>.jsonl so
they can be replayed later with different settings (config.toml).

Modes:
    static     tag sitting on a tape-measured spot: per-anchor range error and
               filter position error, PASS/FAIL against --pass-cm
    live       print the position while walking (about 2 Hz)
    imu-still  wearable lying still: mean / std of the IMU, for [ekf] imu_bias_* and imu_*_sigma

Examples (run from the repo root):
    python scripts/hw_test.py static --port COM5 --truth 4.0 3.0 --seconds 30
    python scripts/hw_test.py static --replay logs/20261201-1400.jsonl --truth 4.0 3.0
    python scripts/hw_test.py live --port COM5
    python scripts/hw_test.py imu-still --port COM5 --seconds 60
"""

from __future__ import annotations

import argparse
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tractor.sources import LogSource, UsbSource, save_records  # noqa: E402
from tractor.startup import load_tracker  # noqa: E402
from tractor.tracking.tracker import Tracker  # noqa: E402


def open_records(args, config):
    """Iterator of TrackerReports, from a log or live (live is logged and time-limited)."""
    if args.replay:
        return LogSource(args.replay).range_records()
    if not args.port:
        sys.exit("Give --port COM5 (live) or --replay file.jsonl")
    usb = UsbSource(args.port)
    if not hasattr(usb, "range_records"):
        sys.exit("UsbSource.range_records() isn't implemented on this branch yet (USB parser branch).")
    log = Path("logs") / time.strftime("%Y%m%d-%H%M%S.jsonl")
    print(f"logging to {log}")
    records = save_records(usb.range_records(), log)  # type: ignore[attr-defined]
    if args.seconds:
        # Stop after this many superframes (x number of wearables heard is fine for 1 wearable).
        records = islice(records, int(args.seconds / config.ekf.superframe_period_s))
    return records


def only_wearable(records, name):
    """Keep one wearable (the first one heard if name is None)."""
    for r in records:
        if name is None:
            name = r.wearableName
            print(f"wearable: {name}")
        if r.wearableName == name:
            yield r


def cmd_static(args, tracker: Tracker, records) -> None:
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

    warm = max(int(1.0 / tracker.config.ekf.superframe_period_s), 0)   # skip the first second
    e = np.array(errors[warm:])
    restarts = sum(f.restarts for f in tracker.filters.values())
    if len(e) == 0:
        print("\nfilter never produced a settled estimate (fewer than 3 anchors heard?)")
        return
    rms = float(np.sqrt(np.mean(e**2)))
    print(f"\nposition error over {len(e)} estimates: mean {e.mean()*100:.1f} cm, RMS {rms*100:.1f} cm, "
          f"95% {np.percentile(e, 95)*100:.1f} cm, max {e.max()*100:.1f} cm, restarts {restarts}")
    ok = rms * 100 < args.pass_cm and restarts == 0
    print(f"{'PASS' if ok else 'FAIL'} (RMS < {args.pass_cm} cm and no restarts)")


def cmd_live(args, tracker: Tracker, records) -> None:
    for i, est in enumerate(tracker.run(records)):
        if i % 5 == 0:
            f = tracker.filters[est.wearable]
            print(f"{est.wearable} sf={est.superframe:5d}  x={est.x:6.2f}  y={est.y:6.2f}  "
                  f"used={','.join(est.anchors_used):<14} rejected={','.join(f.rejected) or '-'}"
                  f"{'  RESTART' if est.restarted else ''}")


def cmd_imu_still(args, tracker: Tracker, records) -> None:
    rows = np.array([[r.accel[0], r.accel[1], r.gyro[2]] for r in records])
    if len(rows) == 0:
        sys.exit("no records")
    print(f"\n{len(rows)} samples (raw firmware units; convert to m/s^2 and rad/s before using)")
    for name, col in zip(("accel x", "accel y", "gyro z"), rows.T):
        print(f"  {name:<8} mean {col.mean(): .5f}   std {col.std():.5f}")
    print("  mean -> config.toml [ekf] imu_bias_ax_mps2 / imu_bias_ay_mps2 / imu_bias_w_rps"
          "     std -> imu_accel_sigma_mps2 / imu_gyro_sigma_rps")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["static", "live", "imu-still"])
    p.add_argument("--port", help="serial port of the master anchor, e.g. COM5")
    p.add_argument("--replay", help="replay a saved .jsonl log instead of live data")
    p.add_argument("--anchors", default="anchors_measured.toml", help="tape-measured anchor positions")
    p.add_argument("--config", default="config.toml")
    p.add_argument("--wearable", help="wearable name to use (default: first one heard)")
    p.add_argument("--seconds", type=float, default=None, help="live: stop after this long")
    p.add_argument("--truth", type=float, nargs=2, metavar=("X", "Y"), help="static: true tag position (m)")
    p.add_argument("--pass-cm", type=float, default=10.0, help="static: RMS pass threshold")
    args = p.parse_args()
    if args.mode == "static" and args.truth is None:
        p.error("static needs --truth X Y")
    if args.mode != "live" and args.seconds is None and not args.replay:
        args.seconds = 30.0

    tracker = load_tracker(args.config, args.anchors)
    config = tracker.config
    print(f"anchors: {tracker.layout.relativePositions}   use_imu={config.ekf.use_imu}")
    records = only_wearable(open_records(args, config), args.wearable)
    try:
        {"static": cmd_static, "live": cmd_live, "imu-still": cmd_imu_still}[args.mode](args, tracker, records)
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
