#!/usr/bin/env python3
"""Test the USB reader and the anchor calibration with tractor-common's fake USB data.

tractor-common ships ``tools/usb_samples/usb_samples.json``: fake master-anchor
traffic built from anchors and wearables at known positions, framed exactly the
way the firmware frames it (COBS + CRC, cut into 64-byte USB packets). Each
scenario lists every message with its decoded fields and the true distances,
so we can check our code against it without any hardware.

This script feeds that data through the app's ``UsbSource`` in place of the
serial port and checks, in three parts:

  1. USB   framing and parsing: for every scenario, are the right frames
           decoded, in order, with the right payloads and fields? Are the bad
           frames dropped? Does build_frame() produce the bytes the master
           anchor expects?
  2. TYPES UsbSource.cal_samples() and range_records(): how many AnchorCalRaw
           and TrackerReport objects come out, and do their numbers match?
  3. CAL   calibration: turn the survey into the six anchor-to-anchor
           distances and the anchor layout with a small reference version of
           the math, compare with the true layout, and then call the app's own
           twr.message_distance_m() and calibration.calibrate() and compare
           them too (they are reported as "not written yet" while they still
           return None).

Run it from the TrActor-App folder:

    python scripts/check_usb_samples.py \
        --samples ../tractor-common/tools/usb_samples/usb_samples.json \
        --usb-source path/to/usb_source.py

Options: --app PATH (TrActor-App folder, default: this script's parent's
parent), --only usb|types|cal, -v (print every mismatch, not just the first
few). Needs: pyserial, cobs, numpy (the app's own dependencies).

Exit code 0 if every check passed, 1 if any failed. Nothing here talks to real
hardware or changes any file.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Same numbers as the JSON's "constants" and "distance_formula".
DTU_PER_S = 63_897_600_000
C = 299_792_458.0
MISSED = 0xFFFFFFFF
ANCHOR_IDS = ("MA", "A1", "A2", "A3")   # MA is the origin, A1 sets +x


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

class Report:
    """Collects PASS / FAIL / INFO lines and counts failures."""

    def __init__(self, verbose: bool):
        self.verbose = verbose
        self.failures = 0

    def section(self, title: str):
        print("\n" + "=" * 72 + "\n" + title + "\n" + "=" * 72)

    def ok(self, msg: str):
        print("  PASS  " + msg)

    def fail(self, msg: str, details: list[str] | None = None):
        self.failures += 1
        print("  FAIL  " + msg)
        for d in (details or [])[: None if self.verbose else 5]:
            print("          " + d)
        if details and not self.verbose and len(details) > 5:
            print("          ... %d more (run with -v to see all)" % (len(details) - 5))

    def info(self, msg: str):
        print("  info  " + msg)

    def check(self, cond: bool, msg: str, details: list[str] | None = None):
        if cond:
            self.ok(msg)
        else:
            self.fail(msg, details)
        return cond


class StreamEnded(Exception):
    """Raised by FakeSerial when every sample packet has been read."""


class FakeSerial:
    """Stands in for serial.Serial: hands out the sample's 64-byte USB packets.

    read() returns one USB packet at a time, the way bytes arrive from the
    bulk IN endpoint. Once they run out it raises StreamEnded, because
    UsbSource.read_frames() would otherwise wait forever for more.
    Everything written is kept in .written.
    """

    def __init__(self, packets: list[bytes]):
        self.packets = list(packets)
        self.written = bytearray()
        self.timeout = 0.2
        self.dtr = True
        self.is_open = True

    @property
    def in_waiting(self) -> int:
        return len(self.packets[0]) if self.packets else 0

    def read(self, n: int = 1) -> bytes:
        if not self.packets:
            raise StreamEnded
        p = self.packets.pop(0)
        if n < len(p):
            self.packets.insert(0, p[n:])
            p = p[:n]
        return p

    def write(self, data: bytes) -> int:
        self.written += data
        return len(data)

    def open(self):
        pass

    def close(self):
        pass


def packets_of(scenario: dict) -> list[bytes]:
    return [bytes.fromhex(h) for h in scenario["ma_to_laptop_stream"]["usb_packets"]]


def new_source(UsbSource, packets: list[bytes]):
    src = UsbSource("fake")
    src.ser = FakeSerial(packets)
    return src


def drain(gen, limit: int = 100_000) -> list:
    """Collect everything a generator yields until the fake stream runs out."""
    out = []
    try:
        for item in gen:
            out.append(item)
            if len(out) >= limit:
                break
    except StreamEnded:
        pass
    return out


def tof_distance_m(tround1: float, treply1: float, timesync: float) -> float | None:
    """Reference distance for one exchange (the JSON's distance_formula)."""
    if tround1 == MISSED or (isinstance(tround1, float) and math.isnan(tround1)):
        return None
    tof = (tround1 - treply1 * (1 - timesync / 2 ** 26)) / 2
    return C * tof / DTU_PER_S


def median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def scenario(data: dict, sid: str) -> dict:
    return next(s for s in data["scenarios"] if s["id"] == sid)


# ---------------------------------------------------------------------------
# Part 1: USB framing and parsing
# ---------------------------------------------------------------------------

def entry_tuple(e: dict) -> tuple:
    return (e["addr"], e["tround1"], e["treply1"], e["timesync"])


def check_fields(src, mtype: int, payload: bytes, fields: dict) -> list[str]:
    """Compare UsbSource's parse_* output with the JSON's decoded fields."""
    errs = []
    if mtype == 0x82:
        ini, seq, responders = src.parse_survey(payload)
        if (ini, seq) != (fields["initiator"], fields["seq"]):
            errs.append("SURVEY RAW head %r != %r" % ((ini, seq), (fields["initiator"], fields["seq"])))
        want = [entry_tuple(e) for e in fields["responders"]]
        if [tuple(r) for r in responders] != want:
            errs.append("SURVEY RAW responders %r != %r" % (responders, want))
    elif mtype == 0x84:
        sf, w, anchors, imu, bat = src.parse_range(payload)
        want_imu = (fields["accel_x"], fields["accel_z"], fields["gyro_y"],
                    fields["mag_x_mG"], fields["mag_y_mG"], fields["mag_z_mG"])
        if (sf, w, bat) != (fields["superframe"], fields["addr"], fields["battery"]):
            errs.append("RANGE RECORD superframe/addr/battery %r != %r"
                        % ((sf, w, bat), (fields["superframe"], fields["addr"], fields["battery"])))
        if [tuple(a) for a in anchors] != [entry_tuple(e) for e in fields["anchors"]]:
            errs.append("RANGE RECORD anchors differ (sf %d)" % fields["superframe"])
        if tuple(imu) != want_imu:
            errs.append("RANGE RECORD IMU %r != %r" % (imu, want_imu))
    elif mtype == 0x81:
        src.parse_anchors_ready(payload)
        for a in fields["anchors"]:
            got = src.anchorNames.get(a["addr"])
            if got != a["addr_name"]:
                errs.append("ANCHORS READY: 0x%04X named %r, expected %r" % (a["addr"], got, a["addr_name"]))
    return errs


def part_usb(data: dict, UsbSource, rep: Report):
    rep.section("PART 1  USB framing and parsing (UsbSource.read_frames / parse_*)")
    for sc in data["scenarios"]:
        exp = sc.get("expected")
        if not exp:
            continue
        print("\n  -- %s: %s" % (sc["id"], sc["title"]))
        src = new_source(UsbSource, packets_of(sc))
        frames = drain(src.read_frames())
        got_types = ["0x%02X" % t for t, _ in frames]
        want_types = [t.upper().replace("0X", "0x") for t in exp["decoded_types"]]

        diff = []
        if got_types != want_types:
            for i in range(max(len(got_types), len(want_types))):
                g = got_types[i] if i < len(got_types) else "-"
                w = want_types[i] if i < len(want_types) else "-"
                if g != w:
                    diff.append("frame %d: got %s, expected %s" % (i, g, w))
        rep.check(not diff, "%d frames decoded, types and order match" % len(frames), diff)
        rep.check(src.badFrames == exp["bad_frames"],
                  "bad frames dropped: %d (expected %d)" % (src.badFrames, exp["bad_frames"]))

        # Payloads and fields, matched in order against the good MA->laptop frames.
        good = [m for m in sc["messages"]
                if m["dir"] == "MA->laptop" and m["type"] and "CRC fails" not in m.get("note", "")]
        perrs, ferrs = [], []
        for (t, payload), m in zip(frames, good):
            if payload.hex(" ") != m["payload_hex"]:
                perrs.append("%s at t=%sms: payload differs" % (m["type_name"], m["t_ms"]))
                continue
            try:
                ferrs += check_fields(src, t, payload, m["fields"])
            except Exception as e:  # a parser that crashes is a failure, not a script error
                ferrs.append("%s parser raised %s: %s" % (m["type_name"], type(e).__name__, e))
        rep.check(not perrs, "payload bytes match", perrs)
        if any(t in (0x81, 0x82, 0x84) for t, _ in frames):
            rep.check(not ferrs, "parse_survey / parse_range / parse_anchors_ready fields match", ferrs)
        for m in sc["messages"]:
            if m.get("note") and m["dir"] == "MA->laptop" and rep.verbose:
                rep.info("sample note: " + m["note"])

    # Laptop -> master anchor: every frame we would send must match byte for byte.
    print("\n  -- sending side: build_frame() vs the samples' laptop->MA wire bytes")
    src = UsbSource("fake")
    errs, n = [], 0
    for sc in data["scenarios"]:
        for m in sc["messages"]:
            if m["dir"] != "laptop->MA":
                continue
            n += 1
            got = src.build_frame(int(m["type"], 16), bytes.fromhex(m["payload_hex"]))
            if got.hex(" ") != m["wire_hex"]:
                errs.append("%s %s (%s): got %s" % (sc["id"], m["type_name"], m.get("note", ""), got.hex(" ")))
    rep.check(not errs, "%d laptop->MA frames built byte for byte" % n, errs)


# ---------------------------------------------------------------------------
# Part 2: data types out of UsbSource
# ---------------------------------------------------------------------------

def part_types(data: dict, UsbSource, rep: Report):
    rep.section("PART 2  Data types (UsbSource.cal_samples / range_records)")

    # Calibration: in real use the laptop opens the port (ANCHORS READY arrives
    # first, so names are known), then the survey streams in.
    stream = packets_of(scenario(data, "connect")) + packets_of(scenario(data, "startup_survey"))
    survey = scenario(data, "startup_survey")
    n_raw = sum(1 for m in survey["messages"] if m["type"] == "0x82")
    n_per = data["constants"]["survey_n_per_initiator"]

    src = new_source(UsbSource, stream)
    cal = drain(src.cal_samples())
    sent = bytes(src.ser.written)
    rep.check(sent == src.build_frame(0x01), "cal_samples() sends START CALIBRATION first")
    rep.info("survey has %d SURVEY RAW frames (%d per initiator); cal_samples() yielded %d AnchorCalRaw"
             % (n_raw, n_per, len(cal)))

    # Each SURVEY RAW holds 3 measurements; count how many made it into AnchorCalRaw.
    kept = 0
    for c in cal:
        for f in c.__dataclass_fields__:
            t = getattr(c, f)
            if not math.isnan(t[2]):
                kept += 1
    total = n_raw * 3
    rep.check(kept >= total - 3,  # one R1 in the survey is a deliberate miss
              "measurements kept in AnchorCalRaw: %d of %d" % (kept, total),
              ["The survey sends all %d frames from A1, then all from A2, then A3, then MA. "
               "Grouping 'one frame per initiator = one round' overwrites the same initiator's "
               "entry %d times, so most exchanges are lost. Group by the k-th frame of each "
               "initiator, or keep every exchange in a list instead." % (n_per, n_per - 1)]
              if kept < total - 3 else None)
    missed_seen = any(getattr(c, f)[2] == MISSED for c in cal for f in c.__dataclass_fields__)
    rep.info("the deliberately missed R1 (A2 -> A3, Tround1 0xFFFFFFFF) is %s"
             % ("passed through as 4294967295.0: the calibration code must skip it"
                if missed_seen else "not in the yielded samples"))

    # Tracking.
    track = scenario(data, "tracking")
    src = new_source(UsbSource, packets_of(scenario(data, "connect")) + packets_of(track))
    reports = drain(src.range_records())
    want = [m["fields"] for m in track["messages"] if m["type"] == "0x84"]
    rep.check(len(reports) == len(want), "range_records() yielded %d TrackerReport (expected %d)"
              % (len(reports), len(want)))
    errs = []
    for r, f in zip(reports, want):
        if r.superframe != f["superframe"]:
            errs.append("superframe %r != %r" % (r.superframe, f["superframe"]))
        names = [a.anchorName for a in r.anchors]
        if names != [e["addr_name"] for e in f["anchors"]]:
            errs.append("sf %d anchor names %r != %r" % (f["superframe"], names,
                                                         [e["addr_name"] for e in f["anchors"]]))
        for a, e in zip(r.anchors, f["anchors"]):
            if (a.tround1, a.treply1, a.timesync) != (e["tround1"], e["treply1"], e["timesync"]):
                errs.append("sf %d %s timestamps differ" % (f["superframe"], e["addr_name"]))
        if r.battery != f["battery"]:
            errs.append("sf %d battery %r != %r" % (f["superframe"], r.battery, f["battery"]))
    rep.check(not errs, "TrackerReport fields match the samples", errs)

    # Ranging math on the tracking data, using the reference formula.
    truth = {(t["superframe"], t["addr"]): t["true_distance_m"] for t in track["truth"]["wearables"]}
    worst = 0.0
    for f in want:
        td = truth.get((f["superframe"], f["addr"]))
        for e in f["anchors"]:
            d = tof_distance_m(e["tround1"], e["treply1"], e["timesync"])
            if td and d is not None:
                worst = max(worst, abs(d - td[e["addr_name"]]))
    rep.info("reference ToF formula on tracking data: worst error vs truth %.3f m "
             "(noise is ~%.2f m)" % (worst, data["constants"]["range_noise_m"]))
    return cal


# ---------------------------------------------------------------------------
# Part 3: calibration
# ---------------------------------------------------------------------------

def mds_layout(D, ids):
    """Reference solve: classical MDS, then MA at origin, A1 on +x, ccw winding."""
    import numpy as np
    n = len(ids)
    D2 = np.asarray(D) ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:2]
    X = V[:, idx] * np.sqrt(np.maximum(w[idx], 0))
    return align(X)


def align(X, winding: str = "ccw"):
    import numpy as np
    X = np.asarray(X, float) - np.asarray(X, float)[0]
    ang = math.atan2(X[1, 1], X[1, 0])
    R = np.array([[math.cos(-ang), -math.sin(-ang)], [math.sin(-ang), math.cos(-ang)]])
    X = X @ R.T
    area = 0.5 * sum(X[i, 0] * X[(i + 1) % len(X), 1] - X[(i + 1) % len(X), 0] * X[i, 1]
                     for i in range(len(X)))
    if (area < 0) == (winding == "ccw"):
        X[:, 1] *= -1
    return X


def part_cal(data: dict, cal_samples: list | None, app_dir: Path, rep: Report):
    import numpy as np
    rep.section("PART 3  Calibration (survey -> 6 distances -> anchor layout)")

    survey = scenario(data, "startup_survey")
    truth = survey["truth"]

    # 3a. Every exchange in the survey, straight from the samples' decoded fields.
    per_dir: dict[tuple[str, str], list[float]] = {}
    skipped = 0
    for m in survey["messages"]:
        if m["type"] != "0x82":
            continue
        ini = m["fields"]["initiator_name"]
        for e in m["fields"]["responders"]:
            d = tof_distance_m(e["tround1"], e["treply1"], e["timesync"])
            if d is None:
                skipped += 1
                continue
            per_dir.setdefault((ini, e["addr_name"]), []).append(d)
    rep.info("reference math: %d directions, %d samples, %d missed R1 skipped"
             % (len(per_dir), sum(map(len, per_dir.values())), skipped))

    # 3b. Six pair distances: median of each direction, then the mean of both.
    pairs = {}
    print("\n        pair    a->b (m)  b->a (m)  gap (m)   distance  truth    error")
    for i, a in enumerate(ANCHOR_IDS):
        for b in ANCHOR_IDS[i + 1:]:
            ab, ba = median(per_dir[(a, b)]), median(per_dir[(b, a)])
            d = (ab + ba) / 2
            key = "-".join(sorted((a, b), key=lambda x: ("A1", "A2", "A3", "MA").index(x)))
            t = truth["true_pair_distance_m"][key]
            pairs[(a, b)] = d
            print("        %-6s  %8.3f  %8.3f  %7.3f   %8.3f  %7.3f  %+6.3f"
                  % (a + "-" + b, ab, ba, abs(ab - ba), d, t, d - t))
    worst = max(abs(pairs[(a, b)] - truth["true_pair_distance_m"][
        "-".join(sorted((a, b), key=lambda x: ("A1", "A2", "A3", "MA").index(x)))]) for a, b in pairs)
    rep.check(worst < 0.05, "reference pair distances within 5 cm of truth (worst %.3f m)" % worst)

    # 3c. Layout, in the app's frame (MA origin, A1 on +x, ccw).
    n = len(ANCHOR_IDS)
    D = np.zeros((n, n))
    for (a, b), d in pairs.items():
        i, j = ANCHOR_IDS.index(a), ANCHOR_IDS.index(b)
        D[i, j] = D[j, i] = d
    solved = mds_layout(D, ANCHOR_IDS)
    true_xy = align([truth["anchor_positions_m"][k][:2] for k in ANCHOR_IDS])
    print("\n        anchor   solved (x, y) m      expected (x, y) m")
    for k, s, t in zip(ANCHOR_IDS, solved, true_xy):
        print("        %-6s  (%6.3f, %6.3f)     (%6.3f, %6.3f)" % (k, s[0], s[1], t[0], t[1]))
    err = float(np.max(np.linalg.norm(solved - true_xy, axis=1)))
    rep.check(err < 0.10, "reference layout within 10 cm of the true layout (worst %.3f m)" % err)

    # 3d. The app's own code, where it exists yet.
    print("\n  -- the app's own calibration code (tractor/twr.py, tractor/calibration/)")
    sys.path.insert(0, str(app_dir))
    try:
        from tractor import twr
        from tractor.types import AnchorMessage
    except Exception as ex:
        twr = None
        rep.fail("tractor/twr.py can't be imported: %s: %s" % (type(ex).__name__, ex))
    try:
        if twr is None:
            raise LookupError
        e = survey["messages"][0]["fields"]["responders"][0]
        msg = AnchorMessage(e["addr_name"], float(e["tround1"]), float(e["treply1"]), float(e["timesync"]))
        got = twr.message_distance_m(msg)
        want = tof_distance_m(e["tround1"], e["treply1"], e["timesync"])
        if got is None:
            rep.info("twr.message_distance_m() returns None: not written yet. "
                     "For the first survey exchange (A1 -> A2) it should give %.4f m." % want)
        else:
            rep.check(abs(got - want) < 1e-3, "twr.message_distance_m() = %.4f m (reference %.4f m)"
                      % (got, want))
        mmsg = AnchorMessage("A3", float(MISSED), 0.0, 0.0)
        if got is not None:
            rep.check(twr.message_distance_m(mmsg) is None,
                      "twr.message_distance_m() returns None for a missed R1 (Tround1 0xFFFFFFFF)")
    except LookupError:
        pass
    except Exception as ex:
        rep.fail("calling twr.message_distance_m() raised %s: %s" % (type(ex).__name__, ex))

    try:
        from tractor.calibration import calibrate
        result = calibrate(cal_samples or [])
        if result is None:
            rep.info("calibration.calibrate() returns None: not written yet. When it works, "
                     "result.coords should match the 'expected' column above within ~10 cm.")
        else:
            coords = getattr(result, "coords", None)
            if coords is None:
                rep.fail("calibrate() finished=%r with no coords; warnings: %r"
                         % (getattr(result, "finished", None), getattr(result, "warnings", None)))
            else:
                worst = max(math.dist(coords.relativePositions[k], true_xy[i])
                            for i, k in enumerate(ANCHOR_IDS))
                rep.check(worst < 0.10, "calibrate() layout within 10 cm of truth (worst %.3f m)" % worst)
    except Exception as ex:
        rep.fail("calling calibration.calibrate() raised %s: %s" % (type(ex).__name__, ex))


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=Path,
                    default=HERE.parent.parent / "tractor-common/tools/usb_samples/usb_samples.json",
                    help="usb_samples.json from tractor-common")
    ap.add_argument("--app", type=Path, default=HERE.parent, help="TrActor-App folder")
    ap.add_argument("--usb-source", type=Path, default=None,
                    help="file with the UsbSource class (default: tractor/usb_source.py in --app)")
    ap.add_argument("--only", choices=("usb", "types", "cal"))
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    usb_path = args.usb_source or args.app / "tractor" / "usb_source.py"
    for label, p in (("--samples", args.samples), ("--usb-source", usb_path), ("--app", args.app / "tractor")):
        if not p.exists():
            sys.exit("Can't find %s (%s). Pass its path with %s." % (p, label, label))

    sys.path.insert(0, str(args.app))
    data = json.loads(args.samples.read_text())
    UsbSource = load_module(usb_path, "usb_source").UsbSource
    rep = Report(args.verbose)
    print("Samples:   %s\nUsbSource: %s\nApp:       %s" % (args.samples, usb_path, args.app))
    print(data["about"])

    cal = None
    if args.only in (None, "usb"):
        part_usb(data, UsbSource, rep)
    if args.only in (None, "types", "cal"):
        cal = part_types(data, UsbSource, rep) if args.only != "cal" else None
    if args.only in (None, "cal"):
        if cal is None:
            src = new_source(UsbSource, packets_of(scenario(data, "connect"))
                             + packets_of(scenario(data, "startup_survey")))
            cal = drain(src.cal_samples())
        part_cal(data, cal, args.app, rep)

    print("\n" + ("All checks passed." if rep.failures == 0 else "%d check(s) failed." % rep.failures))
    return 0 if rep.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
