"""Real-time tracking: TrackerReports in, PositionEstimates out, as the app runs it.

Ground truth comes from a walking simulator that is physically consistent
(the IMU reads exactly the motion the positions show), unlike a hand-made
stream. Reports go through the real TWR inversion (make_report) and the real
Tracker -> EKF path, at 10 Hz superframes.

AXES (TEST-ONLY): the board isn't built, so which board axis is "forward" is
unknown. Reports carry IMU in packet order (accelX, accelY, gyroZ) using the
recorded fixture's convention (X right, Z forward, gyro Y = CCW yaw rate), and
the `remap_axes` fixture adapts that for the filter here only. The real
imu_from_report is untouched.

Noise matrices are the PLACEHOLDER config defaults (EKFConfig), not tuned.
"""

import math
import time

import numpy as np
import pytest

from tractor.config import TractorConfig
from tractor.exceptions import NoDataError
from tractor.tracking import tracker as tracker_mod
from tractor.tracking.ekf import EKF
from tractor.tracking.tracker import Tracker
from tractor.types import AnchorCoordinates, TrackerReport

from test_tracker_sim import ANCHORS, make_msg, make_report
from usb_fakes import CONNECT, SCENARIOS, source_for, stream

T = 0.1
RANGE_NOISE = 0.03          # simulator: m
ACCEL_NOISE = 0.05          # simulator: m/s^2
GYRO_NOISE = 0.005          # simulator: rad/s


# ---------------------------------------------------------------- simulator

def walk(segments, start=(5.0, 4.0), heading=0.0, sub=100):
    """Walk a path of (duration s, forward accel m/s^2, yaw rate rad/s) segments.

    Integrated finely (sub steps per superframe), sampled every T. Returns
    one dict per superframe: position, heading (CCW from +x), and the body-frame
    IMU the walker feels: forward accel, left accel (v * w), yaw rate.
    """
    x, y = start
    th, v = heading, 0.0
    out = []
    h = T / sub
    for dur, a_fwd, w in segments:
        for _ in range(round(dur / T)):
            out.append(dict(pos=(x, y), theta=th, a_fwd=a_fwd if v > 0 or a_fwd > 0 else 0.0,
                            a_left=v * w, w=w))
            for _ in range(sub):
                v = max(0.0, v + a_fwd * h)
                x += v * math.cos(th) * h
                y += v * math.sin(th) * h
                th += w * h
    return out


R_CIRCLE = 1.5
LAP = 2 * math.pi * R_CIRCLE      # s per lap at 1 m/s
FIGURE_EIGHT = [
    (1.0, 0.0, 0.0),              # stand still
    (1.0, 1.0, 0.0),              # speed up to 1 m/s
    (LAP, 0.0, 1 / R_CIRCLE),     # left loop
    (LAP, 0.0, -1 / R_CIRCLE),    # right loop
    (1.0, -1.0, 0.0),             # stop
    (2.0, 0.0, 0.0),              # stand
    (1.0, 1.0, 0.0),
    (LAP / 2, 0.0, 1 / R_CIRCLE), # half loop
    (1.0, -1.0, 0.0),
]


def packet_imu(s, rng):
    """Body IMU -> packet order with the fixture's board axes (X right, Z fwd, gyro Y)."""
    return (-s["a_left"] + rng.normal(0, ACCEL_NOISE),
            s["a_fwd"] + rng.normal(0, ACCEL_NOISE),
            s["w"] + rng.normal(0, GYRO_NOISE))


def report(sf, pos, rng, missed=(), wearable="W1", imu=(0.0, 0.0, 0.0), bias=None) -> TrackerReport:
    """Like make_report, plus a per-anchor range bias in m (NLOS: signal took a longer path)."""
    msgs = []
    for a in ANCHORS.ids:
        d = float(np.hypot(*(np.asarray(pos) - ANCHORS.xy(a)))) + rng.normal(0, RANGE_NOISE)
        d += (bias or {}).get(a, 0.0)
        msgs.append(make_msg(a, None if a in missed else d))
    return TrackerReport(sf % 65536, wearable, tuple(msgs), imu, (0.0, 0.0, 0.0), 100)  # type: ignore[arg-type]


def reports(path, seed=0, sf0=0, wearable="W1", missed=lambda k: (), drop=lambda k: False,
            bias=lambda k: {}):
    rng = np.random.default_rng(seed)
    for k, s in enumerate(path):
        if drop(k):
            continue
        yield k, report(sf0 + k, s["pos"], rng, missed(k), wearable, packet_imu(s, rng), bias(k))


def run(path, cfg=None, **kw):
    """Feed a path through a Tracker. Returns (tracker, [(k, estimate)])."""
    tr = Tracker(ANCHORS, cfg or TractorConfig())
    out = []
    for k, rep in reports(path, **kw):
        est = tr.process(rep)
        if est is not None:
            out.append((k, est))
    return tr, out


def rms(path, ests, skip=20):
    e = [math.hypot(est.x - path[k]["pos"][0], est.y - path[k]["pos"][1]) for k, est in ests if k >= skip]
    return math.sqrt(sum(v * v for v in e) / len(e))


def heading_err(path, ests, skip=20):
    e = [abs((est.theta - path[k]["theta"] + math.pi) % (2 * math.pi) - math.pi) for k, est in ests if k >= skip]
    return math.degrees(sum(e) / len(e))


def imu_cfg(on=True):
    cfg = TractorConfig()
    cfg.ekf.use_imu = on
    return cfg


@pytest.fixture
def remap_axes(monkeypatch):
    """TEST-ONLY axis fix: filter wants (forward, left, CCW yaw) = (Z, -X, gyro Y)."""
    monkeypatch.setattr(tracker_mod, "imu_from_report", lambda r: [r.imu[1], -r.imu[0], r.imu[2]])


@pytest.fixture
def known_heading(monkeypatch):
    """Start every new track at a given heading (the filter itself starts at 0)."""
    orig = EKF.start

    def set_heading(theta):
        def start(self, ranges, theta0=theta):
            orig(self, ranges, theta0)
        monkeypatch.setattr(EKF, "start", start)
    return set_heading


PATH = walk(FIGURE_EIGHT)


# ---------------------------------------------------------------- simulator

def test_simulator_is_self_consistent():
    """The walker moves forward, turns at the commanded rate, and feels v * w sideways."""
    p = walk([(1.0, 1.0, 0.0), (3.0, 0.0, 0.5)], start=(2.0, 2.0))
    assert p[-1]["pos"][0] > 2.0 and p[-1]["theta"] == pytest.approx(0.5 * 2.9)
    assert p[15]["a_left"] == pytest.approx(1.0 * 0.5)


# ---------------------------------------------------------------- accuracy

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_uwb_only_tracks_figure_eight(seed):
    tr, ests = run(PATH, imu_cfg(False), seed=seed)
    assert len(ests) == len(PATH)
    assert rms(PATH, ests) < 0.06
    assert tr.filters["W1"].restarts == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_imu_with_correct_axes_and_heading_is_no_worse(remap_axes, known_heading, seed):
    known_heading(PATH[0]["theta"])
    _, uwb = run(PATH, imu_cfg(False), seed=seed)
    tr, both = run(PATH, imu_cfg(True), seed=seed)
    assert rms(PATH, both) <= rms(PATH, uwb) * 1.05
    assert heading_err(PATH, both) < 10        # IMU keeps the heading
    assert tr.filters["W1"].restarts == 0


@pytest.mark.parametrize("outage", [range(205, 225), range(230, 250)], ids=["stopping", "starting"])
def test_imu_carries_track_through_anchor_outage(remap_axes, known_heading, outage):
    """2 s with only one anchor heard while the actor stops / starts walking.

    UWB-only can't see the change in speed and drifts (~1-2 m); the IMU feels it.
    """
    known_heading(PATH[0]["theta"])
    missed = lambda k: ("A1", "A2", "A3") if k in outage else ()     # noqa: E731
    errs = {}
    for on in (False, True):
        _, ests = run(PATH, imu_cfg(on), seed=4, missed=missed)
        errs[on] = max(math.hypot(e.x - PATH[k]["pos"][0], e.y - PATH[k]["pos"][1])
                       for k, e in ests if k in outage)
    assert errs[True] < 0.15
    assert errs[True] < errs[False] / 3


def test_rotated_axes_are_absorbed_by_heading(known_heading):
    """Raw packet order is the body frame turned 90 deg: theta settles 90 deg off and
    position is still fine. (Why the hardware axes check can't rely on position alone.)"""
    known_heading(PATH[0]["theta"])
    _, uwb = run(PATH, imu_cfg(False), seed=0)
    _, raw = run(PATH, imu_cfg(True), seed=0)
    assert rms(PATH, raw) <= rms(PATH, uwb)
    assert heading_err(PATH, raw) == pytest.approx(90, abs=10)


def test_mirrored_axes_break_tracking(monkeypatch, known_heading):
    """A flipped gyro sign (mirrored frame) can't be absorbed: tracking falls apart.
    Hardware bring-up must confirm the gyro sign before use_imu is turned on."""
    known_heading(PATH[0]["theta"])
    monkeypatch.setattr(tracker_mod, "imu_from_report", lambda r: [r.imu[1], r.imu[0], -r.imu[2]])
    _, uwb = run(PATH, imu_cfg(False), seed=0)
    _, mirrored = run(PATH, imu_cfg(True), seed=0)
    assert rms(PATH, mirrored) > 5 * rms(PATH, uwb)


@pytest.mark.xfail(strict=True, reason="FINALIZE: tracks start at theta=0 and heading is only "
                   "weakly observable, so with an unknown starting heading the IMU makes tracking "
                   "worse. Needs a heading initialization (e.g. magnetometer or first velocity).")
def test_imu_with_unknown_starting_heading_is_no_worse(remap_axes):
    path = walk(FIGURE_EIGHT, heading=2.5)
    _, uwb = run(path, imu_cfg(False), seed=0)
    _, both = run(path, imu_cfg(True), seed=0)
    assert rms(path, both) <= rms(path, uwb) * 1.05


# ---------------------------------------------------------------- real-time robustness

def test_dropped_superframes_and_wrap(remap_axes, known_heading):
    known_heading(PATH[0]["theta"])
    rng = np.random.default_rng(7)
    drops = {k for k in range(5, len(PATH)) if rng.random() < 0.25}
    tr, ests = run(PATH, imu_cfg(True), sf0=65536 - 50, drop=lambda k: k in drops)
    assert rms(PATH, ests) < 0.08
    assert tr.filters["W1"].restarts == 0


def test_burst_of_drops_under_max_gap_does_not_restart():
    tr, ests = run(PATH, imu_cfg(False), drop=lambda k: 100 <= k < 108)   # 0.9 s gap
    assert tr.filters["W1"].restarts == 0
    after = [(k, e) for k, e in ests if k >= 108]
    assert rms(PATH, after[:1], skip=0) < 0.5         # first fix after the gap is sane
    assert rms(PATH, after[5:], skip=0) < 0.08


def test_gap_over_max_gap_restarts_cleanly():
    tr, ests = run(PATH, imu_cfg(False), drop=lambda k: 100 <= k < 115)   # 1.5 s gap
    first = next(e for k, e in ests if k >= 115)
    assert first.restarted and tr.filters["W1"].restarts == 1
    assert rms(PATH, [(k, e) for k, e in ests if k >= 115], skip=0) < 0.08


def test_track_waits_for_three_anchors():
    _, ests = run(PATH[:40], imu_cfg(False), missed=lambda k: ("A1", "A2") if k < 10 else ())
    assert ests[0][0] == 10                           # no estimate from 2 anchors alone


def test_nlos_anchor_is_rejected_and_track_holds():
    """A2 reads 1.5 m long (blocked) for 3 s: ignored, track stays accurate."""
    tr, ests = run(PATH, imu_cfg(False), bias=lambda k: {"A2": 1.5} if 80 <= k < 110 else {})
    hit = [(k, e) for k, e in ests if 80 <= k < 110]
    assert all("A2" not in e.anchors_used for _, e in hit)
    assert rms(PATH, hit, skip=0) < 0.08
    assert tr.filters["W1"].restarts == 0


def test_small_nlos_bias_is_bounded():
    """A 0.4 m bias is under nlos_threshold_m so it's used; error must stay bounded."""
    _, ests = run(PATH, imu_cfg(False), bias=lambda k: {"A2": 0.4} if 80 <= k < 110 else {})
    hit = [(k, e) for k, e in ests if 80 <= k < 110]
    assert rms(PATH, hit, skip=0) < 0.35


def test_lost_track_recovers_by_restart():
    """The tag 'teleports' (e.g. wrong record routed): all ranges rejected -> restart."""
    jump = walk([(2.0, 0.0, 0.0)], start=(2.0, 2.0)) + walk([(4.0, 0.0, 0.0)], start=(8.0, 6.0))
    tr, ests = run(jump, imu_cfg(False))
    assert tr.filters["W1"].restarts >= 1
    assert rms(jump, [(k, e) for k, e in ests if k >= 35], skip=0) < 0.05


def test_late_record_restarts_instead_of_corrupting():
    tr = Tracker(ANCHORS, imu_cfg(False))
    rng = np.random.default_rng(0)
    for k in range(30):
        tr.process(make_report(k, PATH[k]["pos"], rng, RANGE_NOISE))
    late = tr.process(make_report(10, PATH[10]["pos"], rng, RANGE_NOISE))     # arrives out of order
    assert late is not None and late.restarted
    assert math.hypot(late.x - PATH[10]["pos"][0], late.y - PATH[10]["pos"][1]) < 0.1


def test_nan_imu_and_nan_range_are_ignored(remap_axes, known_heading):
    known_heading(PATH[0]["theta"])
    tr = Tracker(ANCHORS, imu_cfg(True))
    rng = np.random.default_rng(0)
    for k, s in enumerate(PATH[:100]):
        imu = (math.nan, 0.0, 0.0) if k % 5 == 0 else packet_imu(s, rng)
        est = tr.process(make_report(k, s["pos"], rng, RANGE_NOISE, imu=imu))
    f = tr.filters["W1"]
    assert np.all(np.isfinite(f.x)) and np.all(np.isfinite(f.sigma))
    assert math.hypot(est.x - PATH[99]["pos"][0], est.y - PATH[99]["pos"][1]) < 0.1


def test_many_wearables_are_independent():
    tr = Tracker(ANCHORS, imu_cfg(False))
    paths = {f"W{i}": walk(FIGURE_EIGHT, start=(3.0 + 0.2 * i, 3.0 + 0.1 * i), heading=0.3 * i)
             for i in range(1, 9)}
    gens = {w: reports(p, seed=i, sf0=0, wearable=w) for i, (w, p) in enumerate(paths.items())}
    errs = {w: [] for w in paths}
    for _ in range(len(PATH)):
        for w, g in gens.items():
            k, rep = next(g)
            est = tr.process(rep)
            if est is not None and k > 20:
                errs[w].append(math.hypot(est.x - paths[w][k]["pos"][0], est.y - paths[w][k]["pos"][1]))
    for w, e in errs.items():
        assert math.sqrt(np.mean(np.square(e))) < 0.06, w


def test_long_session_stays_stable(remap_axes, known_heading):
    """10 minutes of walking and standing: no drift, no blow-up, covariance healthy."""
    known_heading(0.0)
    path = walk(FIGURE_EIGHT * 13)[:6000]
    tr, ests = run(path, imu_cfg(True), seed=9, missed=lambda k: ("A3",) if k % 17 == 0 else ())
    f = tr.filters["W1"]
    assert rms(path, ests[-600:], skip=0) < 0.06        # last minute as good as the first
    P = f.sigma
    assert np.allclose(P, P.T) and np.linalg.eigvalsh(P).min() > 0
    assert f.restarts == 0


# ---------------------------------------------------------------- timing budget

def test_keeps_up_with_23_wearables_at_10_hz(remap_axes):
    """Every superframe (100 ms) may bring 23 records: must process them well inside that."""
    tr = Tracker(ANCHORS, imu_cfg(True))
    names = [f"W{i}" for i in range(1, 24)]
    gens = {w: reports(PATH, seed=i, wearable=w) for i, w in enumerate(names)}
    frame_times = []
    for _ in range(100):
        t0 = time.perf_counter()
        for g in gens.values():
            tr.process(next(g)[1])
        frame_times.append(time.perf_counter() - t0)
    frame_times = sorted(frame_times[5:])              # skip warm-up
    assert frame_times[len(frame_times) // 2] < 0.025  # median: < 25 % of the budget
    assert frame_times[-1] < 0.1                       # worst case: still inside 100 ms


# ---------------------------------------------------------------- recorded USB stream

def usb_records():
    src = source_for(CONNECT + stream("tracking"))
    src.wait_for_anchors()
    out = []
    with pytest.raises(NoDataError):
        for r in src.range_records(idle_timeout=0.2, first_record_timeout=0.2):
            out.append(r)
    return out


def test_usb_stream_end_to_end(remap_axes, known_heading):
    """Recorded firmware stream -> UsbSource -> Tracker. W1 walks a physically
    consistent circle; W2's recording reverses instantly (no IMU spike), so
    only its UWB-only result is scored."""
    truth = SCENARIOS["tracking"]["truth"]
    layout = AnchorCoordinates({k: tuple(v[:2]) for k, v in truth["anchor_positions_m"].items()})
    tp = {(w["superframe"], w["name"]): w for w in truth["wearables"]}
    recs = usb_records()

    def score(use_imu, theta0):
        known_heading(theta0)
        cfg = imu_cfg(use_imu)
        cfg.ranging.height_offset_m = 2.0 - 1.2
        tr = Tracker(layout, cfg)
        errs: dict[str, list[float]] = {}
        for est in tr.run(recs):
            t = tp[(est.superframe, est.wearable)]["position_m"]
            errs.setdefault(est.wearable, []).append(math.hypot(est.x - t[0], est.y - t[1]))
        return {w: math.sqrt(np.mean(np.square(e))) for w, e in errs.items()}, tr

    w1_heading = math.radians(90 - tp[(95, "W1")]["heading_deg"])   # fixture: deg CW from +y
    uwb, tr = score(False, 0.0)
    imu, _ = score(True, w1_heading)
    assert sum(len(f.rejected) for f in tr.filters.values()) == 0
    assert uwb["W1"] < 0.05 and uwb["W2"] < 0.08
    assert imu["W1"] <= uwb["W1"]
