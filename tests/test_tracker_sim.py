"""Tracker + TWR pipeline on synthetic TrackerReports (no hardware needed).

Reports are built by inverting the TWR formula in twr.message_distance_m, so
these tests check the plumbing (timing -> ranges -> dt -> EKF -> estimate),
not that the formula matches the real firmware (that's the static hardware test).
"""

import numpy as np
import pytest

from tractor import twr
from tractor.config import TractorConfig
from tractor.constants import DW_TIME_OFFSET, MISSED_REPLY, SPEED_OF_LIGHT, TIMESYNC_SCALE
from tractor.sources import LogSource, save_records
from tractor.tracking.tracker import Tracker
from tractor.types import AnchorCoordinates, AnchorMessage, TrackerReport

ANCHORS = AnchorCoordinates({"MA": (0.0, 0.0), "A1": (10.0, 0.0), "A2": (10.0, 8.0), "A3": (0.0, 8.0)})
TREPLY_TICKS = 300e-6 / DW_TIME_OFFSET  # ~300 us reply delay


def make_msg(anchor: str, d: float | None, timesync: float = 0.0) -> AnchorMessage:
    """AnchorMessage whose TWR math gives distance d (None -> missed reply)."""
    if d is None:
        return AnchorMessage(anchor, float(MISSED_REPLY), 0.0, 0.0)
    tof = d / (DW_TIME_OFFSET * SPEED_OF_LIGHT)
    ratio = timesync / TIMESYNC_SCALE
    treply = TREPLY_TICKS / (1 - ratio)          # what the responder's clock reports
    return AnchorMessage(anchor, 2 * tof + TREPLY_TICKS, treply, timesync)


def make_report(sf, pos, rng=None, noise=0.0, missed=(), wearable="W1",
                accel=(0.0, 0.0, 9.81), gyro=(0.0, 0.0, 0.0)) -> TrackerReport:
    msgs = []
    for a in ANCHORS.ids:
        d = float(np.linalg.norm(np.asarray(pos) - ANCHORS.xy(a)))
        if rng is not None:
            d += rng.normal(0, noise)
        msgs.append(make_msg(a, None if a in missed else d))
    return TrackerReport(sf % 65536, wearable, tuple(msgs), accel, gyro, (0.0, 0.0, 0.0), 100)  # type: ignore[arg-type]


def circle(t, R=2.0, v=1.0):
    w = v / R
    phi = w * t
    pos = np.array([5.0, 4.0]) + R * np.array([np.cos(phi), np.sin(phi)])
    return pos, (0.0, v**2 / R, 9.81), (0.0, 0.0, w)


# ---------------------------------------------------------------- twr

def test_message_distance_round_trip():
    for d in (0.5, 3.0, 12.7):
        assert twr.message_distance_m(make_msg("MA", d)) == pytest.approx(d, abs=1e-3)
        assert twr.message_distance_m(make_msg("MA", d, timesync=-400)) == pytest.approx(d, abs=1e-3)
    assert twr.message_distance_m(make_msg("MA", None)) is None


def test_report_ranges_delays_height_missed_unknown():
    cfg = TractorConfig()
    rep = make_report(0, (4.0, 3.0), missed=("A2",))
    r = twr.report_ranges(rep, ANCHORS.ids, cfg.ranging)
    assert set(r) == {"MA", "A1", "A3"}
    assert r["MA"] == pytest.approx(5.0, abs=1e-3)

    cfg.ranging.antenna_delay_m = {"MA": 0.10, "W1": 0.05}
    assert twr.report_ranges(rep, ANCHORS.ids, cfg.ranging)["MA"] == pytest.approx(4.85, abs=1e-3)

    cfg.ranging.antenna_delay_m = {}
    cfg.ranging.height_offset_m = 3.0   # 3D range 5 m, 3 m higher -> 4 m on the floor
    assert twr.report_ranges(rep, ANCHORS.ids, cfg.ranging)["MA"] == pytest.approx(4.0, abs=1e-3)

    assert "MA" not in twr.report_ranges(rep, ("A1", "A2", "A3"), cfg.ranging)


# ---------------------------------------------------------------- tracker

def test_dt_wraps_and_first_is_none():
    tr = Tracker(ANCHORS)
    assert tr._dt(make_report(65535, (4, 3))) is None
    assert tr._dt(make_report(65536 + 1, (4, 3))) == pytest.approx(0.2)   # sf 1 after 65535
    assert tr._dt(make_report(1, (4, 3))) == 0.0                         # duplicate


def test_static_tag_converges_and_skips_duplicates():
    tr = Tracker(ANCHORS)
    rng = np.random.default_rng(0)
    ests = []
    for k in range(100):
        rec = make_report(k, (4.0, 3.0), rng, noise=0.05)
        ests.append(tr.process(rec))
        assert tr.process(rec) is None                                   # duplicate -> None
    errs = [np.hypot(e.x - 4, e.y - 3) for e in ests[10:]]
    assert np.sqrt(np.mean(np.square(errs))) < 0.05
    assert tr.filters["W1"].restarts == 0


@pytest.mark.parametrize("use_imu", [False, True])
def test_walking_circle_with_drops_and_wrap(use_imu):
    cfg = TractorConfig()
    cfg.ekf.use_imu = use_imu
    tr = Tracker(ANCHORS, cfg)
    rng = np.random.default_rng(1)
    errs = []
    start = 65500                                   # superframe number wraps mid-run
    for k in range(300):
        if rng.random() < 0.2 and k > 5:
            continue                                # dropped superframe
        pos, accel, gyro = circle(k * 0.1)
        missed = ("A2",) if rng.random() < 0.1 else ()
        est = tr.process(make_report(start + k, pos, rng, 0.05, missed, accel=accel, gyro=gyro))
        if est is not None and k >= 30:
            errs.append(np.hypot(est.x - pos[0], est.y - pos[1]))
    assert np.sqrt(np.mean(np.square(errs))) < 0.05
    assert tr.filters["W1"].restarts == 0


def test_two_wearables_are_independent():
    tr = Tracker(ANCHORS)
    for k in range(30):
        a = tr.process(make_report(k, (2.0, 2.0), wearable="W1"))
        b = tr.process(make_report(k + 1000, (8.0, 6.0), wearable="W2"))
    assert (a.x, a.y) == pytest.approx((2.0, 2.0), abs=0.01)
    assert (b.x, b.y) == pytest.approx((8.0, 6.0), abs=0.01)


def test_gap_restarts_track():
    tr = Tracker(ANCHORS)
    for k in range(20):
        tr.process(make_report(k, (2.0, 2.0)))
    est = tr.process(make_report(40, (8.0, 6.0)))   # 2 s later, somewhere else
    assert est is not None and est.restarted
    assert (est.x, est.y) == pytest.approx((8.0, 6.0), abs=0.01)


# ---------------------------------------------------------------- record / replay

def test_save_and_replay_give_same_estimates(tmp_path):
    rng = np.random.default_rng(2)
    recs = [make_report(k, circle(k * 0.1)[0], rng, 0.05) for k in range(50)]
    path = tmp_path / "run.jsonl"
    live = list(Tracker(ANCHORS).run(save_records(recs, path)))
    replay = list(Tracker(ANCHORS).run(LogSource(path).range_records()))
    assert len(live) == len(replay) == 50
    assert [(e.x, e.y) for e in live] == [(e.x, e.y) for e in replay]
