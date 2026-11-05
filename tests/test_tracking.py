# Author: Delia Jasper
# Updated: 2026-11-03

"""Tests for tractor/tracking (ekf.py, adaptation.py, tracker.py).

What is covered:
    * building blocks: multilateration, process noise,
    * accuracy against SR 1.8.3 (95 % within 10 cm) on simulated walks,
    * adaptive vs plain EKF when an anchor is blocked,
    * tracker bookkeeping: several wearables, superframe wrap, duplicates,
      too few anchors to start.
NLOS-specific scenarios live in test_tracking_nlos.py.

Every test uses the known 15 x 12 m corner layout (LAYOUT) instead of
running calibration first, so a tracking failure can't be blamed on calibration.
"""

import math

import numpy as np
import pytest

from tractor.config import TractorConfig
from tractor.constants import MISSED_REPLY
from tractor.sim import (
    StageSim, circle_path, default_stage_anchors, simulate_tracking, static_path, waypoint_path,
)
from tractor.tracking import NoAdaptation, Tracker
from tractor.tracking.ekf import multilaterate, process_noise
from tractor.types import AnchorLayout, RangeEntry, RangeRecord

LAYOUT = AnchorLayout(default_stage_anchors())
SETTLE_FRAMES = 10  # ignore the first second while a new track converges


def tracking_errors(sim, path, duration_s=30.0, rules_factory=None, on_frame=None, config=None):
    """Run the tracker over a simulated walk; return per-frame position errors (m)."""
    tracker = Tracker(LAYOUT, config, rules_factory)
    errors = []
    for truth, record in simulate_tracking(sim, path, duration_s, on_frame=on_frame):
        estimate = tracker.process(record)
        if estimate is not None:
            errors.append(math.dist((estimate.x, estimate.y), truth))
    return np.array(errors[SETTLE_FRAMES:]), tracker


def plain_ekf():
    """rules_factory for a plain (non-adaptive) EKF, used as the comparison baseline."""
    return [NoAdaptation()]


# --- building blocks ----------------------------------------------------------

def test_multilaterate_exact():
    """Perfect ranges give the exact position, from 4 anchors and from just 3."""
    anchors = np.array(list(default_stage_anchors().values()))
    target = np.array([4.0, 7.0])
    ranges = np.linalg.norm(anchors - target, axis=1)
    assert np.allclose(multilaterate(anchors, ranges), target, atol=1e-6)
    assert np.allclose(multilaterate(anchors[:3], ranges[:3]), target, atol=1e-6)  # 3 is enough


def test_process_noise_is_symmetric_and_positive():
    """Q must be a valid covariance: symmetric with no negative eigenvalues."""
    Q = process_noise(0.1, 1.5)
    assert np.allclose(Q, Q.T)
    assert np.all(np.linalg.eigvalsh(Q) >= -1e-15)


# --- accuracy (SR 1.8.3: <= 10 cm for 95 % of line-of-sight readings at 10 Hz) ---

def test_standing_actor_converges():
    """An actor standing still is tracked to within 5 cm (95 %)."""
    errors, _ = tracking_errors(StageSim(default_stage_anchors(), seed=1), static_path(6.0, 4.0), 10.0)
    assert np.percentile(errors, 95) < 0.05


@pytest.mark.parametrize("seed", range(3))
def test_walking_actor_meets_accuracy_target(seed):
    """Walking a 3 m circle at 1.2 m/s with 3 cm noise: 95 % within 10 cm."""
    sim = StageSim(default_stage_anchors(), range_sigma_m=0.03, seed=seed)
    errors, _ = tracking_errors(sim, circle_path(7.5, 6.0, 3.0, speed_mps=1.2))
    assert np.percentile(errors, 95) < 0.10


def test_stop_and_go_meets_accuracy_target():
    # Walks between marks, pausing 2 s at each: tests the motion adaptation.
    path = waypoint_path([(3, 3), (12, 3), (12, 9), (3, 9), (3, 3)], speed_mps=1.5, pause_s=2.0)
    errors, _ = tracking_errors(StageSim(default_stage_anchors(), seed=2), path, 35.0)
    assert np.percentile(errors, 95) < 0.10


def test_keeps_tracking_with_one_anchor_missing():
    # A2's battery died: only 3 anchors reply.
    sim = StageSim({a: p for a, p in default_stage_anchors().items() if a != "A2"}, seed=3)
    errors, _ = tracking_errors(sim, circle_path(7.5, 6.0, 3.0, 1.0), 20.0)
    assert np.percentile(errors, 95) < 0.15


def test_survives_dropped_replies():
    # 20 % of replies are lost (busy RF environment).
    sim = StageSim(default_stage_anchors(), drop_probability=0.2, seed=4)
    errors, _ = tracking_errors(sim, circle_path(7.5, 6.0, 3.0, 1.0), 20.0)
    assert np.percentile(errors, 95) < 0.10


# --- adaptation -----------------------------------------------------------------

def blocked_a2(t, sim):
    """Someone stands in front of anchor A2 from t = 10 s to 20 s (+60 cm)."""
    sim.nlos_anchors = {"A2": 0.6} if 10.0 <= t < 20.0 else {}


def test_adaptive_beats_plain_ekf_when_anchor_blocked():
    """A2 reads 60 cm long for 10 s: adaptive stays within 10 cm and at least halves the plain EKF's error."""
    path = circle_path(7.5, 6.0, 3.0, 1.0)
    adaptive, tracker = tracking_errors(StageSim(default_stage_anchors(), seed=5), path, on_frame=blocked_a2)
    plain, _ = tracking_errors(StageSim(default_stage_anchors(), seed=5), path, rules_factory=plain_ekf,
                               on_frame=blocked_a2)
    assert np.percentile(adaptive, 95) < 0.5 * np.percentile(plain, 95)
    assert np.percentile(adaptive, 95) < 0.10


def test_blocked_anchor_noise_goes_up_then_recovers():
    """NoiseLearning raises A2's sigma while it's blocked and lowers it again after."""
    path = circle_path(7.5, 6.0, 3.0, 1.0)
    sim = StageSim(default_stage_anchors(), seed=6)
    tracker = Tracker(LAYOUT)
    sigma_a2 = {}
    for truth, record in simulate_tracking(sim, path, 40.0, on_frame=blocked_a2):
        tracker.process(record)
        t = record.superframe * 0.1
        sigma_a2[round(t, 1)] = math.sqrt(tracker.filters[1].adaptive.r_var["A2"])
    floor = TractorConfig().adaptation.noise_sigma_min_m
    assert sigma_a2[19.9] > 2 * floor  # learned that A2 is unreliable while blocked
    assert sigma_a2[39.9] < 1.5 * floor  # and trusts it again once the path clears


def test_gate_flags_blocked_anchor():
    """In the first second of the blockage, A2 shows up in flagged_anchors."""
    path = static_path(7.0, 5.0)
    sim = StageSim(default_stage_anchors(), seed=7)
    tracker = Tracker(LAYOUT)
    flagged = []
    for _, record in simulate_tracking(sim, path, 20.0, on_frame=blocked_a2):
        est = tracker.process(record)
        if est is not None and 10.0 <= record.superframe * 0.1 < 11.0:
            flagged.extend(est.flagged_anchors)
    assert "A2" in flagged


# --- tracker bookkeeping ----------------------------------------------------------

def test_two_wearables_get_separate_filters():
    """Interleaved records from two wearables don't mix: each converges to its own spot."""
    sim = StageSim(default_stage_anchors(), seed=8)
    tracker = Tracker(LAYOUT)
    for k in range(20):
        e1 = tracker.process(sim.range_record(k, 1, (3.0, 3.0)))
        e2 = tracker.process(sim.range_record(k, 2, (11.0, 8.0)))
    assert math.dist((e1.x, e1.y), (3, 3)) < 0.1
    assert math.dist((e2.x, e2.y), (11, 8)) < 0.1


def test_superframe_wraparound_and_duplicates():
    """Superframe 65535 -> 0 counts as one frame (0.1 s); a repeated superframe is ignored."""
    sim = StageSim(default_stage_anchors(), seed=9)
    tracker = Tracker(LAYOUT)
    tracker.process(sim.range_record(65535, 1, (5.0, 5.0)))
    assert tracker._dt(sim.range_record(0, 1, (5.0, 5.0))) == pytest.approx(0.1)  # 65535 -> 0 is one frame
    assert tracker.process(sim.range_record(65535, 1, (5.0, 5.0))) is None  # duplicate USB message


def test_too_few_anchors_to_start():
    # Only two anchors heard on the very first frame: no unique fix, so wait.
    entries = (RangeEntry("A1", MISSED_REPLY, MISSED_REPLY, 0), RangeEntry("A2", MISSED_REPLY, MISSED_REPLY, 0))
    sim = StageSim(default_stage_anchors(), seed=10)
    good = sim.range_record(0, 1, (5.0, 5.0)).entries[2:]
    assert Tracker(LAYOUT).process(RangeRecord(0, 1, entries + good)) is None


def test_blockage_moving_between_anchors():
    # Actors keep stepping in front of a different anchor every 3 s. Regression
    # test for the asymmetric forgetting factors: with a single slow factor the
    # filter kept distrusting the anchor that had just cleared and errors hit 45 cm.
    def rotating(t, sim):
        sim.nlos_anchors = {("A1", "A2", "A3", "MA")[int(t // 3) % 4]: 0.4}

    path = circle_path(7.5, 6.0, 4.0, 1.0)
    adaptive, _ = tracking_errors(StageSim(default_stage_anchors(), seed=11), path, on_frame=rotating)
    plain, _ = tracking_errors(StageSim(default_stage_anchors(), seed=11), path, rules_factory=plain_ekf,
                               on_frame=rotating)
    assert np.percentile(adaptive, 95) < np.percentile(plain, 95)
    assert np.percentile(adaptive, 95) < 0.15
