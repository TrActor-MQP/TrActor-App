# Author: Delia Jasper
# Updated: 2026-11-03

"""Real-time location tracking under NLOS (blocked line of sight) conditions.

On a stage, UWB paths get blocked all the time: an actor walks behind a flat,
someone stands in front of an anchor, the cast crowds one side of the stage.
A blocked signal arrives late, so its range reads LONG, by anything from a few
centimeters to over a meter, and the extra delay jitters from frame to frame.

SR 1.8.3 (<= 10 cm for 95 %) only covers line-of-sight readings, so there is
no official NLOS target. These tests use the same 10 cm where the filter
should cope, and looser limits where the geometry makes that impossible. Each
limit has margin over what scripts/run_sim_tracking.py measured on 2026-11-03.

Tests in this file:
    * the simulator's obstacle model itself (so the scenarios mean what they say),
    * an actor walking behind a set piece (blockage depends on position),
    * random (jittering) NLOS delay,
    * two anchors blocked at once,
    * recovery after a blockage clears,
    * a sweep of blockage strengths,
    * blockage combined with dropped replies,
    * the noise learning blaming the right anchor,
    * the per-frame processing time staying far inside the 100 ms superframe,
    * a track that STARTS while an anchor is already blocked (the start NLOS
      check), plus one known 4-anchor limit marked xfail.

"xfail" = expected to fail: pytest reports it as XFAIL rather than as a
failure. It documents a known limit instead of hiding it.

HARDWARE CHECK: the simulator's NLOS model is "reads long by a set amount
(+ random excess)". Once real blockage data exists (an actor standing in
front of an anchor, a flat between wearable and anchor), record it with
sources.write_log and check that the real excess looks like this.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pytest

from tractor.sim import (
    Obstacle, StageSim, circle_path, default_stage_anchors, segments_cross,
    simulate_tracking, static_path, waypoint_path,
)
from tractor.config import TractorConfig
from tractor.tracking import NoAdaptation, Tracker
from tractor.tracking.ekf import nlos_checked_fix
from tractor.types import AnchorLayout

ANCHORS = default_stage_anchors()  # 15 x 12 m, MA (0,0), A1 (15,0), A2 (15,12), A3 (0,12)
LAYOUT = AnchorLayout(ANCHORS)
SETTLE_S = 1.0  # ignore the first second while a new track converges

# A flat standing upstage-right, between the actor's walking line and A2.
FLAT = Obstacle(start=(11.0, 9.5), end=(13.5, 9.5), bias_m=0.5, name="flat")
# Actor crosses the stage along y = 6 and back. From x ~5.6 to ~11.6 m the
# flat sits between them and A2.
CROSSING = waypoint_path([(3.0, 6.0), (12.0, 6.0), (3.0, 6.0)], speed_mps=1.0)


@dataclass
class Frame:
    """What one superframe looked like, for checking afterwards."""

    t: float                  # seconds since the start
    error_m: float            # distance from estimate to truth
    blocked: set[str]         # anchors that were really NLOS (ground truth)
    flagged: tuple[str, ...]  # anchors the filter's gate flagged
    process_s: float          # wall-clock time Tracker.process took


def run(sim: StageSim, path, duration_s: float, plain: bool = False, on_frame=None):
    """Feed a simulated walk through a Tracker and record every frame.

    Args:
        sim: Simulated stage (its seed makes the run repeatable).
        path: True position as a function of time.
        duration_s: Length of the walk (s).
        plain: True = plain EKF (no adaptive rules), for comparison.
        on_frame: Optional hook(t, sim) to switch blockages on/off.

    Returns:
        (frames, tracker). Frames from the settle period are dropped.
    """
    tracker = Tracker(LAYOUT, rules_factory=(lambda: [NoAdaptation()]) if plain else None)
    frames = []
    for truth, record in simulate_tracking(sim, path, duration_s, on_frame=on_frame):
        start = time.perf_counter()
        estimate = tracker.process(record)
        elapsed = time.perf_counter() - start
        t = record.superframe * 0.1
        if estimate is not None and t >= SETTLE_S:
            frames.append(Frame(t, math.dist((estimate.x, estimate.y), truth),
                                sim.blocked_anchors(truth), estimate.flagged_anchors, elapsed))
    return frames, tracker


def p95(frames, when=lambda f: True) -> float:
    """95th-percentile position error (m) over the frames that match ``when``."""
    errors = [f.error_m for f in frames if when(f)]
    assert errors, "no frames matched; the scenario is broken"
    return float(np.percentile(errors, 95))


def block(anchor_bias: dict[str, float], start_s: float, end_s: float):
    """on_frame hook: these anchors are blocked from start_s to end_s."""
    def hook(t, sim):
        sim.nlos_anchors = dict(anchor_bias) if start_s <= t < end_s else {}
    return hook


def learned_sigma(tracker: Tracker, wearable: int = 1) -> dict[str, float]:
    """Each anchor's learned range standard deviation (m)."""
    return {a: math.sqrt(v) for a, v in tracker.filters[wearable].adaptive.r_var.items()}


# --- the simulator's obstacle model ---------------------------------------------

def test_segments_cross():
    """The line-crossing helper the obstacle model relies on."""
    assert segments_cross((0, 0), (2, 2), (0, 2), (2, 0))          # an X
    assert not segments_cross((0, 0), (1, 1), (2, 0), (3, 1))      # side by side
    assert not segments_cross((0, 0), (4, 0), (0, 1), (4, 1))      # parallel


def test_obstacle_only_blocks_paths_that_cross_it():
    # Sanity check on the scenario: from the middle of the crossing the flat
    # hides A2 only; from the start of the crossing nothing is hidden.
    sim = StageSim(ANCHORS, obstacles=[FLAT], seed=0)
    assert sim.blocked_anchors((8.0, 6.0)) == {"A2"}
    assert sim.blocked_anchors((3.0, 6.0)) == set()


def test_random_nlos_excess_is_positive_and_varies():
    # NLOS only ever adds delay, and the amount changes from frame to frame.
    sim = StageSim(ANCHORS, nlos_anchors={"A2": 0.3}, nlos_spread_m=0.2, seed=0)
    errors = [sim.nlos_bias_now((5.0, 5.0), "A2") for _ in range(500)]
    assert min(errors) >= 0.3
    assert np.mean(errors) == pytest.approx(0.5, abs=0.05)  # 0.3 bias + 0.2 mean excess
    assert sim.nlos_bias_now((5.0, 5.0), "A1") == 0.0  # unblocked anchors untouched


# --- position-dependent blockage --------------------------------------------------

@pytest.mark.parametrize("seed", range(3))
def test_walking_behind_a_flat(seed):
    # The actor walks behind a flat that hides A2 for most of the crossing.
    frames, _ = run(StageSim(ANCHORS, obstacles=[FLAT], seed=seed), CROSSING, 18.0)
    plain, _ = run(StageSim(ANCHORS, obstacles=[FLAT], seed=seed), CROSSING, 18.0, plain=True)

    blocked_share = np.mean([bool(f.blocked) for f in frames])
    assert blocked_share > 0.5, "scenario check: A2 should be hidden for most of the walk"
    assert p95(frames) < 0.10
    assert max(f.error_m for f in frames) < 0.30  # brief spike as A2 disappears, never a runaway
    assert p95(frames) < 0.5 * p95(plain)


def test_walking_behind_a_flat_blames_a2():
    # While A2 is hidden, the noise learning should distrust A2 most.
    sim = StageSim(ANCHORS, obstacles=[FLAT], seed=1)
    tracker = Tracker(LAYOUT)
    for truth, record in simulate_tracking(sim, CROSSING, 7.0):  # stop at x ~ 10 m, still behind the flat
        tracker.process(record)
    assert sim.blocked_anchors(truth) == {"A2"}
    sigma = learned_sigma(tracker)
    assert max(sigma, key=sigma.get) == "A2", sigma


# --- time-switched blockages ---------------------------------------------------

@pytest.mark.parametrize("spread_m", [0.1, 0.3])
def test_jittering_nlos_delay(spread_m):
    # A2 is blocked from 10-20 s with a delay that varies every frame:
    # 0.3 m plus a random excess averaging spread_m.
    hook = block({"A2": 0.3}, 10.0, 20.0)
    path = circle_path(7.5, 6.0, 3.0, 1.0)
    frames, _ = run(StageSim(ANCHORS, nlos_spread_m=spread_m, seed=1), path, 30.0, on_frame=hook)
    plain, _ = run(StageSim(ANCHORS, nlos_spread_m=spread_m, seed=1), path, 30.0, plain=True, on_frame=hook)
    assert p95(frames) < 0.10
    assert p95(frames) < 0.5 * p95(plain)


@pytest.mark.parametrize("seed", range(3))
def test_two_anchors_blocked_at_once(seed):
    # The cast crowds stage right: A1 and A2 both read 40 cm long for 10 s.
    # Only two clean anchors remain, so allow more than 10 cm while blocked,
    # but it must stay bounded and return to normal afterwards.
    hook = block({"A1": 0.4, "A2": 0.4}, 10.0, 20.0)
    frames, _ = run(StageSim(ANCHORS, seed=seed), circle_path(7.5, 6.0, 3.0, 1.0), 30.0, on_frame=hook)
    assert p95(frames, lambda f: 10.0 <= f.t < 20.0) < 0.15
    assert p95(frames, lambda f: f.t >= 21.0) < 0.10


def test_recovers_within_a_second_after_blockage_clears():
    # A strong 80 cm blockage on A2 ends at 20 s. Within the next second
    # the estimate must be back inside 10 cm.
    hook = block({"A2": 0.8}, 10.0, 20.0)
    frames, tracker = run(StageSim(ANCHORS, seed=2), circle_path(7.5, 6.0, 3.0, 1.0), 30.0, on_frame=hook)
    assert p95(frames, lambda f: 20.0 <= f.t < 21.0) < 0.10
    assert p95(frames, lambda f: f.t >= 21.0) < 0.10
    assert learned_sigma(tracker)["A2"] < 0.06  # and A2 is trusted again


@pytest.mark.parametrize("bias_m", [0.1, 0.2, 0.4, 0.7, 1.0, 1.5])
def test_blockage_strength_sweep(bias_m):
    # From a barely-noticeable 10 cm to a 1.5 m blockage of A2 (10-20 s).
    # Small biases are the hardest: too small for the noise learning to spot,
    # so they pass straight into the position (~8 cm at 10 cm bias). The
    # adaptive filter must never be meaningfully worse than the plain one.
    hook = block({"A2": bias_m}, 10.0, 20.0)
    path = circle_path(7.5, 6.0, 3.0, 1.0)
    frames, _ = run(StageSim(ANCHORS, seed=3), path, 30.0, on_frame=hook)
    plain, _ = run(StageSim(ANCHORS, seed=3), path, 30.0, plain=True, on_frame=hook)
    assert p95(frames) < 0.12
    assert p95(frames) <= p95(plain) + 0.01


def test_blockage_with_dropouts_and_jitter():
    # Worst ordinary rehearsal: 20 % of replies lost AND A2 blocked with a
    # jittering 50 cm delay.
    sim = StageSim(ANCHORS, drop_probability=0.2, nlos_spread_m=0.1, seed=4)
    frames, _ = run(sim, circle_path(7.5, 6.0, 3.0, 1.0), 30.0, on_frame=block({"A2": 0.5}, 10.0, 20.0))
    assert p95(frames) < 0.10


# --- real-time budget ---------------------------------------------------------------

def test_processing_time_fits_the_superframe():
    # Each wearable gets one record per 100 ms superframe, and the GUI must
    # update within 200 ms (SR 1.8.2). With 16 wearables, the filter must
    # handle a record in well under 100 / 16 ~ 6 ms. Measured ~0.1 ms; the
    # limits are loose so a busy laptop doesn't fail the test.
    sim = StageSim(ANCHORS, obstacles=[FLAT], drop_probability=0.1, nlos_spread_m=0.1, seed=5)
    frames, _ = run(sim, CROSSING, 18.0)
    times = np.array([f.process_s for f in frames])
    assert np.median(times) < 0.005
    assert np.percentile(times, 99) < 0.020


# --- a track that STARTS while an anchor is blocked ----------------------------------
#
# Before the start NLOS check (ekf.nlos_checked_fix) this was a real bug: the
# first fix was pulled off by the long range, the noise learning then blamed
# the GOOD anchors, and the track locked ~0.3-1 m off. Now the start leaves
# each anchor out in turn, drops the blocked one, keeps it out for a 1 s
# warm-up, and starts it out distrusted.

START_PATHS = {
    "standing near a corner": static_path(2.0, 2.0),
    "walking a circle": circle_path(7.5, 6.0, 3.0, 1.0),
    "crossing the stage": waypoint_path([(3.0, 6.0), (12.0, 6.0)], 1.0),
}


@pytest.mark.parametrize("bias_m", [0.2, 0.3, 0.6, 1.0])
@pytest.mark.parametrize("path_name", list(START_PATHS))
@pytest.mark.parametrize("seed", range(2))
def test_track_starts_while_anchor_blocked(path_name, bias_m, seed):
    """A2 is already blocked when tracking begins: still within 10 cm, and better than plain."""
    path = START_PATHS[path_name]
    frames, _ = run(StageSim(ANCHORS, nlos_anchors={"A2": bias_m}, seed=seed), path, 15.0)
    plain, _ = run(StageSim(ANCHORS, nlos_anchors={"A2": bias_m}, seed=seed), path, 15.0, plain=True)
    assert p95(frames) < 0.10
    assert p95(frames) < p95(plain)


def test_start_check_drops_the_blocked_anchor():
    # From (3, 6) with A2 reading 40 cm long, A2 is clearly the odd one out.
    xy = np.array([ANCHORS[a] for a in ("A1", "A2", "A3", "MA")])
    ranges = np.linalg.norm(xy - np.array([3.0, 6.0]), axis=1)
    ranges[1] += 0.4
    fix, dropped, excess = nlos_checked_fix(xy, ranges, threshold_m=0.12)
    assert dropped == 1
    assert excess == pytest.approx(0.4, abs=1e-6)
    assert np.allclose(fix, [3.0, 6.0], atol=1e-6)


def test_start_check_keeps_clean_anchors():
    # Clean ranges (3 cm noise) from all over the stage: nothing should be dropped.
    rng = np.random.default_rng(0)
    xy = np.array(list(ANCHORS.values()))
    drops = 0
    for _ in range(500):
        p = rng.uniform([1, 1], [14, 11])
        ranges = np.linalg.norm(xy - p, axis=1) + rng.normal(0, 0.03, 4)
        drops += nlos_checked_fix(xy, ranges, threshold_m=0.12)[1] is not None
    assert drops <= 5  # measured ~0.2 %


@pytest.mark.parametrize("bias_m, max_wrong", [(0.3, 0.12), (0.6, 0.02)])
def test_start_check_rarely_drops_the_wrong_anchor_mid_stage(bias_m, max_wrong):
    # (7, 5) is the hardest spot: with 3 cm noise, leaving out A2 or leaving
    # out MA can fit almost equally well. The ambiguity check should then keep
    # all anchors rather than gamble, so dropping the WRONG one stays rare.
    # Measured 2026-11-03: 0.3 m -> 55 % right, 38 % none, 7 % wrong;
    #                      0.6 m -> 86 % right, 14 % none, 0.1 % wrong.
    rng = np.random.default_rng(0)
    xy = np.array([ANCHORS[a] for a in ("A1", "A2", "A3", "MA")])
    wrong = 0
    for _ in range(1000):
        ranges = np.linalg.norm(xy - np.array([7.0, 5.0]), axis=1) + rng.normal(0, 0.03, 4)
        ranges[1] += bias_m
        dropped = nlos_checked_fix(xy, ranges, threshold_m=0.12)[1]
        wrong += dropped is not None and dropped != 1
    assert wrong / 1000 < max_wrong


def test_start_check_needs_a_spare_anchor():
    # With only 3 anchors any reading fits some position: nothing can be dropped.
    xy = np.array([ANCHORS[a] for a in ("A1", "A2", "MA")])
    ranges = np.linalg.norm(xy - np.array([3.0, 6.0]), axis=1) + np.array([0.0, 0.5, 0.0])
    assert nlos_checked_fix(xy, ranges, threshold_m=0.12)[1] is None


def test_dropped_anchor_stays_out_during_warmup_then_rejoins():
    """The anchor dropped at start is unused for the warm-up, then used again (still distrusted)."""
    sim = StageSim(ANCHORS, nlos_anchors={"A2": 0.5}, seed=0)
    tracker = Tracker(LAYOUT)
    used = []
    for _, record in simulate_tracking(sim, static_path(3.0, 6.0), 3.0):
        used.append(tracker.process(record).used_anchors)
    warmup = TractorConfig().ekf.start_warmup_frames
    assert all("A2" not in u for u in used[: warmup + 1])  # start frame + warm-up
    assert all("A2" in u for u in used[warmup + 2:])  # back in, but distrusted
    assert learned_sigma(tracker)["A2"] > 0.2


def test_plain_ekf_is_not_given_start_distrust():
    # The plain EKF has no noise learning to undo a wrong guess, so the start
    # check must not leave it permanently distrusting an anchor.
    sim = StageSim(ANCHORS, nlos_anchors={"A2": 0.5}, seed=0)
    tracker = Tracker(LAYOUT, rules_factory=lambda: [NoAdaptation()])
    for _, record in simulate_tracking(sim, static_path(3.0, 6.0), 2.0):
        tracker.process(record)
    sigma = learned_sigma(tracker)
    assert len(set(sigma.values())) == 1  # every anchor still at the default


@pytest.mark.xfail(strict=False, reason=(
    "KNOWN LIMIT of 4 anchors (2026-11-03): an actor STANDING near the middle of the stage when the "
    "track starts, with one anchor blocked 0.2-0.3 m. From there leaving out the blocked anchor or a "
    "different one fit almost equally well, so the start check often can't tell which is blocked and "
    "keeps all four; the noise learning then mis-blames and errors reach ~10-22 cm (plain EKF 12-18 cm). "
    "Walking, or any position nearer an edge, is fine. A 5th anchor or a longer start-up check would fix it."
))
@pytest.mark.parametrize("bias_m", [0.2, 0.3])
def test_track_starts_standing_mid_stage_while_anchor_blocked(bias_m):
    """Known limit (see the xfail reason above); passes only if the limit is ever fixed."""
    frames, _ = run(StageSim(ANCHORS, nlos_anchors={"A2": bias_m}, seed=2), static_path(7.0, 5.0), 15.0)
    assert p95(frames) < 0.10
