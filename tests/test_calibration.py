# Author: Delia Jasper
# Updated: 2026-11-03

"""Tests for tractor/calibration (clean.py, solve.py, calibrate.py).

What is covered:
    * clean.py: outlier removal, missing pairs, impossible triangles,
    * solve.py: MDS exactness and the MA-origin / A1-on-+x / mirror convention,
    * calibrate.py, end to end on simulated surveys: random layouts,
      clockwise placement, anchors in a line, a dead anchor, a blocked pair,
      a one-way blockage, and saving / loading anchors.toml.

All surveys come from tractor.sim, so these prove the math is right for the
SIMULATED hardware. They don't prove the real boards produce data the same
way; that's what the HARDWARE CHECK notes in the library are for.

Run just this file:  python -m pytest tests/test_calibration.py -v
"""

import math

import numpy as np
import pytest

from tractor.calibration import calibrate, load_layout, save_layout
from tractor.calibration.clean import check_pairs, robust_average
from tractor.calibration.solve import align, classical_mds, distance_matrix, signed_area
from tractor.config import CalibrationConfig, TractorConfig
from tractor.constants import ANCHOR_IDS
from tractor.sim import StageSim, default_stage_anchors
from tractor.types import PairDistance


def max_position_error(layout, truth):
    """Largest distance between solved and true anchor positions (m)."""
    return max(math.dist(layout.positions[a], truth[a]) for a in truth)


def to_convention_frame(anchors, winding="ccw"):
    """Express a true layout in calibration's frame (MA origin, A1 on +x)."""
    X = align(np.array([anchors[a] for a in ANCHOR_IDS]), winding)
    return {a: tuple(X[i]) for i, a in enumerate(ANCHOR_IDS)}


# --- clean.py ---------------------------------------------------------------

def test_robust_average_ignores_outliers():
    # 20 good readings around 5 m plus two reflections reading ~1.5 m long.
    values = list(5.0 + np.random.default_rng(0).normal(0, 0.02, 20)) + [6.5, 6.6]
    mean, std, kept, rejected = robust_average(values, k=3.0, sigma_floor=0.02)
    assert mean == pytest.approx(5.0, abs=0.02)
    assert rejected == 2 and kept == 20


def test_missing_pair_is_reported():
    pairs = [PairDistance("MA", "A1", 10, 0.02, 40, 0, 0.0)]
    reasons = check_pairs(pairs, ANCHOR_IDS, CalibrationConfig())
    assert any("no distance" in r for r in reasons)


def test_impossible_triangle_is_reported():
    # MA-A1 = 20 m but MA-A2 + A2-A1 = 10 m: no real layout can do that.
    d = {("MA", "A1"): 20, ("MA", "A2"): 5, ("A1", "A2"): 5, ("MA", "A3"): 5, ("A1", "A3"): 18, ("A2", "A3"): 6}
    pairs = [PairDistance(a, b, v, 0.02, 40, 0, 0.0) for (a, b), v in d.items()]
    reasons = check_pairs(pairs, ANCHOR_IDS, CalibrationConfig())
    assert any("triangle MA-A1-A2" in r for r in reasons)


# --- solve.py ---------------------------------------------------------------

def test_mds_is_exact_for_perfect_distances():
    """With noise-free distances, MDS positions reproduce every distance exactly."""
    truth = default_stage_anchors()
    X = np.array([truth[a] for a in ANCHOR_IDS])
    D = np.linalg.norm(X[:, None] - X[None, :], axis=2)
    X_mds, flatness = classical_mds(D)
    D_mds = np.linalg.norm(X_mds[:, None] - X_mds[None, :], axis=2)
    assert np.allclose(D, D_mds, atol=1e-9)
    assert flatness > 0.5  # a 15 x 12 rectangle is nicely spread out


def test_align_convention_and_mirror():
    """align() puts MA at 0, A1 on +x, and picks the mirror image matching winding."""
    # A layout given mirrored (clockwise) must come out counter-clockwise.
    X = np.array([[2.0, 1.0], [2.0, -9.0], [14.0, -9.0], [14.0, 1.0]])
    assert signed_area(X) > 0  # this order happens to be ccw...
    mirrored = X * np.array([1.0, -1.0])  # ...so its mirror image is cw
    for winding in ("ccw", "cw"):
        Y = align(mirrored, winding)
        assert np.allclose(Y[0], 0) and abs(Y[1, 1]) < 1e-12 and Y[1, 0] > 0
        assert (signed_area(Y) > 0) == (winding == "ccw")


# --- calibrate.py (whole pipeline on simulated surveys) -----------------------

@pytest.mark.parametrize("seed", range(5))
def test_random_layouts_are_recovered(seed):
    """Realistic surveys (noise, crystal error, dropouts) solve to within 2 cm of the truth."""
    # Anchors dropped roughly at the corners of a 15 x 12 m area, but not
    # exactly where planned, with 3 cm noise, crystal errors and 5 % dropouts.
    rng = np.random.default_rng(seed)
    corners = default_stage_anchors()
    truth = {a: (x + rng.uniform(-1.5, 1.5), y + rng.uniform(-1.5, 1.5)) for a, (x, y) in corners.items()}
    sim = StageSim(truth, range_sigma_m=0.03, drop_probability=0.05, seed=seed)

    result = calibrate(sim.survey(20))

    assert result.ok, result.reasons
    assert max_position_error(result.layout, to_convention_frame(truth)) < 0.02


def test_clockwise_placement():
    # The crew placed the anchors clockwise and set winding = "cw".
    truth = {"MA": (0, 0), "A1": (15, 0), "A2": (15, -12), "A3": (0, -12)}
    config = TractorConfig()
    config.calibration.winding = "cw"
    result = calibrate(StageSim(truth, seed=1).survey(20), config)
    assert result.ok
    assert max_position_error(result.layout, truth) < 0.02


def test_anchors_in_a_line_are_rejected():
    # All four anchors along one wall: positions can't be solved in 2D.
    truth = {"MA": (0, 0), "A1": (5, 0.05), "A2": (10, -0.05), "A3": (15, 0.02)}
    result = calibrate(StageSim(truth, seed=2).survey(20))
    assert not result.ok
    assert any("straight line" in r for r in result.reasons)


def test_dead_anchor_is_rejected():
    # A3 is switched off: none of its pairs have any samples.
    sim = StageSim(default_stage_anchors(), seed=3)
    samples = [s for s in sim.survey(20) if "A3" not in (s.initiator, s.responder)]
    result = calibrate(samples)
    assert not result.ok
    assert any("A3" in r for r in result.reasons)


def test_blocked_pair_is_flagged():
    # Someone stands between MA and A2 during the survey, so that pair reads
    # 40 cm long in both directions. The layout can't fit all six distances,
    # so validation must fail instead of silently accepting a bent layout.
    sim = StageSim(default_stage_anchors(), nlos_directions={("MA", "A2"): 0.4, ("A2", "MA"): 0.4}, seed=4)
    result = calibrate(sim.survey(20))
    assert not result.ok
    assert result.reasons


def test_one_way_blockage_warns():
    # Only one direction is affected: the direction-gap warning should name the pair.
    sim = StageSim(default_stage_anchors(), nlos_directions={("A1", "A3"): 0.5}, seed=5)
    result = calibrate(sim.survey(20))
    assert any("A1<->A3" in w for w in result.warnings)


def test_layout_save_and_load(tmp_path):
    """A layout written to anchors.toml reads back the same (to the 0.1 mm rounding)."""
    # tmp_path is a pytest fixture: a fresh empty folder for this test.
    result = calibrate(StageSim(default_stage_anchors(), seed=6).survey(20))
    save_layout(result.layout, tmp_path / "anchors.toml")
    loaded = load_layout(tmp_path / "anchors.toml")
    assert max_position_error(loaded, result.layout.positions) < 1e-3
