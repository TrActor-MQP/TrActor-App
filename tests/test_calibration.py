"""End-to-end tests for tractor/calibration/calibrate.py on synthetic surveys."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from tractor.calibration import calibrate, calibrate_from_source, load_layout, load_survey, save_survey
from tractor.calibration.calibrate import align, classical_mds, signed_area, survey_distances
from tractor.config import TractorConfig
from tractor.constants import ANCHOR_IDS, DW_TIME_OFFSET, MISSED_REPLY, SPEED_OF_LIGHT
from tractor.types import AnchorCalRaw

TRUE = {"MA": (0.0, 0.0), "A1": (15.0, 0.0), "A2": (15.0, 12.0), "A3": (0.0, 12.0)}
FIELDS = [f.name for f in dataclasses.fields(AnchorCalRaw)]  # pair1A, pair1B, ...
PAIRS = [("MA", "A1"), ("MA", "A2"), ("MA", "A3"), ("A1", "A2"), ("A1", "A3"), ("A2", "A3")]
TREPLY = 200_000.0


def ticks_for(d: float) -> float:
    """tround1 that message_distance_m turns into ``d`` meters (timesync = 0)."""
    return TREPLY + 2 * d / (DW_TIME_OFFSET * SPEED_OF_LIGHT)


def make_survey(n=20, noise=0.02, seed=0, layout=TRUE, bias=None):
    """n AnchorCalRaw samples; ``bias`` = {(init, reply): extra meters}."""
    rng = np.random.default_rng(seed)
    bias = bias or {}
    samples = []
    for _ in range(n):
        fields = {}
        for k, (a, b) in enumerate(PAIRS):
            true_d = math.dist(layout[a], layout[b])
            for name, (i, r) in zip(FIELDS[2 * k:2 * k + 2], ((a, b), (b, a))):
                d = true_d + rng.normal(0, noise) + bias.get((i, r), 0.0)
                fields[name] = (i, r, ticks_for(d), TREPLY, 0.0)
        samples.append(AnchorCalRaw(**fields))
    return samples


def test_conversion_round_trip():
    directed = survey_distances(make_survey(n=3, noise=0.0), TractorConfig().ranging)
    assert len(directed) == 12
    assert directed[("A1", "MA")] == pytest.approx([15.0] * 3, abs=1e-6)
    assert directed[("MA", "A2")][0] == pytest.approx(math.hypot(15, 12), abs=1e-6)


def test_antenna_delay_subtracted():
    cfg = TractorConfig()
    cfg.ranging.antenna_delay_m = {"MA": 0.1, "A1": 0.05}
    directed = survey_distances(make_survey(n=1, noise=0.0), cfg.ranging)
    assert directed[("MA", "A1")][0] == pytest.approx(15.0 - 0.15, abs=1e-6)


def test_missed_reply_skipped():
    s = make_survey(n=1, noise=0.0)[0]
    s = dataclasses.replace(s, pair1A=("MA", "A1", MISSED_REPLY, TREPLY, 0.0))
    directed = survey_distances([s], TractorConfig().ranging)
    assert ("MA", "A1") not in directed


def test_mds_and_align_recover_rectangle():
    X_true = np.array([TRUE[a] for a in ANCHOR_IDS])
    D = np.linalg.norm(X_true[:, None] - X_true[None], axis=2)
    X, flat = classical_mds(D)
    assert flat == pytest.approx(144 / 225, rel=1e-6)
    assert align(X, "ccw") == pytest.approx(X_true, abs=1e-9)
    assert signed_area(align(X, "cw")) < 0


def test_calibrate_clean_survey():
    result = calibrate(make_survey())
    assert result.finished, result.reasons
    for a in ANCHOR_IDS:
        assert result.coords.xy(a) == pytest.approx(TRUE[a], abs=0.03)
    assert result.rms_residual_m < 0.02
    assert len(result.pairDistances) == 6


def test_outliers_removed():
    samples = make_survey(n=30)
    # Replace a few MA->A2 readings with a reflection 2 m long.
    bad = []
    for i, s in enumerate(samples):
        if i % 10 == 0:
            init, reply, tr, trep, ts = s.pair2A
            s = dataclasses.replace(s, pair2A=(init, reply, ticks_for(math.hypot(15, 12) + 2.0), trep, ts))
        bad.append(s)
    result = calibrate(bad)
    assert result.finished, result.reasons
    ma_a2 = next(p for p in result.pairDistances if (p.anchorA, p.anchorB) == ("MA", "A2"))
    assert ma_a2.n_rejected >= 3
    assert ma_a2.distance_m == pytest.approx(math.hypot(15, 12), abs=0.03)


def test_direction_gap_warns():
    result = calibrate(make_survey(bias={("A2", "A3"): 0.3}))
    assert any("A2-A3" in w and "disagree" in w for w in result.warnings)


def test_collinear_anchors_rejected():
    line = {"MA": (0.0, 0.0), "A1": (5.0, 0.0), "A2": (10.0, 0.0), "A3": (15.0, 0.0)}
    result = calibrate(make_survey(layout=line, noise=0.005))
    assert not result.finished
    assert any("line" in r for r in result.reasons)


def test_bad_pair_fails_validation():
    result = calibrate(make_survey(bias={("MA", "A2"): 0.6, ("A2", "MA"): 0.6}))
    assert not result.finished
    assert result.coords is not None  # kept for inspection


def test_too_few_samples_fails():
    result = calibrate(make_survey(n=3))
    assert not result.finished
    assert any("enough" in r for r in result.reasons)


def test_survey_store_and_replay(tmp_path):
    samples = make_survey(n=12)
    path = tmp_path / "surveys" / "s1.json"
    directed = save_survey(samples, path)
    assert load_survey(path) == samples
    assert len(directed[("MA", "A1")]) == 12


def test_calibrate_from_source_stores_everything(tmp_path):
    class FakeSource:
        def cal_samples(self):
            return iter(make_survey())

        def range_records(self):
            return iter(())

    survey, anchors = tmp_path / "survey.json", tmp_path / "anchors.toml"
    result = calibrate_from_source(FakeSource(), survey_path=survey, layout_path=anchors)
    assert result.finished
    assert survey.exists()
    loaded = load_layout(anchors)
    for a in ANCHOR_IDS:
        assert loaded.xy(a) == pytest.approx(result.coords.xy(a))
