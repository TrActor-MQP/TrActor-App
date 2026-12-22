"""End-to-end tests for tractor/calibration/calibrate.py on synthetic surveys."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from tractor.calibration import calibrate, calibrate_from_source, load_layout, load_survey, save_survey
from tractor.calibration.calibrate import align, classical_mds, signed_area, survey_distances
from tractor.config import TractorConfig
from tractor.constants import ANCHOR_IDS, DW_TIME_OFFSET, MISSED_REPLY, SPEED_OF_LIGHT
from tractor.types import AnchorMessage, CalMessage, CalReport, Survey, SurveySummary

TRUE = {"MA": (0.0, 0.0), "A1": (15.0, 0.0), "A2": (15.0, 12.0), "A3": (0.0, 12.0)}
TREPLY = 200_000.0


def ticks_for(d: float) -> float:
    """tround1 that message_distance_m turns into ``d`` meters (timesync = 0)."""
    return TREPLY + 2 * d / (DW_TIME_OFFSET * SPEED_OF_LIGHT)


def make_survey(n=20, noise=0.02, seed=0, layout=TRUE, bias=None) -> Survey:
    """A complete Survey of n rounds; ``bias`` = {(init, reply): extra meters}.

    Each round holds one CalMessage per initiator (ANCHOR_IDS order), each
    ranging to the other three anchors, as the firmware sends it.
    """
    rng = np.random.default_rng(seed)
    bias = bias or {}
    reports = []
    for k in range(n):
        calData = []
        for init in ANCHOR_IDS:
            replies = []
            for reply in ANCHOR_IDS:
                if reply == init:
                    continue
                d = math.dist(layout[init], layout[reply]) + rng.normal(0, noise) + bias.get((init, reply), 0.0)
                replies.append(AnchorMessage(reply, ticks_for(d), TREPLY, 0.0))
            calData.append(CalMessage(init, k, *replies))
        reports.append(CalReport(round=k, calData=tuple(calData)))
    summary = SurveySummary(
        expected=len(ANCHOR_IDS) * n,
        sent=len(ANCHOR_IDS) * n,
        nPerInitiator=n,
        framesByInitiator={a: n for a in ANCHOR_IDS},
        gaps=0,
        doneReceived=True,
    )
    return Survey(reports=tuple(reports), summary=summary)


def set_tround1(survey: Survey, init: str, reply: str, tround1: float, rounds=None) -> Survey:
    """Copy of ``survey`` with the init->reply exchange's tround1 replaced (in ``rounds``, or all)."""
    reports = []
    for report in survey.reports:
        if rounds is None or report.round in rounds:
            msgs = []
            for m in report.calData:
                if m.initAnchor == init:
                    m = dataclasses.replace(m, **{
                        f: dataclasses.replace(getattr(m, f), tround1=tround1)
                        for f in ("anchor1", "anchor2", "anchor3")
                        if getattr(m, f).anchorName == reply
                    })
                msgs.append(m)
            report = dataclasses.replace(report, calData=tuple(msgs))
        reports.append(report)
    return dataclasses.replace(survey, reports=tuple(reports))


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
    s = set_tround1(make_survey(n=1, noise=0.0), "MA", "A1", MISSED_REPLY)
    directed = survey_distances(s, TractorConfig().ranging)
    assert ("MA", "A1") not in directed
    assert ("A1", "MA") in directed


# TODO(frame): only a walk-order rectangle (MA/A1 adjacent) is tested, which
# is the one case the winding rule handles. When the show-frame mirror rule
# lands, replace the winding/signed_area asserts and add: every formation with
# A1 on the +x edge (MA/A1 adjacent, A2/A3 swapped, A2 or A3 mid-stage) solves
# to the same show coordinates over many noisy runs (today MA/A1 diagonal
# flips ~half the time); A2/A3 on opposite sides of the x axis fails with a
# reason; an anchor outside W x D fails; load_layout rejects y < 0.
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
    # Replace a few MA->A2 readings with a reflection 2 m long.
    bad = set_tround1(make_survey(n=30), "MA", "A2", ticks_for(math.hypot(15, 12) + 2.0), rounds={0, 10, 20})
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
    survey = make_survey(n=12)
    path = tmp_path / "surveys" / "s1.json"
    directed = save_survey(survey, path)
    assert load_survey(path) == survey
    assert len(directed[("MA", "A1")]) == 12
    # the replayed survey calibrates exactly like the original
    assert calibrate(load_survey(path)).coords == calibrate(survey).coords


def test_survey_file_shows_every_round_per_anchor(tmp_path):
    survey = set_tround1(make_survey(n=5, noise=0.0), "A1", "A3", MISSED_REPLY, rounds={2})
    path = tmp_path / "s.json"
    save_survey(survey, path)
    by_anchor = json.loads(path.read_text(encoding="utf-8"))["by_anchor"]
    assert list(by_anchor) == list(ANCHOR_IDS)
    for init, rows in by_anchor.items():
        assert [r["round"] for r in rows] == list(range(5))
        assert set(rows[0]) == {"round", "seq"} | (set(ANCHOR_IDS) - {init})
    assert by_anchor["A1"][0]["MA"] == pytest.approx(15.0, abs=1e-3)
    assert by_anchor["A1"][2]["A3"] is None


def test_load_survey_rejects_other_files(tmp_path):
    path = tmp_path / "not_a_survey.json"
    path.write_text(json.dumps({"raw": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_survey(path)


class FakeSource:
    def __init__(self, survey):
        self.survey = survey

    def run_survey(self):
        return self.survey

    def range_records(self):
        return iter(())


def test_calibrate_from_source_stores_everything(tmp_path):
    survey, anchors = tmp_path / "survey.json", tmp_path / "anchors.toml"
    result = calibrate_from_source(FakeSource(make_survey()), survey_path=survey, layout_path=anchors)
    assert result.finished
    assert survey.exists()
    loaded = load_layout(anchors)
    for a in ANCHOR_IDS:
        assert loaded.xy(a) == pytest.approx(result.coords.xy(a))


def test_calibrate_from_source_raises_if_survey_stopped(tmp_path):
    with pytest.raises(RuntimeError):
        calibrate_from_source(FakeSource(None), survey_path=tmp_path / "s.json")
    assert not (tmp_path / "s.json").exists()
