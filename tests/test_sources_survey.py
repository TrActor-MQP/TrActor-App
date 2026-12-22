"""UsbSource.run_survey against the firmware team's recorded USB streams.

The byte streams in fixtures/usb_samples.json are exactly what the master
anchor sends (see fixtures/README.md), so these tests check the real framing,
payload layouts and survey ordering, without hardware.
"""

import json
import math

import numpy as np
import pytest

from tractor.calibration import calibrate, calibrate_from_source, load_layout, load_survey
from tractor.calibration.calibrate import align
from tractor.config import TractorConfig
from tractor.constants import ANCHOR_IDS, MISSED_REPLY
from tractor.exceptions import NoDataError
from tractor.sources import UsbSource
from tractor.twr import message_distance_m, survey_exchanges

from usb_fakes import CONNECT, SCENARIOS, FakeSerial, source_for, stream


def test_startup_survey_gives_whole_survey():
    survey = source_for(CONNECT + stream("startup_survey")).run_survey(idle_timeout=0.2)

    s = survey.summary
    assert (s.expected, s.sent, s.nPerInitiator) == (80, 80, 20)
    assert s.framesByInitiator == {name: 20 for name in ANCHOR_IDS}
    assert s.doneReceived and s.complete and s.gaps == 0

    assert len(survey.reports) == 20
    for k, report in enumerate(survey.reports):
        assert report.round == k
        assert tuple(m.initAnchor for m in report.calData) == ANCHOR_IDS
        for msg in report.calData:
            replies = {msg.anchor1.anchorName, msg.anchor2.anchorName, msg.anchor3.anchorName}
            assert replies == set(ANCHOR_IDS) - {msg.initAnchor}

    # Exactly one missed reply: A2's 6th exchange, responder A3.
    missed = [(r.round, m.initAnchor, a.anchorName)
              for r in survey.reports for m in r.calData
              for a in (m.anchor1, m.anchor2, m.anchor3) if a.tround1 == MISSED_REPLY]
    assert missed == [(5, "A2", "A3")]


def test_startup_survey_frames_match_firmware_order():
    """Round k's frames come from the k-th exchange of each initiator."""
    survey = source_for(CONNECT + stream("startup_survey")).run_survey(idle_timeout=0.2)
    raws = [m["fields"] for m in SCENARIOS["startup_survey"]["messages"] if m.get("type") == "0x82"]
    for i, fields in enumerate(raws):
        initiator, k = fields["initiator_name"], i % 20
        msg = next(m for m in survey.reports[k].calData if m.initAnchor == initiator)
        assert msg.sequenceNumber == fields["seq"]
        assert msg.anchor1.tround1 == fields["responders"][0]["tround1"]


def test_resurvey_with_gap():
    src = source_for(CONNECT + stream("resurvey_with_gap"))
    survey = src.run_survey(idle_timeout=0.2)

    s = survey.summary
    assert (s.expected, s.sent) == (80, 79)
    assert s.gaps == 1
    assert s.framesByInitiator["A3"] == 19
    assert not s.complete
    assert len(survey.reports) == 20
    assert len(survey.reports[-1].calData) == 3          # A3 ran out one round early
    assert len(survey.messages()) == 79
    assert src.ser.written                               # START CALIBRATION was sent


def test_lost_survey_done_still_finishes():
    """All 80 frames but no SURVEY DONE: the survey ends without it."""
    data = stream("startup_survey")
    done_hex = next(m["wire_hex"] for m in SCENARIOS["startup_survey"]["messages"]
                    if m.get("type") == "0x88")
    done = bytes.fromhex(done_hex)
    assert data.count(done) == 1
    survey = source_for(CONNECT + data.replace(done, b"")).run_survey(idle_timeout=0.2)
    assert not survey.summary.doneReceived
    assert survey.summary.received == 80


def test_survey_cut_short_raises_no_data():
    data = stream("startup_survey")
    raws = [bytes.fromhex(m["wire_hex"]) for m in SCENARIOS["startup_survey"]["messages"]
            if m.get("type") == "0x82"]
    cut = data.index(raws[50])                          # stop after 50 frames
    with pytest.raises(NoDataError):
        source_for(CONNECT + data[:cut]).run_survey(idle_timeout=0.2)


def test_bad_survey_payload_is_skipped():
    src = source_for(b"")
    bad = src.build_frame(UsbSource.SURVEY_RAW, bytes(38))
    src.ser = FakeSerial(CONNECT + bad + stream("startup_survey"))
    survey = src.run_survey(idle_timeout=0.2)
    assert src.badFrames == 1
    assert survey.summary.received == 80


def test_stop_returns_none():
    src = source_for(CONNECT + stream("startup_survey"))
    src.stop()
    assert src.run_survey(idle_timeout=0.2) is None


def test_survey_distances_match_truth():
    """Ticks -> meters with the firmware team's formula reproduces the true layout."""
    survey = source_for(CONNECT + stream("startup_survey")).run_survey(idle_timeout=0.2)
    truth = SCENARIOS["startup_survey"]["truth"]["true_pair_distance_m"]
    order = ["A1", "A2", "A3", "MA"]

    exchanges = survey_exchanges(survey)
    assert len(exchanges) == 239                        # 240 minus the one missed reply
    errors = []
    for init, reply, msg in exchanges:
        key = "-".join(sorted([init, reply], key=order.index))
        errors.append(message_distance_m(msg) - truth[key])
    assert max(abs(e) for e in errors) < 0.15
    assert abs(sum(errors) / len(errors)) < 0.02
    assert math.sqrt(sum(e * e for e in errors) / len(errors)) < 0.05


# ---------------------------------------------------------------- full calibration on recorded data

@pytest.mark.parametrize("scenario", ["startup_survey", "resurvey_with_gap"])
def test_calibration_recovers_true_layout(scenario, tmp_path):
    """USB bytes -> run_survey -> calibrate gives the firmware team's true anchor layout."""
    survey_path, layout_path = tmp_path / "survey.json", tmp_path / "anchors.toml"
    result = calibrate_from_source(source_for(CONNECT + stream(scenario)),
                                   survey_path=survey_path, layout_path=layout_path)
    assert result.finished, result.reasons
    assert result.warnings == []
    assert result.rms_residual_m < 0.02

    # TODO(frame): align() will lose its winding argument; update this call.
    # Truth is in its own frame (A1 at the origin); put it in calibration's
    # frame (MA at the origin, A1 on +x, winding from config) to compare.
    truth = SCENARIOS[scenario]["truth"]["anchor_positions_m"]
    X_true = align(np.array([truth[a][:2] for a in ANCHOR_IDS]), TractorConfig().calibration.winding)
    for i, a in enumerate(ANCHOR_IDS):
        assert result.coords.xy(a) == pytest.approx(X_true[i], abs=0.03)

    assert load_layout(layout_path).relativePositions == result.coords.relativePositions
    assert calibrate(load_survey(survey_path)).coords == result.coords


def test_recorded_survey_file_shows_missed_reply_per_anchor(tmp_path):
    path = tmp_path / "survey.json"
    calibrate_from_source(source_for(CONNECT + stream("startup_survey")), survey_path=path)
    by_anchor = json.loads(path.read_text(encoding="utf-8"))["by_anchor"]
    assert {a: len(rows) for a, rows in by_anchor.items()} == {a: 20 for a in ANCHOR_IDS}
    missed = [(row["round"], init, reply) for init, rows in by_anchor.items()
              for row in rows for reply, d in row.items() if d is None]
    assert missed == [(5, "A2", "A3")]
