"""UsbSource.run_survey against the firmware team's recorded USB streams.

The byte streams in fixtures/usb_samples.json are exactly what the master
anchor sends (see fixtures/README.md), so these tests check the real framing,
payload layouts and survey ordering, without hardware.
"""

import math

import pytest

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
