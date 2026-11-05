# Author: Delia Jasper
# Updated: 2026-11-03

"""Tests for tractor/sources.py: log save/replay, ListSource, and the UsbSource stub.

When UsbSource is implemented, add parser tests here built from a few REAL
captured USB frames (hand-decoded), so the byte layout is pinned down.
"""

import pytest

from tractor.sim import StageSim, default_stage_anchors, simulate_tracking, static_path
from tractor.sources import ListSource, ReplaySource, UsbSource, write_log


def test_log_round_trip(tmp_path):
    # Save a rehearsal's raw data and replay it later: it must come back identical.
    sim = StageSim(default_stage_anchors(), drop_probability=0.1, seed=4)
    survey = sim.survey(3)
    records = [rec for _, rec in simulate_tracking(sim, static_path(5, 5), 1.0)]
    path = tmp_path / "session.jsonl"
    write_log(path, survey, records)

    replay = ReplaySource(path)
    assert list(replay.survey_samples()) == survey
    assert list(replay.range_records()) == records


def test_list_source():
    """ListSource hands back exactly what it was given (it doesn't check types)."""
    src = ListSource(survey=[1, 2], records=[3])
    assert list(src.survey_samples()) == [1, 2]
    assert list(src.range_records()) == [3]


def test_usb_source_is_a_clear_stub():
    """Until the USB layouts exist, UsbSource must fail loudly, never return fake data.

    Delete or replace this test once UsbSource is implemented.
    """
    with pytest.raises(NotImplementedError):
        next(UsbSource("/dev/ttyACM0").range_records())
