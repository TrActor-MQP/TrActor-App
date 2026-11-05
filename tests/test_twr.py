# Author: Delia Jasper
# Updated: 2026-11-03

"""Tests for tractor/twr.py: raw DW3000 times -> meters.

Most of these run the simulator's raw_exchange (the formula run backwards)
and check twr.py recovers the distance. They prove the two are consistent
with EACH OTHER. They can't prove both match the real firmware.

HARDWARE CHECK: once real boards range, add a test here with a few real
(tround1, treply1, timesync) values captured at a tape-measured distance,
and the distance they should give. That pins the real conventions down.
"""

import math

import pytest

from tractor.constants import DW_TIME_UNIT_S, MISSED_REPLY, SPEED_OF_LIGHT
from tractor.sim import StageSim
from tractor.twr import distance_m, pair_bias_m, to_floor_distance

# One tick of the DW3000 clock is ~4.7 mm of light travel; the formula halves
# the round trip, so rounding alone can cost a few mm. Allow 1 cm.
TICK_TOLERANCE_M = 0.01


@pytest.mark.parametrize("true_d", [0.5, 3.0, 10.0, 19.2])
def test_round_trip_through_simulator(true_d):
    # Two radios with crystals 40 ppm apart (worse than real parts): the
    # clock-offset correction must still give the true distance.
    sim = StageSim({}, range_sigma_m=0.0, seed=0)
    sim._ppm = {"A": +20.0, "B": -20.0}
    tround1, treply1, timesync = sim.raw_exchange("A", "B", true_d)
    assert distance_m(tround1, treply1, timesync) == pytest.approx(true_d, abs=TICK_TOLERANCE_M)


def test_without_clock_correction_the_error_is_large():
    # Shows WHY Timesync matters: ignoring it with 40 ppm offset and a 500 us
    # reply delay is ~3 m of error.
    sim = StageSim({}, range_sigma_m=0.0, seed=0)
    sim._ppm = {"A": +20.0, "B": -20.0}
    tround1, treply1, _ = sim.raw_exchange("A", "B", 5.0)
    assert abs(distance_m(tround1, treply1, 0) - 5.0) > 1.0


def test_known_numbers():
    # Hand-made case: 100 ticks of flight each way, no clock offset.
    treply1 = 1_000_000
    tround1 = treply1 + 200
    expected = SPEED_OF_LIGHT * 100 * DW_TIME_UNIT_S
    assert distance_m(tround1, treply1, 0) == pytest.approx(expected)


def test_missed_reply_returns_none():
    # The wearable didn't hear this anchor's R1 this superframe.
    assert distance_m(MISSED_REPLY, 123, 0) is None
    assert distance_m(123, MISSED_REPLY, 0) is None


def test_antenna_delay_is_subtracted():
    """Boards with 20 cm + 30 cm delay read 50 cm long; subtracting the pair bias fixes it."""
    sim = StageSim({}, range_sigma_m=0.0, antenna_delay_m={"A": 0.2, "B": 0.3}, seed=0)
    raw = sim.raw_exchange("A", "B", 4.0)
    bias = pair_bias_m({"A": 0.2, "B": 0.3}, "A", "B")
    assert bias == pytest.approx(0.5)
    assert distance_m(*raw, pair_bias_m=bias) == pytest.approx(4.0, abs=TICK_TOLERANCE_M)


def test_floor_distance_removes_height():
    # Anchor 1 m above the belt, 3 m away on the floor: radio sees ~3.16 m.
    assert to_floor_distance(math.hypot(3.0, 1.0), 1.0) == pytest.approx(3.0)
    assert to_floor_distance(5.0, 0.0) == 5.0
    assert to_floor_distance(0.5, 1.0) == 0.0  # noise shorter than the height: clamp
