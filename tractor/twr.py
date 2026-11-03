# Author: Delia Jasper
# Updated: 2026-11-03

"""Two-way-ranging math: raw DW3000 times -> distance in meters.

The nodes never compute distances themselves. They send the raw times over
UWB to the master anchor, which forwards them over USB-C, and this module turns
them into meters. The same math serves calibration (anchor <-> anchor) and
tracking (wearable <-> anchor).

How single-sided TWR works (TRA-CB-05 > "How the server computes distance"):

    initiator:  INIT TX ----------------------------------- R1 RX
                  |<-------------- Tround1 ---------------->|
    responder:          INIT RX ------------ R1 TX
                          |<---- Treply1 ---->|

    Tround1 = 2 * ToF + Treply1   (if both clocks ran at exactly the same rate)

    so  ToF = (Tround1 - Treply1) / 2.

The two clocks never run at exactly the same rate. Treply1 is counted on the
responder's clock, so it is first converted onto the initiator's clock using
the clock-offset reading the initiator took on that R1 ("Timesync"):

    epsilon = Timesync / 2^26
    ToF     = (Tround1 - Treply1 * (1 - epsilon)) / 2
    d       = c * ToF
"""

from __future__ import annotations

import math
from typing import Optional

from tractor.constants import (
    DW_TIME_UNIT_S,
    MISSED_REPLY,
    SPEED_OF_LIGHT,
    TIMESYNC_SCALE,
)


def clock_ratio_from_timesync(timesync: int) -> float:
    """Convert a raw Timesync reading into the factor (1 - epsilon).

    Args:
        timesync: Signed 16-bit clock-offset reading from dwt_readclockoffset.

    Returns:
        The factor that converts a responder-clock duration into the
        initiator's clock: duration_initiator = duration_responder * factor.
    """
    epsilon = timesync / TIMESYNC_SCALE
    return 1.0 - epsilon


def time_of_flight_s(tround1: int, treply1: int, timesync: int) -> float:
    """One-way time of flight in seconds, from the raw TWR fields.

    Args:
        tround1: Initiator's INIT TX -> R1 RX time, in DW3000 ticks.
        treply1: Responder's INIT RX -> R1 TX time, in DW3000 ticks.
        timesync: Initiator's clock-offset reading on that R1 (signed 16-bit).

    Returns:
        Time of flight in seconds. It can come out slightly negative for two
        nodes almost touching, because of noise and antenna delay.
    """
    # Put the responder's reply time onto the initiator's clock.
    treply1_on_initiator_clock = treply1 * clock_ratio_from_timesync(timesync)
    # What's left of the round trip after the reply time is two flights.
    tof_ticks = (tround1 - treply1_on_initiator_clock) / 2.0
    return tof_ticks * DW_TIME_UNIT_S


def distance_m(
    tround1: int,
    treply1: int,
    timesync: int,
    pair_bias_m: float = 0.0,
) -> Optional[float]:
    """Distance between initiator and responder in meters.

    Args:
        tround1: Initiator's round-trip time, in DW3000 ticks.
        treply1: Responder's reply time, in DW3000 ticks.
        timesync: Initiator's clock-offset reading on the reply.
        pair_bias_m: Fixed antenna-delay bias of the pair (sum of both nodes'
            ``RangingConfig.antenna_delay_m``), in meters. Subtracted.

    Returns:
        Distance in meters, or None if the reply was missed (Tround1 or
        Treply1 holds the MISSED_REPLY marker).
    """
    if tround1 == MISSED_REPLY or treply1 == MISSED_REPLY:
        return None
    return SPEED_OF_LIGHT * time_of_flight_s(tround1, treply1, timesync) - pair_bias_m


def to_floor_distance(distance: float, height_offset_m: float) -> float:
    """Remove a known height difference from a straight-line range.

    UWB measures the 3D distance. If anchor and wearable antennas are at
    different heights (h), the floor (2D) distance is sqrt(d^2 - h^2).

    Args:
        distance: Measured straight-line range, in meters.
        height_offset_m: Height difference between the two antennas, in meters.

    Returns:
        The horizontal distance in meters. Clamped at 0 when noise makes the
        measured range shorter than the height difference.
    """
    if height_offset_m == 0.0:
        return distance
    return math.sqrt(max(distance * distance - height_offset_m * height_offset_m, 0.0))


def pair_bias_m(antenna_delay_m: dict[str, float], node_a: str, node_b: str) -> float:
    """Total fixed range bias for a pair of nodes (meters).

    Each node adds its own delay once to the measured range, so the pair's
    bias is the sum. Nodes missing from the table count as 0.
    """
    return antenna_delay_m.get(node_a, 0.0) + antenna_delay_m.get(node_b, 0.0)
