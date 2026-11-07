# Author: Delia Jasper
# Updated: 2026-11-03

# TODO: This will be updated after Nic figures out hardware delays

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

Why the clock correction matters: Treply1 is ~500 us, and a 40 ppm clock
difference over 500 us is 20 ns, which is ~6 m of light travel (halved: ~3 m
of range error). The actual flight time over 10 m is only ~33 ns. So the
correction is not a fine-tuning step: without it ranges are meters off.

Sanity numbers for checking real data by hand:
    1 DW3000 tick  ~ 15.65 ps  ~ 4.69 mm of light travel
    1 m of range   = 2 m round trip ~ 426 ticks of (Tround1 - Treply1)
    so (Tround1 - Treply1) for a 5 m range should be about 2130 ticks
    (plus the antenna delays, minus the clock correction).

Single-sided TWR (this method) is sensitive to clock error times reply time,
which is why the Timesync correction is needed. Double-sided TWR is not, but
it costs an extra packet per exchange; TRA-CB-05 chose single-sided.

HARDWARE CHECK: the first real-hardware test should be two boards at a
tape-measured distance (e.g. 1, 3 and 5 m). If distance_m comes out right
except for a constant offset, that offset is the antenna delay (see
RangingConfig.antenna_delay_m). If it is off by a FACTOR, or wildly wrong,
or gets worse the longer the reply delay is, check the tick unit and the
Timesync sign / scale in constants.py.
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

    Example: timesync = 670 -> epsilon ~ 1.0e-5 (10 ppm) -> factor 0.99999.
    Positive timesync here means the responder's clock runs FASTER than the
    initiator's, so the responder's tick count for the same real time is
    larger and has to be shrunk (factor < 1) to compare with the initiator's.

    HARDWARE CHECK: that sign convention is the one in Qorvo's DW3000
    ss_twr_initiator example and in tractor/sim.py. If real ranges get
    worse as the reply delay grows, try flipping the sign here first.
    """
    # Fractional rate difference between the two clocks (e.g. 1e-5 = 10 ppm).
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

    Antenna delay is NOT removed here (that happens in distance_m), so the
    result includes both boards' fixed internal delays.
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

    The result is the straight-line (3D) antenna-to-antenna distance. For
    tracking, the tracker then calls to_floor_distance to remove the
    anchor/wearable height difference. The result is NOT clamped: noise can
    make it slightly negative for boards almost touching, and a corrupted
    packet can give any value at all (there is no sanity check here).

    HARDWARE CHECK: if the USB link can deliver corrupted values that still
    pass the CRC, consider rejecting impossible distances (e.g. < -0.5 m or
    > 50 m) before they reach calibration or tracking.
    """
    # Missed reply: the firmware fills the time field with all ones.
    if tround1 == MISSED_REPLY or treply1 == MISSED_REPLY:
        return None
    # meters = (speed of light) x (one-way flight time), minus the fixed
    # hardware delay of the two boards.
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

    Example: anchors 1.0 m above the belt, measured 3.162 m -> 3.0 m on the floor.
    The correction matters most close to an anchor (at 1 m floor distance
    with 1 m height, the 3D range is 41 % longer) and fades with distance.
    """
    # Skip the square root when there's nothing to correct (the current plan).
    if height_offset_m == 0.0:
        return distance
    return math.sqrt(max(distance * distance - height_offset_m * height_offset_m, 0.0))


def pair_bias_m(antenna_delay_m: dict[str, float], node_a: str, node_b: str) -> float:
    """Total fixed range bias for a pair of nodes (meters).

    Each node adds its own delay once to the measured range, so the pair's
    bias is the sum. Nodes missing from the table count as 0.

    Args:
        antenna_delay_m: Per-node delays, usually config.ranging.antenna_delay_m.
        node_a, node_b: Node names, e.g. "MA" and "A1", or "A2" and "W3".
            The order doesn't matter.

    Example: {"MA": 0.05, "A1": 0.07} -> pair_bias_m(..., "MA", "A1") = 0.12 m.
    """
    return antenna_delay_m.get(node_a, 0.0) + antenna_delay_m.get(node_b, 0.0)
