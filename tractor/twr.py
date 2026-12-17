# Author: Delia Jasper
# Updated: 2026-12-17

# THIS SHOULD BE THE ONLY FILE DOING CONVERSION FROM TWR TO METERS

from __future__ import annotations
import dataclasses
import math

from tractor.config import RangingConfig
from tractor.constants import DW_TIME_OFFSET, MISSED_REPLY, SPEED_OF_LIGHT, TIMESYNC_SCALE
from tractor.types import AnchorMessage, CalReport, Survey, TrackerReport




def message_distance_m(msg: AnchorMessage, antenna_delay_m: float = 0.0) -> float | None:
    """Single-sided TWR distance (m) from one anchor reply, or None if it was missed.

    Same formula as the DW3000 ss_twr_initiator example:
        ratio = timesync / 2^26                       (clock offset between the two radios)
        tof   = (tround1 - treply1 * (1 - ratio)) / 2  (DW ticks)
    tround1/treply1 are in DW time units (~15.65 ps per tick).

    HARDWARE CHECK: confirm with Chase that tround1/treply1 are raw DW ticks and
    which side's clock offset timesync is. If static ranges come out a few
    percent off in proportion to distance, flip the sign of ``ratio``.
    """
    if msg.tround1 == MISSED_REPLY:
        return None
    ratio = msg.timesync / TIMESYNC_SCALE
    tof_ticks = (msg.tround1 - msg.treply1 * (1 - ratio)) / 2
    return tof_ticks * DW_TIME_OFFSET * SPEED_OF_LIGHT - antenna_delay_m


def to_floor_distance(d: float, height_offset_m: float) -> float:
    """Straight-line (3D) range -> distance along the floor, given the height difference."""
    return math.sqrt(max(d * d - height_offset_m * height_offset_m, 0.0))

def cal_exchanges(report: CalReport) -> list[tuple[str, str, AnchorMessage]]:
    """Flatten one CalReport into (initiator, responder, AnchorMessage), up to 12.

    Entries whose reply was missed (Tround1 = MISSED_REPLY) are left out.
    """
    out = []
    for msg in report.calData:
        for reply in (msg.anchor1, msg.anchor2, msg.anchor3):
            if reply.tround1 != MISSED_REPLY:
                out.append((msg.initAnchor, reply.anchorName, reply))
    return out


def survey_exchanges(survey: Survey) -> list[tuple[str, str, AnchorMessage]]:
    """Every usable exchange of a whole survey (up to 4 x 3 x N)."""
    return [ex for report in survey.reports for ex in cal_exchanges(report)]



def report_ranges(report: TrackerReport, anchor_ids: tuple[str, ...], ranging: RangingConfig) -> dict[str, float]:
    """{anchor_id: floor distance (m)} for one report. Missed replies and unknown anchors are left out.

    The pair delay (anchor + wearable antenna delay from config) is subtracted,
    then the anchor/wearable height difference is removed.
    """
    delays = ranging.antenna_delay_m
    out: dict[str, float] = {}
    for msg in report.anchors:
        if msg.anchorName not in anchor_ids:
            continue
        delay = delays.get(msg.anchorName, 0.0) + delays.get(report.wearableName, 0.0)
        d = message_distance_m(msg, delay)
        if d is None:
            continue
        out[msg.anchorName] = to_floor_distance(d, ranging.height_offset_m)
    return out
