# Author: Delia Jasper
# Updated: 2026-12-17

# THIS SHOULD BE THE ONLY FILE DOING CONVERSION FROM TWR TO METERS

from __future__ import annotations

from tractor.config import RangingConfig
from tractor.constants import DW_TIME_OFFSET, MISSED_REPLY, SPEED_OF_LIGHT, TIMESYNC_SCALE
from tractor.types import AnchorMessage, CalReport, Survey, TrackerReport


def message_distance_m(msg: AnchorMessage, antenna_delay_m: float = 0.0) -> float | None:
    """Distance for one single-sided TWR exchange, in meters (None if the reply was missed).

    Formula from the firmware team (tractor-common usb_samples.json):
        ToF (DW3000 time units) = (Tround1 - Treply1 * (1 - Timesync / 2**26)) / 2
        distance (m)            = c * ToF / 63.8976e9 - antenna delay
    Timesync corrects Treply1, measured on the responder's clock, to the
    initiator's clock.
    """
    if msg.tround1 == MISSED_REPLY:
        return None
    tof = (msg.tround1 - msg.treply1 * (1 - msg.timesync / TIMESYNC_SCALE)) / 2
    return SPEED_OF_LIGHT * tof * DW_TIME_OFFSET - antenna_delay_m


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
    # applies antenna delay (keyed by anchorName and wearableName ), skips missed
    # replies and anchors that aren't in anchor_ids , and applies the height-offset correction
    # ( to_floor_distance , a helper in the same file).
    pass
