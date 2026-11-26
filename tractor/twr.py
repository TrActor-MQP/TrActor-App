# Author: Delia Jasper
# Updated: 2026-11-11

# THIS SHOULD BE THE ONLY FILE DOING CONVERSION FROM TWR TO METERS

from tractor.types import AnchorMessage, AnchorCalRaw, TrackerReport


def message_distance_m(msg: AnchorMessage, antenna_delay_m: float = 0.0) -> float | None:
    pass

def cal_exchanges(raw: AnchorCalRaw) -> list[tuple[str, str, AnchorMessage]]:
    # iterates the 12 pairNX fields with dataclasses.fields() and turns each tuple into an AnchorMessage. This keeps
    # the awkward 12-field layout in one place.
    pass

def report_ranges(report: TrackerReport, anchor_ids: tuple[str, ...], ranging: RangingConfig) -> dict[str, float]:
    # applies antenna delay (keyed by anchorName and wearableName ), skips missed
    # replies and anchors that aren't in anchor_ids , and applies the height-offset correction
    # ( to_floor_distance , a helper in the same file).
    pass
