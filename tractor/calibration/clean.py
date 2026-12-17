# Author: Delia Jasper
# Updated: 2026-11-11

"""Calibration steps 1-2: turn raw survey samples into six clean pair distances.

Step 1 (clean):  convert every raw exchange to meters, group them by pair and
                 direction, throw out outliers, and average what's left.
Step 2 (check):  make sure the six distances can describe a real layout
                 (every pair present, triangle rules hold).

The "anchors not all in a line" check needs the solver's geometry, so it lives
in solve.py.

Why both directions are measured: in a survey, every anchor takes a turn as
initiator, so each pair is ranged twice (a->b with a's clock doing the
round-trip timing, and b->a with b's). On a clear path both directions read
the same. If something stands closer to one anchor, or a reflection is
picked up in only one direction, they can differ, which is the direction-gap
warning below.

HARDWARE CHECK: on the first real survey, print the per-direction lists
from ``survey_distances`` and look at them. Expect a tight cluster (a few cm
wide) per direction. Two separate clusters for one direction usually means
a reflection is sometimes picked up instead of the direct path.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Iterable

import numpy as np

from tractor.config import CalibrationConfig, RangingConfig
from tractor.types import CalibrationResult, AnchorCalCleaned, AnchorCoordinates, Survey

# TODO: Fix after knowing true packet contents

def survey_distances(survey: Survey, ranging: RangingConfig) -> None:
    """Convert one survey into distances, grouped by direction.

    Use twr.survey_exchanges(survey) for the (initiator, responder, message)
    list and twr.message_distance_m for each distance.
    """
    pass
    


def robust_average(values: list[float], k: float, sigma_floor: float) -> None:
    """Average a list of ranges after removing outliers.

    """
    pass


def estimate_pairs(
    survey: Survey,
    anchor_ids: tuple[str, ...],
    ranging: RangingConfig,
    cfg: CalibrationConfig,
) -> None:
    """Step 1: one clean distance per anchor pair.
    """
    pass


def check_pairs(pairs: list[AnchorCalCleaned], anchor_ids: tuple[str, ...], cfg: CalibrationConfig) -> None:
    """Step 2: can these six distances describe a real layout?
    """
    pass
