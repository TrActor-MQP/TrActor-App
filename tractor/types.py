# Author: Delia Jasper
# Updated: 2026-11-11

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Raw input (what arrives over USB-C, before any math)
# ---------------------------------------------------------------------------

# TODO: Fix once i know packet contents for anchor self cal
@dataclass(frozen=True)
class CalSample: # need to confirm packet contents with chase for anchor self cal
    """One anchor-to-anchor ranging exchange collected during calibration

    There are six pairs of anchors, each measured in both directions (a->b and b->a)

    TODO: Figure out how many samples produce good outcomes
    TODO: Figure out hardware ID mapping
    TODO: Make sure missed replies are dropped
    """
    pass


@dataclass(frozen=True)
class RangeEntry:
    """One wearable-to-anchor exchange inside a tracking RANGE RECORD.
    """
    anchor: str
    tround1: int
    treply1: int
    timesync: int


@dataclass(frozen=True)
class RangeRecord:
    """Everything one wearable reported in one TDMA message (USB message 0x84).
    """
    pass


# ---------------------------------------------------------------------------
# Calibration results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairDistance:
    """The cleaned-up distance between two anchors after averaging the survey.

    Attributes:
        anchorInit, anchorReply: The two anchors, always in ANCHOR_IDS order (anchorInit before anchorReply).
        distance_m: Robust average of all kept samples, both directions, in meters.
        stdev_m: Standard deviation of the kept samples, in meters.
        n_used: Number of samples kept after outlier removal.
        n_rejected: Number of samples thrown out as outliers.
        direction_gap_m: |mean(anchorInit->anchorReply) - mean(anchorReply->anchorInit)|. A large gap usually means
            one direction had a blocked line of sight. NaN if only one direction had any data.

    With 4 anchors there are 6 pairs: MA-A1, MA-A2, MA-A3, A1-A2, A1-A3, A2-A3.
    Each pair should be measured in both directions (anchorInit starts the exchange, then 
    anchorReply starts it), and both directions should agree; see calibration/clean.py.
    """
    pass

@dataclass(frozen=True)
class AnchorLayout:
    """2D anchor positions in the stage frame, in meters.

    ``relativePositions`` maps an anchor ID to its (x, y). After calibration MA is at
    (0, 0) and A1 is on the +x axis (see calibration/solve.py).

    Can be built by: ``AnchorLayout({"MA": (0, 0), "A1": (15, 0), ...})``,
    for tests or for a stage where the anchor positions were tape-measured.

    The frame is NOT in corrected coordinates yet: +x points from MA toward
    A1, whatever direction that is in the room. 
    """

    relativePositions: dict[str, tuple[float, float]]

    @property
    def ids(self) -> tuple[str, ...]:
        """Anchor IDs in a stable order (the order they were put in ``relativePositions``)."""
        return tuple(self.relativePositions)

    def xy(self, anchor_id: str) -> np.ndarray:
        """Relative position of one anchor as a length-2 numpy array (meters).

        Raises KeyError if ``anchor_id`` is not in the layout.
        """
        return np.asarray(self.relativePositions[anchor_id], dtype=float)


@dataclass
class CalibrationResult: #this likely just needs to get redone
    """Outcome of one anchor-calibration run.
    """
    pass


# ---------------------------------------------------------------------------
# Tracking results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PositionEstimate:
    """The filter's estimate for one wearable after one superframe.
    """

    pass
