# Author: Delia Jasper
# Updated: 2026-11-11

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# BASIC DATA TYPES

@dataclass(frozen=True)
class AnchorMessage:
    anchorName: str # MA, A1, A2, A3
    tround1: int
    treply1: int
    timesync: int

@dataclass(frozen=True)
class WearableAttributes:
    uniqueID: str
    accelX: int # axis will likely change
    accelY: int # axis will likely change
    gyroZ: int # axis will likely change
    batteryLevel: int

@dataclass(frozen=True)
class AnchorCalRaw: 
    """One MA transmission during calibration ranging. There are six pairs of 
    anchors, each measured in both directions (a->b and b->a)
    """
    # Init (MA), Reply (A1), treply1, tround1, timesync
    pair1A: tuple[str, str, int, int, int]
    # Init (A1), Reply (MA), treply1, tround1, timesync
    pair1B: tuple[str, str, int, int, int]
    # Init (MA), Reply (A2), treply1, tround1, timesync
    pair2A: tuple[str, str, int, int, int]
    # Init (A2), Reply (MA), treply1, tround1, timesync
    pair2B: tuple[str, str, int, int, int]
    # Init (MA), Reply (A3), treply1, tround1, timesync
    pair3A: tuple[str, str, int, int, int]
    # Init (A3), Reply (MA), treply1, tround1, timesync
    pair3B: tuple[str, str, int, int, int]
    # Init (A1), Reply (A2), treply1, tround1, timesync
    pair4A: tuple[str, str, int, int, int]
    # Init (A2), Reply (A1), treply1, tround1, timesync
    pair4B: tuple[str, str, int, int, int]
    # Init (A1), Reply (A3), treply1, tround1, timesync
    pair5A: tuple[str, str, int, int, int]
    # Init (A3), Reply (A1), treply1, tround1, timesync
    pair5B: tuple[str, str, int, int, int]
    # Init (A2), Reply (A3), treply1, tround1, timesync
    pair6A: tuple[str, str, int, int, int]
    # Init (A3), Reply (A2), treply1, tround1, timesync
    pair6B: tuple[str, str, int, int, int]


@dataclass(frozen=True)
class RangeEntry:
    """One wearable-to-anchor exchange inside a tracking RANGE RECORD.
    """
    anchor: str
    tround1: int
    treply1: int
    timesync: int


@dataclass(frozen=True)
class TrackerReport:
    """Everything one wearable reported in one TDMA message (USB message 0x84).
    """
    wearableName: str
    anchors: tuple[AnchorMessage, AnchorMessage, AnchorMessage, AnchorMessage]
    accel: tuple[int, int , int]
    gyro: tuple[int, int , int]
    mag: tuple[int, int , int]
    battery: int


# ---------------------------------------------------------------------------
# Calibration results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnchorCalCleaned:
    """The cleaned-up distance between anchors after averaging the survey.

    Attributes:
        anchorInit, anchorReply: The two anchors, always in ANCHOR_IDS order (anchorInit before anchorReply).
        distance_m: Robust average of all kept samples, both directions, in meters.
        stdev_m: Standard deviation of the kept samples, in meters.
        n_used: Number of samples kept after outlier removal.
        n_rejected: Number of samples thrown out as outliers.
        direction_gap_m: |mean(anchorInit->anchorReply) - mean(anchorReply->anchorInit)|. A large gap usually means
            one direction had a blocked line of sight. NaN if only one direction had any data.
    """
    pass

@dataclass(frozen=True)
class AnchorCoordinates:
    """2D anchor positions in the stage frame, in meters.

    ``relativePositions`` maps an anchor ID to its (x, y). After calibration MA is at
    (0, 0).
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
