# Author: Delia Jasper
# Updated: 2026-11-11

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# BASIC DATA TYPES

@dataclass(frozen=True)
class AnchorMessage:
    anchorName: str # MA, A1, A2, A3
    tround1: float
    treply1: float
    timesync: float

# may not be needed
@dataclass(frozen=True)
class WearableAttributes:
    uniqueID: str
    accelX: float # axis will likely change
    accelY: float # axis will likely change
    gyroZ: float # axis will likely change
    batteryLevel: int

@dataclass(frozen=True)
class AnchorCalRaw: 
    """One MA transmission during calibration ranging. There are six pairs of 
    anchors, each measured in both directions (a->b and b->a)
    """
    # Init (MA), Reply (A1), tround1, treply1, timesync
    pair1A: tuple[str, str, float, float, float]
    # Init (A1), Reply (MA), tround1, treply1, timesync
    pair1B: tuple[str, str, float, float, float]
    # Init (MA), Reply (A2), tround1, treply1, timesync
    pair2A: tuple[str, str, float, float, float]
    # Init (A2), Reply (MA), tround1, treply1, timesync
    pair2B: tuple[str, str, float, float, float]
    # Init (MA), Reply (A3),tround1, treply1, timesync
    pair3A: tuple[str, str, float, float, float]
    # Init (A3), Reply (MA),tround1, treply1, timesync
    pair3B: tuple[str, str, float, float, float]
    # Init (A1), Reply (A2),tround1, treply1, timesync
    pair4A: tuple[str, str, float, float, float]
    # Init (A2), Reply (A1),tround1, treply1, timesync
    pair4B: tuple[str, str, float, float, float]
    # Init (A1), Reply (A3),tround1, treply1, timesync
    pair5A: tuple[str, str, float, float, float]
    # Init (A3), Reply (A1),tround1, treply1, timesync
    pair5B: tuple[str, str, float, float, float]
    # Init (A2), Reply (A3),tround1, treply1, timesync
    pair6A: tuple[str, str, float, float, float]
    # Init (A3), Reply (A2),tround1, treply1, timesync
    pair6B: tuple[str, str, float, float, float]

@dataclass(frozen=True)
class TrackerReport:
    """Everything one wearable reported in one TDMA message (USB message 0x84).
    """
    superframe: int # TODO: check with Chase that this changes, the goal is to keep time
    wearableName: str
    anchors: tuple[AnchorMessage, AnchorMessage, AnchorMessage, AnchorMessage]
    accel: tuple[float, float, float]
    gyro: tuple[float, float, float]
    mag: tuple[float, float, float]
    battery: int


# ---------------------------------------------------------------------------
# Calibration results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnchorCalCleaned:
    """The cleaned-up distance between two anchors after averaging the survey.
    One per pair (six for four anchors). This is a distance, not coordinates.

    Attributes:
        anchorA, anchorB: The pair, in ANCHOR_IDS order (e.g. "MA", "A1").
        distance_m: Average of all kept samples, both directions, in meters.
        stdev_m: Standard deviation of the kept samples, in meters.
        n_used: Number of samples kept after outlier removal.
        n_rejected: Number of samples not used (outliers, or a direction with
            too few samples).
        direction_gap_m: |mean(A->B) - mean(B->A)|. A large gap usually means
            one direction had a blocked line of sight. NaN if only one
            direction was usable.
    """
    anchorA: str
    anchorB: str
    distance_m: float
    stdev_m: float
    n_used: int
    n_rejected: int
    direction_gap_m: float

@dataclass(frozen=True)
class AnchorCoordinates:
    """2D anchor positions 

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
class CalibrationResult:
    """Outcome of one anchor-calibration run.

    Attributes:
        finished: True if calibration succeeded and ``coords`` can be used.
        coords: Solved anchor positions. Also filled when only validation
            failed, so the bad layout can be inspected; None if solving never ran.
        pairDistances: The clean pair distances that were solved from.
        residuals: {(a, b): solved - measured distance (m)} per pair.
        rms_residual_m: RMS of ``residuals`` (NaN if solving never ran).
        warnings: Non-fatal problems to show the user.
        reasons: Why calibration failed (empty if finished).
    """
    finished: bool
    coords: AnchorCoordinates | None
    pairDistances: list[AnchorCalCleaned]
    residuals: dict[tuple[str, str], float]
    rms_residual_m: float
    warnings: list[str]
    reasons: list[str]

# ---------------------------------------------------------------------------
# Tracking results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PositionEstimate:
    """The filter's estimate for one wearable after one superframe.
    """
    wearable: str 
    superframe: int 
    x: float 
    y: float 
    theta: float
    anchors_used: tuple[str, ...] 
    restarted: bool 
    
