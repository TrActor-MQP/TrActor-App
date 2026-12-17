# Author: Delia Jasper
# Updated: 2026-11-11

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# BASIC DATA TYPES

@dataclass(frozen=True)
class AnchorMessage: # TODO: figure out what wearableIDs look like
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
class CalMessage:
    initAnchor: str
    sequenceNumber: int
    anchor1: AnchorMessage
    anchor2: AnchorMessage
    anchor3: AnchorMessage

@dataclass(frozen=True)
class CalReport:
    """The k-th exchange of each initiator in one survey (one "round").

    The firmware runs all of A1's exchanges, then A2's, A3's and MA's, so the
    messages in one round were NOT measured at the same moment: a round is a
    bookkeeping group. Holds up to 4 CalMessages, in ANCHOR_IDS order; fewer
    if an initiator lost an exchange (survey gap).
    """
    round: int
    calData: tuple[CalMessage, ...]


@dataclass(frozen=True)
class SurveySummary:
    """How complete one survey was: what SURVEY DONE reported vs. what arrived.

    Holds no measurements; those are in Survey.reports.

    Attributes:
        expected: Exchanges the master anchor meant to send (4 x nPerInitiator).
        sent: Exchanges it says it sent (SURVEY DONE); fewer means survey gaps.
        nPerInitiator: Exchanges each anchor initiates (firmware SURVEY_N).
        framesByInitiator: SURVEY RAW frames actually received per anchor.
        gaps: ERROR 3 "survey gap" messages received (exchanges that failed).
        doneReceived: False if SURVEY DONE was lost and the survey was ended
            because every anchor had sent nPerInitiator frames.
    """
    expected: int
    sent: int
    nPerInitiator: int
    framesByInitiator: dict[str, int]
    gaps: int
    doneReceived: bool

    @property
    def received(self) -> int:
        """SURVEY RAW frames received in total."""
        return sum(self.framesByInitiator.values())

    @property
    def complete(self) -> bool:
        """Every planned exchange arrived."""
        return self.received == self.expected


@dataclass(frozen=True)
class Survey:
    """One whole anchor survey: all the data calibration needs.

    ``reports`` holds every measurement (up to nPerInitiator rounds x 4
    initiators x 3 responders); ``summary`` says how complete it is.
    """
    reports: tuple[CalReport, ...]
    summary: SurveySummary

    def messages(self) -> list[CalMessage]:
        """Every CalMessage of the survey, round by round."""
        return [msg for report in self.reports for msg in report.calData]

@dataclass(frozen=True)
class TrackerReport:
    """Everything one wearable reported in one TDMA message (USB message 0x84).
    """
    superframe: int  # u16 from the master anchor, +1 per 100 ms, wraps 65535 -> 0
    wearableName: str  # "W1", "W2", ... (constants.wearable_name)
    anchors: tuple[AnchorMessage, AnchorMessage, AnchorMessage, AnchorMessage]  # A1, A2, A3, MA
    # Board axes (Y up, Z forward, X right). The firmware sends only accel X, accel Z
    # and gyro Y (the ones that matter for walking on a flat stage); the axes it
    # doesn't send are NaN.
    accel: tuple[float, float, float]  # (x, y, z) m/s^2, y = NaN
    gyro: tuple[float, float, float]   # (x, y, z) rad/s, x and z = NaN
    mag: tuple[float, float, float]    # magX, magY, magZ in milligauss
    battery: int  # percent, 0xFF = unknown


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
    
