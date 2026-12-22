# Author: Delia Jasper
# Updated: 2026-12-20

"""Data containers passed between stages.

UsbSource (sources.py) builds the raw ones (AnchorMessage, CalMessage,
CalReport, Survey, TrackerReport) from USB frames; calibration and tracking
produce the results (AnchorCalCleaned, AnchorCoordinates, CalibrationResult,
PositionEstimate). Raw types hold DW3000 time units, never meters: twr.py is
the only place they are turned into distances.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Raw measurements (from the master anchor)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AnchorMessage:
    """One single-sided two-way-ranging exchange with one responder.

    Attributes:
        anchorName: The responding anchor ("MA", "A1", "A2", "A3"), or its
            address in hex if it isn't a known anchor (UsbSource.name).
        tround1: Initiator's time from sending the poll to receiving the
            reply, in DW3000 time units. MISSED_REPLY (0xFFFFFFFF) means the
            reply was missed and the entry must be skipped.
        treply1: Responder's time from receiving the poll to sending the
            reply, in DW3000 time units (on the responder's clock).
        timesync: Raw clock-offset reading (signed 16-bit); / 2^26 gives the
            rate difference between the two radios' clocks.
    """
    anchorName: str
    tround1: float
    treply1: float
    timesync: float

# Not used anywhere yet: a wearable's identity, IMU and battery all arrive in
# TrackerReport, and device IDs are kept in UsbSource.wearableIds.
@dataclass(frozen=True)
class WearableAttributes:
    uniqueID: str
    accelX: float
    accelY: float
    gyroZ: float
    batteryLevel: int

@dataclass(frozen=True)
class CalMessage:
    """One SURVEY RAW frame: one anchor ranging to the other three.

    Attributes:
        initAnchor: The initiating anchor ("MA", "A1", ...).
        sequenceNumber: The initiator's own radio sequence number. It starts
            anywhere and goes up by 2 per exchange, so it is NOT a round
            number and can't match frames from different initiators.
        anchor1, anchor2, anchor3: The three responders, in the order the
            frame lists them.
    """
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
    """Everything one wearable reported in one superframe (USB RANGE RECORD, 0x84).

    The ranges and the IMU arrive together, so the tracker uses one report
    for one EKF step (predict, then one joint correction).

    Attributes:
        superframe: u16 from the master anchor, +1 per 100 ms superframe,
            wraps 65535 -> 0. The tracker's only clock (dt comes from it).
        wearableName: "W1", "W2", ... (constants.wearable_name).
        anchors: One AnchorMessage per anchor, in firmware order A1, A2, A3,
            MA. A missed reply has tround1 == MISSED_REPLY.
        imu: (accelX, accelY, gyroZ) in the floor plane, SI units (m/s^2,
            m/s^2, rad/s): the EKF's IMU measurement. Same order as the RANGE
            RECORD (TWR R2, bytes 58-63), which names them by board axes
            (Y up): Accel X, Accel Z, Gyro Y. Which way is "forward" on the
            belt is mapped in tracker.imu_from_report.
        mag: (magX, magY, magZ) in milligauss. Not used yet.
        battery: Percent; 0xFF = unknown.
    """
    superframe: int
    wearableName: str
    anchors: tuple[AnchorMessage, AnchorMessage, AnchorMessage, AnchorMessage]
    imu: tuple[float, float, float]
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
    """2D anchor positions in meters: the frame every tracked position is in.

    ``relativePositions`` maps an anchor ID to its (x, y). From calibration or
    ``load_layout``, MA is at (0, 0) and A1 is on the +x axis (y = 0); the
    other two have y > 0 when ``winding`` is "ccw". Produced by
    ``calibrate`` (CalibrationResult.coords), stored with ``save_layout``.

    TODO(frame): "the other two have y > 0 when winding is ccw" is only true
    for walk-order formations with MA/A1 on adjacent corners. Under the show
    frame (FRAME PLAN, calibration/calibrate.py) this becomes: positions are
    in the SHOW's frame, MA at the origin mark, A1 on the +x stage edge, and
    every anchor inside the stage rectangle (0 <= x <= W, 0 <= y <= D).
    Consider carrying the show id here (or in a wrapper) so a layout from one
    show can't be handed to a Tracker for another.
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

    TODO(frame): add which show / setup this result is for, so the app can
    file it under that show (see calibrate_from_source).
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
    """The filter's estimate for one wearable after one superframe (Tracker.process).

    Attributes:
        wearable: Wearable name ("W1", ...).
        superframe: The superframe of the TrackerReport this estimate used.
        x, y: Position in meters, in the AnchorCoordinates frame.
        theta: Heading in radians, counter-clockwise from +x, in [-pi, pi].
            Only meaningful with the IMU on: UWB ranges can't measure heading.
        anchors_used: Anchors whose range was heard AND accepted (not rejected
            as NLOS) this superframe.
        restarted: True if the track was restarted from a fresh fix while
            processing this report (gap longer than max_gap_s, or lost).
    """
    wearable: str
    superframe: int
    x: float
    y: float
    theta: float
    anchors_used: tuple[str, ...]
    restarted: bool

