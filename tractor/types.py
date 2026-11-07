# Author: Delia Jasper
# Updated: 2026-11-03

"""Data containers passed between the parts of the TrActor desktop app.

Every stage of the pipeline (input -> ranging math -> calibration / tracking)
takes these simple objects in and hands these simple objects out. None of them
know where the data came from (USB-C, simulator or a saved log), which is what
keeps the stages independent and easy to test.

Units: distances in meters, times in seconds unless a field name says
``ticks`` (DW3000 ticks, see ``constants.DW_TIME_UNIT_S``).

Which stage makes / uses each type:

    CalSample      made by a DataSource          -> calibration.calibrate
    RangeEntry        part of a RangeRecord
    RangeRecord       made by a DataSource          -> tracking.Tracker.process
    PairDistance      made by calibration/clean.py  -> calibration/solve.py
    AnchorLayout      made by calibration           -> tracking (and anchors.toml)
    CalibrationResult made by calibration.calibrate -> the GUI / caller
    PositionEstimate  made by tracking.AdaptiveEKF  -> the GUI / caller
    Gaussian          generic mean + covariance pair (not used by the pipeline yet)

"frozen=True" on a dataclass means its fields can't be changed after it is
created. That is deliberate for raw data: nothing downstream should be able
to quietly edit a measurement.
"""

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
    """NOT DONE: One anchor-to-anchor ranging exchange from the calibration survey.

    There are six pairs of anchors, each measured in both directions (a->b and b->a)

    Attributes:
        initiator: Anchor that sent CAL RANGE INIT, should always be "MA" (the master anchor).
        responder1: The first anchor (unique ID) that answered with CAL RANGE R1.
        tround1: Initiator's INIT TX -> R1 RX time, in DW3000 ticks.
        treply1: Responder's INIT RX -> R1 TX time, in DW3000 ticks.
        timesync1: Initiator's raw clock-offset reading on that responder (signed 16-bit).
        responder2: The second anchor (unique ID)v that answered with CAL RANGE R2.
        tround2: Initiator's INIT TX -> R2 RX time, in DW3000 ticks.
        treply2: Responder's INIT RX -> R2 TX time, in DW3000 ticks.
        timesync2: Initiator's raw clock-offset reading on that responder (signed 16-bit).
        responder3: The third anchor (unique ID) that answered with CAL RANGE R3.
        tround3: Initiator's INIT TX -> R3 RX time, in DW3000 ticks.
        treply3: Responder's INIT RX -> R3 TX time, in DW3000 ticks.
        timesync3: Initiator's raw clock-offset reading on that responder (signed 16-bit).

    TODO: Figure out how many samples produce good outcomes
    TODO: Figure out hardware ID mapping
    TODO: Make sure missed replies are dropped
    """

    initiator: str
    responder1: str
    tround1: int
    treply1: int
    timesync1: int
    responder2: str
    tround2: int
    treply2: int
    timesync2: int
    responder3: str
    tround3: int
    treply3: int
    timesync3: int


@dataclass(frozen=True)
class RangeEntry:
    """One wearable-to-anchor exchange inside a tracking RANGE RECORD.

    Wearable is always the initiator.

    Attributes:
        anchor: UniqueID for relevant anchor ("MA", "A1", "A2", "A3").
        tround1: Wearable's INIT TX -> this anchor's R1 RX, in DW3000 ticks
            (counted on the WEARABLE's clock).
        treply1: Anchor's INIT RX -> R1 TX, in DW3000 ticks (counted on the
            ANCHOR's clock).
        timesync: Clock-offset reading the WEARABLE took when it received this
            anchor's R1 (signed 16-bit, see constants.TIMESYNC_SCALE).

    HARDWARE CHECK: the anchors don't know Tround1, the wearable does, and
    the wearable doesn't know Treply1 until the anchor puts it in its R1.
    So the wearable has to collect every anchor's Treply1 and its own
    Tround1 + Timesync and send all of them in its R2. Confirm the firmware
    pairs each Tround1 with the Treply1 from the SAME anchor.
    """

    anchor: str
    tround1: int
    treply1: int
    timesync: int


@dataclass(frozen=True)
class RangeRecord:
    """Everything one wearable reported in one TDMA message (USB message 0x84).

    Attributes:
        superframe: 16-bit superframe number from the TDMA beacon (wraps at 65536).
        wearableID: Unique identifier the master anchor assigns to a wearable.
        entries: One RangeEntry per anchor, in R1 reply order (A1, A2, A3, MA).
        imu_raw: Raw (accel X, accel Z, gyro Y) counts, from wearable

    The tracker uses ``superframe`` to work out how much time passed since
    this wearable's previous record (difference x 100 ms), and ``wearableID``
    to pick which wearable object's filter to update. 

    HARDWARE CHECK: the entry ORDER doesn't matter to the code (each entry
    names its anchor), but ``superframe`` must be the number from the beacon
    of the superframe the ranging happened in, not the one the record was
    forwarded in, or dt will be wrong whenever the forwarding is delayed.
    """

    superframe: int
    wearableID: int
    entries: tuple[RangeEntry, RangeEntry, RangeEntry, RangeEntry]
    imu_raw: tuple[float, float, float]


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

    anchorInit: str # was a
    anchorReply: str # was b
    distance_m: float
    stdev_m: float
    n_used: int
    n_rejected: int
    direction_gap_m: float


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

    Attributes:
        ok: True if the layout passed every check and can be used for tracking.
        layout: The solved layout (also filled in on failure when a solve was
            possible, so the GUI can show what went wrong), or None.
        pairs: The six cleaned pair distances that went into the solver.
        residuals_m: Per pair, solved distance minus measured distance (meters).
        rms_residual_m: Root-mean-square of the residuals (meters).
        reasons: Why the calibration failed; empty when ok is True.
        warnings: Problems that didn't fail the run but are worth showing.

    How to read one on the real stage:
        * ok True, no warnings: use ``layout``.
        * ok True, with warnings: usable, but look at the named pair (often
          someone was standing between two anchors during the survey).
        * ok False, layout None: the survey data couldn't be solved at all
          (missing anchor, impossible triangle, anchors in a line).
        * ok False, layout set: it solved, but the result doesn't match the
          measurements well enough; ``residuals_m`` shows which pair is off.
    """

    ok: bool
    layout: Optional[AnchorLayout]
    pairs: list[PairDistance] = field(default_factory=list)
    residuals_m: dict[tuple[str, str], float] = field(default_factory=dict)
    rms_residual_m: float = float("nan")
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Tracking results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PositionEstimate:
    """The filter's estimate for one wearable after one superframe.

    Attributes:
        wearableID: Wearable uniqueID.
        superframe: Superframe number this estimate belongs to.
        x, y: Position in the stage frame (meters).
        vx, vy: Velocity (meters/second).
        used_anchors: Anchors whose ranges went into this update.
        flagged_anchors: Anchors the adaptive rules distrusted this frame, likely NLoS.

    Coordinates are in the same frame as the AnchorLayout the tracker was
    given (MA at the origin, A1 on +x). The position uncertainty in meters is
    roughly sqrt(cov[0, 0]) in x and sqrt(cov[1, 1]) in y.
    """

    # TODO: These should be corrected coordinates

    wearableID: int
    superframe: int
    x: float
    y: float
    z: float 
    theta: float
    vx: float
    vy: float
    vz: float
    used_anchors: tuple[str, ...]
    flagged_anchors: tuple[str, ...] = ()
