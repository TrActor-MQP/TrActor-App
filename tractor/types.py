# Author: Delia Jasper
# Updated: 2026-11-03

"""Data containers passed between the parts of the TrActor desktop app.

Every stage of the pipeline (input -> ranging math -> calibration / tracking)
takes these simple objects in and hands these simple objects out. None of them
know where the data came from (USB-C, simulator or a saved log), which is what
keeps the stages independent and easy to test.

Units: distances in meters, times in seconds unless a field name says
``ticks`` (DW3000 ticks, see ``constants.DW_TIME_UNIT_S``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Gaussian:
    """A Gaussian belief: a mean vector and its covariance matrix."""

    mean: np.ndarray
    cov: np.ndarray


# ---------------------------------------------------------------------------
# Raw input (what arrives over USB-C, before any math)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SurveySample:
    """One anchor-to-anchor ranging exchange from the calibration survey.

    The master anchor forwards one SURVEY RAW (0x82) USB message per CAL RANGE
    R2 packet, and each R2 holds three of these (one per responder).

    Attributes:
        initiator: Anchor that sent CAL RANGE INIT ("MA", "A1", ...).
        responder: Anchor that answered with CAL RANGE R1.
        seq: Sequence number of the INIT; groups the three responses of one exchange.
        tround1: Initiator's INIT TX -> R1 RX time, in DW3000 ticks.
        treply1: Responder's INIT RX -> R1 TX time, in DW3000 ticks.
        timesync: Initiator's raw clock-offset reading on that R1 (signed 16-bit).
    """

    initiator: str
    responder: str
    seq: int
    tround1: int
    treply1: int
    timesync: int


@dataclass(frozen=True)
class RangeEntry:
    """One wearable-to-anchor exchange inside a tracking RANGE RECORD.

    Same fields as a survey sample, but the wearable is always the initiator.
    ``tround1 == constants.MISSED_REPLY`` means the wearable never heard this
    anchor's R1, so the entry must be skipped.
    """

    anchor: str
    tround1: int
    treply1: int
    timesync: int


@dataclass(frozen=True)
class RangeRecord:
    """Everything one wearable reported in one superframe (USB message 0x84).

    Attributes:
        superframe: 16-bit superframe number from the TDMA beacon (wraps at 65536).
        wearable: Short address the master anchor assigned to the wearable.
        entries: One RangeEntry per anchor, in R1 reply order (A1, A2, A3, MA).
        imu_raw: Raw (accel X, accel Z, gyro Y) counts, or None. Unused until heading work starts.
    """

    superframe: int
    wearable: int
    entries: tuple[RangeEntry, ...]
    imu_raw: Optional[tuple[int, int, int]] = None


# ---------------------------------------------------------------------------
# Calibration results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairDistance:
    """The cleaned-up distance between two anchors after averaging the survey.

    Attributes:
        a, b: The two anchors, always in ANCHOR_IDS order (a before b).
        distance_m: Robust average of all kept samples, both directions, in meters.
        spread_m: Standard deviation of the kept samples, in meters.
        n_used: Number of samples kept after outlier removal.
        n_rejected: Number of samples thrown out as outliers.
        direction_gap_m: |mean(a->b) - mean(b->a)|. A large gap usually means
            one direction had a blocked line of sight.
    """

    a: str
    b: str
    distance_m: float
    spread_m: float
    n_used: int
    n_rejected: int
    direction_gap_m: float


@dataclass(frozen=True)
class AnchorLayout:
    """2D anchor positions in the stage frame, in meters.

    ``positions`` maps an anchor ID to its (x, y). After calibration MA is at
    (0, 0) and A1 is on the +x axis (see calibration/solve.py).
    """

    positions: dict[str, tuple[float, float]]

    @property
    def ids(self) -> tuple[str, ...]:
        """Anchor IDs in a stable order."""
        return tuple(self.positions)

    def xy(self, anchor_id: str) -> np.ndarray:
        """Position of one anchor as a length-2 numpy array (meters)."""
        return np.asarray(self.positions[anchor_id], dtype=float)


@dataclass
class CalibrationResult:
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
        wearable: Wearable short address.
        superframe: Superframe number this estimate belongs to.
        x, y: Position in the stage frame (meters).
        vx, vy: Velocity (meters/second).
        cov: 4x4 state covariance for [x, y, vx, vy].
        nis: Normalized innovation squared for this update (a "how surprised was
            the filter" score; about equal to the number of anchors used when
            things are healthy).
        used_anchors: Anchors whose ranges went into this update.
        flagged_anchors: Anchors the adaptive rules distrusted this frame
            (likely blocked line of sight).
        reinitialized: True if the filter restarted from a fresh position fix.
    """

    wearable: int
    superframe: int
    x: float
    y: float
    vx: float
    vy: float
    cov: np.ndarray
    nis: float
    used_anchors: tuple[str, ...]
    flagged_anchors: tuple[str, ...] = ()
    reinitialized: bool = False
