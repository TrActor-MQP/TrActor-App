# Author: Delia Jasper
# Updated: 2026-11-11

# TODO: REDO THIS AFTER TALKING WITH TABOR, ALL WRONG

"""Adaptive Extended Kalman Filter (EKF) for one wearable.

The state the wearable must track:
    x = [px, py, pz, theta vx, vy, vz]   position (m) and velocity (m/s) on the stage floor

Adaptive error correction will be added if EKF works and I can get it to work.

filterpy's ExtendedKalmanFilter will be utilized

One frame, end to end (AdaptiveEKF.process):

    first frame / long gap?  -- yes -> NLOS-checked position fix -> start()
            | no
    predict(dt)                 move the state forward with constant velocity
            |
    update(ranges)              innovations -> adaptive rules -> Kalman update
            |
    stuck for 10+ frames?    -- yes -> restart from a fresh fix
            |
    PositionEstimate

Kalman filter refresher (what each matrix means here):
    x  (4x1)  state [px, py, vx, vy]
    P  (4x4)  uncertainty of x (covariance)
    F  (4x4)  how x moves forward in dt (transition_matrix)
    Q  (4x4)  uncertainty ADDED by each predict, i.e. unknown accelerations
              (process_noise)
    z  (mx1)  the m ranges measured this frame
    h(x)      ranges predicted from x (predicted_ranges)
    H  (mx4)  derivative of h(x), the linearized measurement model (range_jacobian)
    R  (mxm)  range noise, diagonal, one variance per anchor (set by the rules)
    predict:  x <- F x,   P <- F P F^T + Q
    update:   y = z - h(x),  S = H P H^T + R,  K = P H^T S^-1,
              x <- x + K y,  P <- (I - K H) P

HARDWARE CHECK: the state is 2D only. Anchor and wearable heights are handled
before the filter (twr.to_floor_distance). The filter also assumes all
ranges in one RANGE RECORD were taken at the same instant; in reality the
four replies are spread over ~1-2 ms, which at walking speed (1.5 m/s) is
only a few mm, so this is fine.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from filterpy.kalman import ExtendedKalmanFilter

from tractor.config import TractorConfig
from tractor.tracking.adaptation import (
    AdaptationRule,
    FrameContext,
    NoiseLearning,
    default_rules,
    initial_state,
)
from tractor.types import AnchorCoordinates, PositionEstimate

# Ranges closer than this (m) are treated as this, so the Jacobian (which
# divides by the range) never divides by zero.
MIN_RANGE_M = 1e-3

# Added to the ambiguity test in nlos_checked_fix, so two subsets that both
# agree to within noise (a few mm apart) never count as a "clear winner".
AMBIGUITY_FLOOR_M = 0.01


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def transition_matrix(dt: float) -> np.ndarray:
    '''
        The transition matrix A [7x7]
        [x, y, z, theta, vx, vy, vz]
    '''
    A = np.eye(7)
    # TODO: Create transition matrix and get it checked by Tabor probably
    return A


def process_noise(dt: float, accel_sigma: float) -> None:
    # Will return Q value for sensor noise
    # TODO: Is sensor noise only UWB or UWB and IMU
    # TODO: Do the math
    pass


def predicted_ranges(x: np.ndarray, anchors_xy: np.ndarray) -> None:
    # Will return H
    pass


def range_jacobian(x: np.ndarray, anchors_xy: np.ndarray) -> None:
    pass


def multilaterate(anchors_xy: np.ndarray, ranges: np.ndarray, iterations: int = 10) -> None:
    pass


def nlos_checked_fix(anchors_xy: np.ndarray, ranges: np.ndarray, threshold_m: float, ambiguity_ratio: float = 2.0) -> None:
    pass


# ---------------------------------------------------------------------------
# The filter
# ---------------------------------------------------------------------------


class EKF:

    def __init__(
        self,
        layout: AnchorCoordinates,
        wearable: str,
        datain: int # TODO: figure out what data will be passed into the EKF from wearable 
    ):
        """
        Args:
            layout: Calibrated anchor positions.
            config: App configuration (defaults if None).
            rules: Adaptive rules to run each frame. None = the ones enabled in
                config.adaptation; pass [NoAdaptation()] for a plain EKF.
            wearable: Wearable address, copied into each PositionEstimate.
        """

    @property
    def x(self) -> None:
        # Returns state matrix [7x1]
        # [x, y, z, theta, vx, vy, vz]
        pass

    @property
    def Sigma(self) -> None:
        # Returns covariance matrix [7x7]
        pass

    

    # -- the three steps ---------------------------------------------------

    def start(self, position_xy: np.ndarray) -> None:
        pass

    def predict(self, dt: float) -> None:
        pass

    def update(self, ranges: dict[str, float]) -> None:
        pass

    def process(self, ranges: dict[str, float], dt: Optional[float], superframe: int = 0) -> None:
        pass

    # -- helpers -----------------------------------------------------------

    def _restart(self, ranges: dict[str, float], ids: list[str]) -> None:
        pass

    def _estimate(self, superframe, used, flagged, nis, reinitialized=False) -> None:
        pass