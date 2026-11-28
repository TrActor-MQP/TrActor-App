# Author: Delia Jasper
# Updated: 2026-11-11

# TODO: REDO THIS AFTER TALKING WITH TABOR, ALL WRONG

"""Adaptive Extended Kalman Filter (EKF) for one wearable.

The state the wearable must track:
    x = [x, y, theta, vx, vy, ax. ay, yaw]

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
import sympy as sp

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

# --- State vector x ---
x, y, theta, vx, vy, ax, ay, w = sp.symbols("x y theta vx vy ax ay yaw")
x_sym = sp.Matrix([x, y, theta, vx, vy, ax, ay, w])
STATE_NAMES = ["x", "y", "theta", "vx", "vy", "ax", "ay", "yaw"]
ANGLE_IDX = [2]            # states to wrap to [-pi, pi]

dt = sp.Symbol("dt", positive=True)

# --- Process model x_{k+1} = f(x_k, u_k, dt) ---
c, s = sp.cos(theta), sp.sin(theta)
awx = c * ax - s * ay
awy = s * ax + c * ay
f_sym = sp.Matrix([
    x + vx * dt + awx * dt**2 / 2,
    y + vy * dt + awy * dt**2 / 2,
    theta + (w * dt),
    vx + awx * dt,
    vy + awy * dt,
    ax,
    ay,
    w
])

# TODO: DEFINE BIASES AFTER HARDWARE TESTING (average readings while stationary)
BIAS_AX = 0.0      # m/s^2
BIAS_AY = 0.0      # m/s^2
BIAS_YAW = 0.0     # rad/s
xa, ya = sp.symbols("x_a y_a")

h_imu_sym = sp.Matrix([
    ax,
    ay,
    w  # gyro
])

uwb_params = [xa, ya] # do i need to care about height
h_uwb_sym = sp.Matrix([
    [sp.sqrt((x - xa)**2 + (y - ya)**2)]
])


# =============================================================================
# JACOBIANS (symbolic) -> NUMPY FUNCTIONS
# =============================================================================
_xargs, _pargs = list(x_sym), list(uwb_params) # type: ignore

F_sym = f_sym.jacobian(_xargs)                          # state model  (8 x 8)
H_imu_sym = h_imu_sym.jacobian(_xargs)
H_uwb_sym = h_uwb_sym.jacobian(_xargs)

_f = sp.lambdify((_xargs, dt), f_sym, "numpy")
_G = sp.lambdify((_xargs, dt), F_sym, "numpy")
_h_imu = sp.lambdify((_xargs, _pargs), h_imu_sym, "numpy")
_H_imu = sp.lambdify((_xargs, _pargs), H_imu_sym, "numpy")
_h_uwb = sp.lambdify((_xargs, uwb_params), h_uwb_sym, "numpy")
_H_uwb = sp.lambdify((_xargs, uwb_params), H_uwb_sym, "numpy")

def f_fn(state, d):   return np.asarray(_f(state, d), dtype=float).reshape(-1)
def G_fn(state, d):   return np.asarray(_G(state, d), dtype=float)
def h_imu_fn(state, p):   return np.asarray(_h_imu(state, p), dtype=float).reshape(-1)
def H_imu_fn(state, p):   return np.asarray(_H_imu(state, p), dtype=float)
def h_uwb_fn(state, p):   return np.asarray(_h_uwb(state, p), dtype=float).reshape(-1)
def H_uwb_fn(state, p):   return np.asarray(_H_uwb(state, p), dtype=float)

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def numerical_jacobian(current, state, eps=1e-6):
    """Central differences - used to verify the symbolic Jacobians."""
    y0 = current(state)
    J = np.zeros((y0.size, state.size))
    for i in range(state.size):
        e = np.zeros_like(state); e[i] = eps
        J[:, i] = (current(state + e) - current(state - e)) / (2 * eps)
    return J

# =============================================================================
# 3. EKF
# =============================================================================
class EKF:
    def __init__(self, x0, P0):
        self.x = np.asarray(x0, dtype=float).copy() # type: ignore
        self.P = np.asarray(P0, dtype=float).copy()
        self.n = self.x.size
        layout: AnchorCoordinates

    @property
    def x(self) -> None:
        pass

    @property
    def Sigma(self) -> None:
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