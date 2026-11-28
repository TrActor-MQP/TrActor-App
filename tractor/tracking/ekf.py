# Author: Delia Jasper
# Updated: 2026-11-28

"""Extended Kalman Filter (EKF) for one wearable.

The state the wearable must track:
    x = [x, y, theta, vx, vy, ax, ay, w]

Kalman filter refresher (what each matrix means here):
    x  (8x1)  state [x, y, theta, vx, vy, ax, ay, yaw_rate]
    P  (8x8)  uncertainty of x (covariance)
    F  (8x8)  df/dx, linearized motion model, used only to propagate P
    Q  (8x8)  uncertainty added each predict (model imperfection)
    z         IMU [ax, ay, gyro_z]  or  the m floor ranges this frame
    h(x)      what that sensor should read given x
    H         dh/dx: (3x8) for IMU, (mx8) for ranges
    R         sensor noise: (3x3) IMU, (mxm) diagonal, one variance per anchor
    predict:  x <- f(x),  P <- F P F^T + Q
    update:   y = z - h(x),  S = H P H^T + R,  K = P H^T S^-1,
            x <- x + K y,  P <- (I - K H) P


HARDWARE CHECK: the state is 2D only. Anchor and wearable heights are handled
before the filter (twr.to_floor_distance). The filter also assumes all
ranges in one RANGE RECORD were taken at the same instant; in reality the
four replies are spread over ~1-2 ms, which at walking speed (1.5 m/s) is
only a few mm, so this is fine.
"""

from __future__ import annotations

import numpy as np
import sympy as sp

from tractor.config import TractorConfig

from tractor.types import AnchorCoordinates

# Ranges closer than this (m) are skipped, so the Jacobian (which
# divides by the range) never divides by zero.
MIN_RANGE_M = 1e-3

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

# State vector x 
x, y, theta, vx, vy, ax, ay, w = sp.symbols("x y theta vx vy ax ay w")
x_sym = sp.Matrix([x, y, theta, vx, vy, ax, ay, w])
STATE_NAMES = ["x", "y", "theta", "vx", "vy", "ax", "ay", "w"]
ANGLE_IDX = [2]            # states to wrap to [-pi, pi]

dt = sp.Symbol("dt", positive=True)

# Process model (F) x_{k+1} = f(x_k, u_k, dt) 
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
BIAS_W = 0.0     # rad/s
xa, ya = sp.symbols("x_a y_a")

h_imu_sym = sp.Matrix([ax + BIAS_AX, ay + BIAS_AY, w + BIAS_W])

uwb_params = [xa, ya] # do i need to care about height
h_uwb_sym = sp.Matrix([
    [sp.sqrt((x - xa)**2 + (y - ya)**2)]
])

# =============================================================================
# JACOBIANS (symbolic) -> NUMPY FUNCTIONS
# =============================================================================
_xargs = list(x_sym) # type: ignore

F_sym = f_sym.jacobian(_xargs) # state model  (8 x 8)
H_imu_sym = h_imu_sym.jacobian(_xargs)
H_uwb_sym = h_uwb_sym.jacobian(_xargs)

_f = sp.lambdify((_xargs, dt), f_sym, "numpy")
_F = sp.lambdify((_xargs, dt), F_sym, "numpy")
_h_imu = sp.lambdify((_xargs,), h_imu_sym, "numpy")
_H_imu = sp.lambdify((_xargs,), H_imu_sym, "numpy")
_h_uwb = sp.lambdify((_xargs, uwb_params), h_uwb_sym, "numpy")
_H_uwb = sp.lambdify((_xargs, uwb_params), H_uwb_sym, "numpy")

def f_fn(state, d):   return np.asarray(_f(state, d), dtype=float).reshape(-1)
def F_fn(state, d):   return np.asarray(_F(state, d), dtype=float)
def h_imu_fn(state):   return np.asarray(_h_imu(state), dtype=float).reshape(-1)
def H_imu_fn(state):   return np.asarray(_H_imu(state), dtype=float)
def h_uwb_fn(state, p):   return np.asarray(_h_uwb(state, p), dtype=float).reshape(-1)
def H_uwb_fn(state, p):   return np.asarray(_H_uwb(state, p), dtype=float)

# Normalizes angles between [-pi, pi]
def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

# =============================================================================
# 3. EKF
# =============================================================================
class EKF:
    def __init__(self, x0, sigma0, anchors: AnchorCoordinates):
        self._x = np.asarray(x0, dtype=float).copy() # type: ignore
        self._sigma = np.asarray(sigma0, dtype=float).copy()
        self.n = self._x.size
        self.anchors = anchors
        # PLACEHOLDERS
        # TODO: GIVE REAL VALUES TO NOISE MATRICES
        self.Q     = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-2, 1e-2, 1e-3])
        self.R_imu = np.diag([0.05**2, 0.05**2, 0.005**2]) # accel, accel, gyro (from datasheet later)
        self.r_uwb = 0.10 # meters, from a static test later

    @property
    def x(self):     
        return self._x

    @property
    def sigma(self): 
        return self._sigma


    # -- Filtering Steps ---------------------------------------------------

    def predict(self, dt: float) -> None:
        F = F_fn(self._x, dt)                      
        self._x = f_fn(self._x, dt)
        self._x[ANGLE_IDX] = wrap(self._x[ANGLE_IDX])
        self._sigma = F @ self._sigma @ F.T + self.Q    

    def _correct(self, z, h, H, R):
        y = z - h # innovation
        S = H @ self._sigma @ H.T  + R # update covariance
        K = self._sigma @ H.T @ np.linalg.inv(S) # kalman gain
        self._x = self._x + K @ y
        self._x[ANGLE_IDX] = wrap(self._x[ANGLE_IDX])
        self._sigma = (np.eye(self.n) - K @ H) @ self._sigma # update uncertainty

    def update_imu(self, imu): # [ax, ay, gyro_z]
        self._correct(np.asarray(imu, float), h_imu_fn(self._x), H_imu_fn(self._x), self.R_imu)

    def update(self, ranges: dict[str, float]) -> None:
        ids = [i for i in ranges
            if i in self.anchors.relativePositions
            and h_uwb_fn(self._x, self.anchors.xy(i))[0] > MIN_RANGE_M]
        if not ids:
            return
        z = np.array([ranges[i] for i in ids])
        h = np.array([h_uwb_fn(self._x, self.anchors.xy(i))[0] for i in ids])
        H = np.vstack([H_uwb_fn(self._x, self.anchors.xy(i)) for i in ids])
        self._correct(z, h, H, np.eye(len(ids)) * self.r_uwb**2)

    def process(self, imu, dt, ranges=None):
        self.predict(dt)
        self.update_imu(imu)
        if ranges:
            self.update(ranges)
