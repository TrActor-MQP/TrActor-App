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

from tractor.config import EKFConfig
from tractor.types import AnchorCoordinates

# Ranges closer than this (m) are skipped, so the Jacobian (which
# divides by the range) never divides by zero.
MIN_RANGE_M = 1e-3

# Every tunable number (Q, R, IMU biases, NLOS threshold, gap / reset limits)
# lives in tractor.config.EKFConfig and is passed to EKF(..., cfg).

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

xa, ya = sp.symbols("x_a y_a")

# IMU model WITHOUT bias: the constant biases (EKFConfig.imu_bias_*) are added
# numerically in EKF.update_imu, so changing them in config.toml needs no
# re-lambdify, and the Jacobian is unaffected (a constant has zero derivative).
h_imu_sym = sp.Matrix([ax, ay, w])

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
    def __init__(self, x0, sigma0, anchors: AnchorCoordinates, cfg: EKFConfig | None = None):
        self.cfg = cfg or EKFConfig()
        self._x = np.asarray(x0, dtype=float).copy() # type: ignore
        self._sigma = np.asarray(sigma0, dtype=float).copy()
        self._sigma0 = self._sigma.copy()   # restored on every (re)start
        self.n = self._x.size
        self.anchors = anchors
        # TODO: Noise / bias from config (PLACEHOLDER defaults until hardware-tuned).
        self.Q     = np.diag(np.asarray(self.cfg.q_diag, dtype=float))  # per superframe_period_s
        self.R_imu = np.diag([self.cfg.imu_accel_sigma_mps2**2,
                              self.cfg.imu_accel_sigma_mps2**2,
                              self.cfg.imu_gyro_sigma_rps**2])
        self.imu_bias = np.array([self.cfg.imu_bias_ax_mps2,
                                  self.cfg.imu_bias_ay_mps2,
                                  self.cfg.imu_bias_w_rps])
        self.r_uwb = self.cfg.range_sigma_m

        self.started = False
        self.rejected: list[str] = []
        self._bad_frames = 0
        self.restarts = 0

    @property
    def x(self):     
        return self._x

    @property
    def sigma(self): 
        return self._sigma

    @property
    def position(self):
        return self._x[0], self._x[1]           # tag (x, y), meters

    @property
    def yaw(self):
        return self._x[2]

    def start(self, ranges: dict[str, float], theta0: float = 0.0) -> None:
            """(Re)initialize: position from trilateration, everything else zero."""
            fix = self.trilaterate(ranges, self.anchors, self.cfg.min_anchors_to_start)
            if fix is None:                  # fewer than 3 anchors, try again next frame
                return
            self._x = np.array([fix[0], fix[1], theta0, 0, 0, 0, 0, 0], dtype=float)
            # Reset the uncertainty too: after a gap or a lost track the old
            # (small) covariance would make the filter ignore the new data.
            self._sigma = self._sigma0.copy()
            self._bad_frames = 0
            self.started = True

    # -- Filtering Steps ---------------------------------------------------

    def predict(self, dt: float) -> None:
        F = F_fn(self._x, dt)                      
        self._x = f_fn(self._x, dt)
        self._x[ANGLE_IDX] = wrap(self._x[ANGLE_IDX])
        self._sigma = F @ self._sigma @ F.T + self.Q * (dt / self.cfg.superframe_period_s)

    def _correct(self, z, h, H, R):
        y = z - h # innovation
        S = H @ self._sigma @ H.T  + R # update covariance
        K = self._sigma @ H.T @ np.linalg.inv(S) # kalman gain
        self._x = self._x + K @ y
        self._x[ANGLE_IDX] = wrap(self._x[ANGLE_IDX])
        self._sigma = (np.eye(self.n) - K @ H) @ self._sigma # update uncertainty

    def update_imu(self, imu): # [ax, ay, gyro_z]
        h = h_imu_fn(self._x) + self.imu_bias
        self._correct(np.asarray(imu, float), h, H_imu_fn(self._x), self.R_imu)

    def update(self, ranges: dict[str, float]) -> None:
        z, h, H = [], [], []
        self.rejected = []
        for i, r in ranges.items():
            if i not in self.anchors.relativePositions:
                continue
            p = self.anchors.xy(i)
            expected = h_uwb_fn(self._x, p)[0]          # distance the filter expects
            if expected < MIN_RANGE_M:
                continue
            if abs(r - expected) > self.cfg.nlos_threshold_m:    # too far off -> NLoS, skip it
                self.rejected.append(i)
                continue
            z.append(r); h.append(expected); H.append(H_uwb_fn(self._x, p))
        if not z:
            return
        self._correct(np.array(z), np.array(h), np.vstack(H), np.eye(len(z)) * self.r_uwb**2)


    def process(self, imu, dt: float, ranges=None):
        """One superframe. imu=None skips the IMU update (UWB-only mode).
        dt is only read once the filter has started, so the first record may pass None."""
        # A NaN/inf range (e.g. a missed reply) would corrupt the state forever.
        ranges = {i: r for i, r in (ranges or {}).items() if np.isfinite(r)}
        # Too long since the last record -> the old state is stale, start over.
        if self.started and dt > self.cfg.max_gap_s:
            self.started = False
            self.restarts += 1
        if not self.started:
            if ranges:
                self.start(ranges)
            return
        self.predict(dt)
        if imu is not None:
            self.update_imu(imu)
        if ranges:
            self.update(ranges)
            # lost? (almost every range rejected for several frames) -> start over
            accepted = len(ranges) - len(self.rejected)
            self._bad_frames = self._bad_frames + 1 if accepted < 2 else 0
            if self._bad_frames >= self.cfg.reset_after_bad_frames:
                self.restarts += 1
                self.start(ranges, theta0=self._x[2])   # keep heading, UWB can't measure it

    def trilaterate(self, ranges: dict[str, float], anchors: AnchorCoordinates,
                    min_anchors: int = 3, iters: int = 5):
        """2D tag position from >= min_anchors (>= 3) floor distances. Returns np.array([x, y]) or None."""
        ids = [i for i in ranges if i in anchors.relativePositions]
        if len(ids) < max(3, min_anchors):
            return None
        A = np.array([anchors.xy(i) for i in ids])
        r = np.array([ranges[i] for i in ids])

        # 1. Closed form: subtract the first anchor's circle from the others -> linear system
        M = 2 * (A[1:] - A[0])
        b = (r[0]**2 - r[1:]**2) + (A[1:]**2).sum(1) - (A[0]**2).sum()
        p = np.linalg.lstsq(M, b, rcond=None)[0]

        # 2. Refine against the actual ranges (Gauss-Newton)
        for _ in range(iters):
            diff = p - A
            pred = np.maximum(np.linalg.norm(diff, axis=1), MIN_RANGE_M)
            J = diff / pred[:, None]
            p = p + np.linalg.lstsq(J, r - pred, rcond=None)[0]
        return p