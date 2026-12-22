# Author: Delia Jasper
# Updated: 2026-12-20

"""Extended Kalman Filter (EKF) for one wearable.

The state the wearable must track:
    x = [x, y, theta, vx, vy, ax, ay, w]

    x, y      position (m) in the AnchorCoordinates frame
    theta     heading (rad), counter-clockwise from +x, wrapped to [-pi, pi]

    TODO(frame): no math changes needed here (the filter only uses the
    layout's coordinates). Once the show frame exists (FRAME PLAN,
    calibration/calibrate.py), reword: x, y are in the show frame and +x is
    the show's MA -> A1 stage edge. The frame must be right-handed (CCW
    positive, seen from above) for the IMU gyro to agree with it, which the
    "A2/A3 inside the rectangle" mirror rule guarantees, unlike today's
    winding guess.
    vx, vy    velocity (m/s) in the WORLD frame
    ax, ay    acceleration (m/s^2) in the BODY frame (forward, left), which is
              what the IMU measures; rotated by theta into the world frame
    w         yaw rate (rad/s), counter-clockwise positive

Motion model: constant body-frame acceleration and yaw rate over one step.
UWB ranges only see x, y; heading is only observable through the IMU (the
body-frame accel has to agree with how the position actually curves).

Kalman filter key:
    x  (8x1)  state above
    P  (8x8)  uncertainty of x (covariance)
    F  (8x8)  df/dx, linearized motion model, used only to propagate P
    Q  (8x8)  process noise: uncertainty added each predict (model imperfection),
              EKFConfig.q_diag per superframe, scaled by dt / superframe_period_s
    z         one TrackerReport: the m floor ranges + IMU [ax, ay, gyro_z]
    h(x)      what those sensors should read given x (IMU: plus its bias)
    H         dh/dx: ((m+3)x8), range rows stacked on top of the IMU rows
    R         sensor noise, diagonal: one variance per anchor, then the IMU's 3
    predict:  x <- f(x),  P <- F P F^T + Q dt / T
    update:   y = z - h(x),  S = H P H^T + R,  K = P H^T S^-1,
              x <- x + K y,  P <- (I - K H) P

One superframe = one predict + one joint update with everything the
TrackerReport carried (ranges and IMU arrive in the same packet).
Track management (EKF.process): start from a trilateration fix; restart after
a gap longer than max_gap_s, or when almost every range is rejected for
reset_after_bad_frames frames in a row. tests/test_ekf_math.py checks all of
the math above against the textbook equations.

HARDWARE CHECK: the state is 2D only. Anchor and wearable heights are handled
before the filter (twr.to_floor_distance). The filter also assumes all
ranges in one RANGE RECORD were taken at the same instant; in reality the
four replies are spread over ~1-2 ms, which at walking speed (1.5 m/s) is
only a few mm, so this is fine.

Symbolic models (sympy) are written once below and turned into numpy
functions (lambdify) at import, so the Jacobians are always exact derivatives
of the models they belong to.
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

# State vector x (see module docstring for units and frames)
x, y, theta, vx, vy, ax, ay, w = sp.symbols("x y theta vx vy ax ay w")
x_sym = sp.Matrix([x, y, theta, vx, vy, ax, ay, w])
STATE_NAMES = ["x", "y", "theta", "vx", "vy", "ax", "ay", "w"]
ANGLE_IDX = [2]            # states to wrap to [-pi, pi]

dt = sp.Symbol("dt", positive=True)

# Process (motion) model x_{k+1} = f(x_k, dt); its Jacobian is F.
# Body-frame accel (ax, ay) rotated by theta gives world-frame accel (awx, awy).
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

xa, ya = sp.symbols("x_a y_a")   # one anchor's position, passed in per anchor

# IMU model WITHOUT bias: the constant biases (EKFConfig.imu_bias_*) are added
# numerically in EKF.update, so changing them in config.toml needs no
# re-lambdify, and the Jacobian is unaffected (a constant has zero derivative).
h_imu_sym = sp.Matrix([ax, ay, w])

# Range model: floor distance from the tag to one anchor. 2D only: the
# anchor/belt height difference is removed before the filter
# (twr.to_floor_distance), so height doesn't appear here.
uwb_params = [xa, ya]
h_uwb_sym = sp.Matrix([
    [sp.sqrt((x - xa)**2 + (y - ya)**2)]
])

# =============================================================================
# JACOBIANS (symbolic) -> NUMPY FUNCTIONS
# =============================================================================
_xargs = list(x_sym) # type: ignore

F_sym = f_sym.jacobian(_xargs)          # motion model  (8 x 8)
H_imu_sym = h_imu_sym.jacobian(_xargs)  # IMU           (3 x 8), constant selection matrix
H_uwb_sym = h_uwb_sym.jacobian(_xargs)  # one range     (1 x 8), unit vector anchor -> tag

_f = sp.lambdify((_xargs, dt), f_sym, "numpy")
_F = sp.lambdify((_xargs, dt), F_sym, "numpy")
_h_imu = sp.lambdify((_xargs,), h_imu_sym, "numpy")
_H_imu = sp.lambdify((_xargs,), H_imu_sym, "numpy")
_h_uwb = sp.lambdify((_xargs, uwb_params), h_uwb_sym, "numpy")
_H_uwb = sp.lambdify((_xargs, uwb_params), H_uwb_sym, "numpy")

# Numpy wrappers: f / h return flat vectors, F / H return 2D arrays.
def f_fn(state, d):   return np.asarray(_f(state, d), dtype=float).reshape(-1)
def F_fn(state, d):   return np.asarray(_F(state, d), dtype=float)
def h_imu_fn(state):   return np.asarray(_h_imu(state), dtype=float).reshape(-1)
def H_imu_fn(state):   return np.asarray(_H_imu(state), dtype=float)
def h_uwb_fn(state, p):   return np.asarray(_h_uwb(state, p), dtype=float).reshape(-1)
def H_uwb_fn(state, p):   return np.asarray(_H_uwb(state, p), dtype=float)

def wrap(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi

# =============================================================================
# EKF
# =============================================================================
class EKF:
    """The Kalman filter for ONE wearable. Use process() once per TrackerReport.

    Attributes:
        cfg: The EKFConfig the noise / thresholds came from.
        anchors: Anchor positions ranges are measured to.
        Q, R_imu, r_uwb, imu_bias: Process noise, IMU noise, range sigma and
            IMU bias, read from cfg once at construction.
        started: False until the first successful trilateration fix (and
            again after a gap restart, until the next fix).
        rejected: Anchors rejected as NLOS in the last update.
        restarts: How many times the track was restarted (gap or lost).
    """

    def __init__(self, x0, sigma0, anchors: AnchorCoordinates, cfg: EKFConfig | None = None):
        """
        Args:
            x0: Initial state (8,). Replaced by start() before the first update.
            sigma0: Initial covariance (8x8). Restored on every (re)start.
            anchors: Anchor layout.
            cfg: Filter settings, or None for the defaults.
        """
        self.cfg = cfg or EKFConfig()
        self._x = np.asarray(x0, dtype=float).copy() # type: ignore
        self._sigma = np.asarray(sigma0, dtype=float).copy()
        self._sigma0 = self._sigma.copy()   # restored on every (re)start
        self.n = self._x.size
        self.anchors = anchors
        # Noise / bias from config (PLACEHOLDER values until measured on hardware).
        self.Q     = np.diag(np.asarray(self.cfg.q_diag, dtype=float))  # per superframe_period_s
        self.R_imu = np.diag([self.cfg.imu_accel_sigma_mps2**2,
                              self.cfg.imu_accel_sigma_mps2**2,
                              self.cfg.imu_gyro_sigma_rps**2])
        self.imu_bias = np.array([self.cfg.imu_bias_ax_mps2,
                                  self.cfg.imu_bias_ay_mps2,
                                  self.cfg.imu_bias_w_rps])
        self.r_uwb = self.cfg.range_sigma_m                                  # m, per range

        self.started = False
        self.rejected: list[str] = []
        self._bad_frames = 0    # consecutive frames with < 2 accepted ranges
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
            """(Re)initialize: position from trilateration, heading theta0, everything else zero.

            Does nothing (the filter stays un-started) if fewer than
            min_anchors_to_start anchors were heard; process() tries again
            next frame. The covariance goes back to sigma0.
            """
            fix = self.trilaterate(ranges, self.anchors, self.cfg.min_anchors_to_start)
            if fix is None:                  # too few anchors, try again next frame
                return
            self._x = np.array([fix[0], fix[1], theta0, 0, 0, 0, 0, 0], dtype=float)
            # Reset the uncertainty too: after a gap or a lost track the old
            # (small) covariance would make the filter ignore the new data.
            self._sigma = self._sigma0.copy()
            self._bad_frames = 0
            self.started = True

    # -- Filtering Steps ---------------------------------------------------

    def predict(self, dt: float) -> None:
        """Move the state dt seconds ahead with the motion model and grow P.

        F is evaluated at the state BEFORE the move (standard EKF). Q is per
        superframe, so it is scaled by dt / superframe_period_s: a step across
        two dropped superframes adds three superframes' worth of uncertainty.
        """
        F = F_fn(self._x, dt)
        self._x = f_fn(self._x, dt)
        self._x[ANGLE_IDX] = wrap(self._x[ANGLE_IDX])
        self._sigma = F @ self._sigma @ F.T + self.Q * (dt / self.cfg.superframe_period_s)

    def _correct(self, z, h, H, R):
        """Textbook Kalman correction with measurement z, prediction h, Jacobian H, noise R."""
        y = z - h                                    # innovation: measured - expected
        S = H @ self._sigma @ H.T + R                # innovation covariance
        K = self._sigma @ H.T @ np.linalg.inv(S)     # Kalman gain
        self._x = self._x + K @ y
        self._x[ANGLE_IDX] = wrap(self._x[ANGLE_IDX])
        self._sigma = (np.eye(self.n) - K @ H) @ self._sigma   # updated uncertainty

    def update(self, ranges: dict[str, float], imu=None) -> None:
        """One correction for one TrackerReport: its ranges and IMU together.

        Both come from the same packet, so they are stacked into a single
        measurement and corrected once, all linearized about the same prior:
            z = [r_1 .. r_m, ax, ay, w]
            H = [H_uwb (m x 8); H_imu (3 x 8)]
            R = blockdiag(range_sigma^2 * I_m, R_imu)
        imu=None (UWB-only mode) drops the last three rows.

        A range is left out if its anchor isn't in the layout, if the tag is
        predicted to sit right on the anchor (< MIN_RANGE_M, Jacobian
        undefined), or if it is more than nlos_threshold_m from the expected
        range (NLOS; listed in self.rejected). With nothing left, P and x are
        unchanged.
        """
        z, h, H, R = [], [], [], []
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
            R.append(self.r_uwb**2)
        if imu is not None:
            z.extend(np.asarray(imu, float))
            h.extend(h_imu_fn(self._x) + self.imu_bias)
            H.append(H_imu_fn(self._x))
            R.extend(np.diag(self.R_imu))
        if not z:
            return
        self._correct(np.array(z), np.array(h), np.vstack(H), np.diag(R))


    def process(self, dt: float, ranges=None, imu=None):
        """One superframe (one TrackerReport): predict by dt, then one joint update.

        Args:
            dt: Seconds since this wearable's previous report (from superframe
                numbers). Only read once the filter has started, so the first
                record may pass None.
            ranges: {anchor_id: floor distance (m)}; missing anchors just
                aren't in it. NaN / inf entries are dropped.
            imu: [ax, ay, w] in the body frame (forward, left, CCW yaw rate),
                or None for UWB-only. A reading with any NaN / inf is dropped.

        Track management:
            * Not started: try to start from these ranges (needs 3+ anchors);
              no predict / update this frame.
            * dt > max_gap_s: the state is stale; restart from a fresh fix
              (heading back to 0).
            * Fewer than 2 ranges accepted for reset_after_bad_frames frames in
              a row: the filter is lost; restart from a fresh fix, keeping the
              heading (UWB can't measure it).
        """
        # A NaN/inf range (e.g. a missed reply) would corrupt the state forever.
        ranges = {i: r for i, r in (ranges or {}).items() if np.isfinite(r)}
        if imu is not None and not np.all(np.isfinite(imu)):
            imu = None                       # same for a bad IMU reading
        # Too long since the last record -> the old state is stale, start over.
        if self.started and dt > self.cfg.max_gap_s:
            self.started = False
            self.restarts += 1
        if not self.started:
            if ranges:
                self.start(ranges)
            return
        self.predict(dt)
        self.update(ranges, imu)
        if ranges:
            # lost? (almost every range rejected for several frames) -> start over
            accepted = len(ranges) - len(self.rejected)
            self._bad_frames = self._bad_frames + 1 if accepted < 2 else 0
            if self._bad_frames >= self.cfg.reset_after_bad_frames:
                self.restarts += 1
                self.start(ranges, theta0=self._x[2])   # keep heading, UWB can't measure it

    def trilaterate(self, ranges: dict[str, float], anchors: AnchorCoordinates,
                    min_anchors: int = 3, iters: int = 5):
        """2D tag position from >= min_anchors (>= 3) floor distances. Returns np.array([x, y]) or None.

        Step 1 is a closed-form linear least-squares fix; step 2 refines it
        with a few Gauss-Newton iterations against the actual ranges. No NLOS
        check: a blocked anchor at start pulls the fix (the EKF's gating then
        has to cope, or the track restarts once it is noticed as lost).
        """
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