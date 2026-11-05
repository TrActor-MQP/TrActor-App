# Author: Delia Jasper
# Updated: 2026-11-03

"""Adaptive Extended Kalman Filter (EKF) for one wearable.

What the filter tracks (the state):
    x = [px, py, vx, vy]   position (m) and velocity (m/s) on the stage floor

How it predicts (motion model): constant velocity. Between frames the actor
keeps moving at the same velocity, plus a random acceleration of strength
EKFConfig.accel_sigma_mps2 that accounts for speeding up, slowing and turning.

How it corrects (measurement model): each anchor that replied gives one range.
The predicted range to anchor i is
    h_i(x) = sqrt((px - ax_i)^2 + (py - ay_i)^2)
which is NONLINEAR in the position, which is why this is an *extended* KF:
each update linearizes h around the current estimate using its Jacobian
    dh_i/dpx = (px - ax_i) / h_i,   dh_i/dpy = (py - ay_i) / h_i,   0 for velocity.
Feeding raw ranges (instead of a pre-solved position) means a frame with only
3 (or even 1-2) anchors still helps, and each anchor gets its own noise level.

What makes it adaptive: before and after each update, the rules in
adaptation.py look at the innovations and adjust each anchor's R and the
motion noise Q (they replace the earlier adapt_process_noise /
adapt_measurement_noise stubs).

filterpy's ExtendedKalmanFilter does the core predict/update algebra; it is
only used inside this class, so it can be swapped out without touching the
rest of the app.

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
from tractor.types import AnchorLayout, PositionEstimate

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
    """F for constant velocity: position += velocity * dt, velocity unchanged.

    Written out, for state [px, py, vx, vy]:
        [[1, 0, dt, 0 ],
         [0, 1, 0,  dt],
         [0, 0, 1,  0 ],
         [0, 0, 0,  1 ]]
    """
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F


def process_noise(dt: float, accel_sigma: float) -> np.ndarray:
    """Q for constant velocity driven by random (white-noise) acceleration.

    If the actor gets a random acceleration a during dt, position moves by
    a*dt^2/2 and velocity by a*dt. Taking the covariance of that gives, per
    axis, sigma_a^2 * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]] for (position, velocity).

    Args:
        dt: Time step (s).
        accel_sigma: Random-acceleration standard deviation (m/s^2).

    Returns:
        4 x 4 matrix for [px, py, vx, vy]. x and y are independent (no
        cross terms between the axes).

    Size check: dt = 0.1 s, accel_sigma = 1.5 m/s^2 -> each predict adds
    ~0.75 cm of position uncertainty and ~15 cm/s of velocity uncertainty
    (one standard deviation).
    """
    q_pp = dt ** 4 / 4.0
    q_pv = dt ** 3 / 2.0
    q_vv = dt ** 2
    Q = np.zeros((4, 4))
    for pos, vel in ((0, 2), (1, 3)):  # x axis, then y axis
        Q[pos, pos] = q_pp
        Q[pos, vel] = Q[vel, pos] = q_pv
        Q[vel, vel] = q_vv
    return Q * accel_sigma ** 2


def predicted_ranges(x: np.ndarray, anchors_xy: np.ndarray) -> np.ndarray:
    """h(x): range from the state's position to each anchor, as a column (m x 1).

    Args:
        x: State as a 4 x 1 column (filterpy's shape).
        anchors_xy: (m, 2) positions of the anchors used this frame, in the
            same order as the measured ranges.

    filterpy calls this inside kf.update with ``hx_args=(used_xy,)``.
    """
    diff = x[:2, 0] - anchors_xy  # (m, 2)
    return np.maximum(np.linalg.norm(diff, axis=1), MIN_RANGE_M).reshape(-1, 1)


def range_jacobian(x: np.ndarray, anchors_xy: np.ndarray) -> np.ndarray:
    """H(x): how each predicted range changes with the state (m x 4).

    Row i is the unit vector from anchor i to the wearable, followed by zeros
    for velocity (a range says nothing directly about velocity).

    Meaning: moving 1 cm straight away from anchor i raises its range by
    1 cm; moving 1 cm sideways (perpendicular) barely changes it. That is
    why one anchor alone only pins down the "toward/away" direction, and
    why anchors on different sides of the stage are needed.

    filterpy calls this inside kf.update with ``args=(used_xy,)``.
    """
    diff = x[:2, 0] - anchors_xy
    r = np.maximum(np.linalg.norm(diff, axis=1), MIN_RANGE_M)
    H = np.zeros((len(anchors_xy), 4))
    H[:, :2] = diff / r[:, None]
    return H


def multilaterate(anchors_xy: np.ndarray, ranges: np.ndarray, iterations: int = 10) -> np.ndarray:
    """Position fix from 3+ ranges, used to start (or restart) a track.

    1) Linear guess: subtracting anchor 0's circle equation from each other
       anchor's removes the x^2 + y^2 term and leaves a linear system
           2 (a_i - a_0) . p = |a_i|^2 - |a_0|^2 - (r_i^2 - r_0^2)
       solved by least squares.
    2) A few Gauss-Newton steps on the true (nonlinear) ranges to polish it.

    Args:
        anchors_xy: (m, 2) anchor positions, m >= 3.
        ranges: (m,) measured floor ranges (m).

    Returns:
        (x, y) as a length-2 array.

    All ranges get equal weight here (no per-anchor noise), and there is no
    outlier rejection; nlos_checked_fix wraps this to handle one bad anchor.
    With exactly 3 anchors in a straight line the answer is ambiguous
    (mirror image either side of the line); with 4 corner anchors that can't
    happen.
    """
    # 1) Linear guess, using anchor 0 as the reference.
    a0, r0 = anchors_xy[0], ranges[0]
    A = 2.0 * (anchors_xy[1:] - a0)
    b = (np.sum(anchors_xy[1:] ** 2, axis=1) - np.sum(a0 ** 2)) - (ranges[1:] ** 2 - r0 ** 2)
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    # 2) Gauss-Newton: linearize the ranges around p, solve for a small step, repeat.
    for _ in range(iterations):
        diff = p - anchors_xy
        r = np.maximum(np.linalg.norm(diff, axis=1), MIN_RANGE_M)
        J = diff / r[:, None]  # same unit vectors as range_jacobian
        step = np.linalg.lstsq(J, ranges - r, rcond=None)[0]
        p = p + step
        if np.linalg.norm(step) < 1e-6:  # moved less than 1 micrometer: done
            break
    return p


def nlos_checked_fix(
    anchors_xy: np.ndarray, ranges: np.ndarray, threshold_m: float, ambiguity_ratio: float = 2.0
) -> tuple[np.ndarray, int | None, float]:
    """Position fix that drops one blocked (NLOS) anchor, if there is one.

    A plain fix from all anchors gets pulled toward a blocked anchor's
    too-long range. With 4+ anchors there is a spare, so we can find the
    culprit by leaving each anchor out in turn:

        for each anchor k:
            solve the position from all the OTHER anchors
            disagreement_k = RMS of those anchors' own range residuals
            excess_k       = measured range_k - range_k predicted from that position

    Leaving out the blocked anchor leaves only clean ranges, which agree with
    each other, so its subset has the SMALLEST disagreement. That subset is
    chosen. Its left-out anchor is dropped only if it also reads long by more
    than ``threshold_m`` (blocked signals always read LONG, never short).

    (Picking the largest excess instead, the first version, chose the wrong
    anchor in ~19 % of positions; this criterion in ~11 % at a 0.3 m blockage
    and ~5 % at 0.6 m. It can't reach 0 %: with 4 anchors there's only one
    spare measurement, and from some spots on stage a blocked anchor looks
    the same as another one being off.)

    With only 3 anchors there is no spare (any 2 always fit some position),
    so this falls back to the plain fix.

    Args:
        anchors_xy: (m, 2) anchor positions.
        ranges: (m,) measured floor ranges (m).
        threshold_m: Smallest excess (m) treated as NLOS.
        ambiguity_ratio: The runner-up subset's disagreement must exceed this
            many times the best one's (plus 1 cm) before anything is dropped.

    Returns:
        (xy, dropped_index, excess_m). dropped_index is None when nothing was
        dropped; excess_m is the largest excess found (m), NaN with 3 anchors.
    """
    m = len(ranges)
    if m < 4:
        # No spare anchor: nothing can be tested, use every range.
        return multilaterate(anchors_xy, ranges), None, float("nan")

    candidates = []  # (disagreement, k, excess, fix) for each left-out anchor
    for k in range(m):
        # Boolean mask: True for every anchor except k.
        others = np.arange(m) != k
        fix = multilaterate(anchors_xy[others], ranges[others])
        # How well the remaining anchors agree on this position (m).
        own_residuals = ranges[others] - np.linalg.norm(fix - anchors_xy[others], axis=1)
        disagreement = float(np.sqrt(np.mean(own_residuals ** 2)))
        # How much LONGER the left-out anchor reads than this fix predicts (m).
        # Positive = reads long (what a blockage does).
        excess = ranges[k] - float(np.linalg.norm(fix - anchors_xy[k]))
        candidates.append((disagreement, k, excess, fix))
    # Best (most self-consistent) subset first.
    candidates.sort(key=lambda c: c[0])
    (best_dis, best_k, best_excess, best_fix), (runner_up_dis, *_) = candidates[0], candidates[1]

    # Only drop when the answer is clear: the best subset must agree much
    # better than the runner-up. Near the middle of a 4-corner layout, leaving
    # out the blocked anchor or a different one can fit almost equally well;
    # guessing there drops a clean anchor about as often as the right one, so
    # it's safer to keep them all.
    clear_winner = runner_up_dis > ambiguity_ratio * best_dis + AMBIGUITY_FLOOR_M
    if best_excess > threshold_m and clear_winner:
        # Drop anchor best_k and start from the fix made without it.
        return best_fix, best_k, best_excess
    # Not sure (or nothing reads long enough): use all anchors.
    return multilaterate(anchors_xy, ranges), None, best_excess


# ---------------------------------------------------------------------------
# The filter
# ---------------------------------------------------------------------------


class AdaptiveEKF:
    """Adaptive EKF tracking one wearable from its anchor ranges.

    Usage (the Tracker does this for every wearable):
        ekf = AdaptiveEKF(layout, config)
        estimate = ekf.process({"A1": 7.2, "A2": 9.8, ...}, dt=0.1, superframe=42)

    Note this class takes ranges in METERS (already converted and
    floor-corrected), not raw RANGE RECORDs; tracker.Tracker does that
    conversion. That makes it easy to test with hand-made ranges.

    Attributes worth looking at while debugging:
        x, P          current state and covariance (copies)
        initialized   False until the first fix (and after a failed restart)
        adaptive      AdaptiveState: per-anchor learned noise, Q multiplier,
                      warm-up counter
        rules         the adaptive rules this filter runs
    """

    def __init__(
        self,
        layout: AnchorLayout,
        config: Optional[TractorConfig] = None,
        rules: Optional[Sequence[AdaptationRule]] = None,
        wearable: int = 0,
    ):
        """
        Args:
            layout: Calibrated anchor positions.
            config: App configuration (defaults if None).
            rules: Adaptive rules to run each frame. None = the ones enabled in
                config.adaptation; pass [NoAdaptation()] for a plain EKF.
            wearable: Wearable address, copied into each PositionEstimate.
        """
        self.layout = layout
        self.config = config or TractorConfig()
        self.cfg = self.config.ekf
        self.rules = list(rules) if rules is not None else default_rules(self.config.adaptation)
        self.wearable = wearable

        # filterpy needs a measurement size up front; we pass H and R with the
        # right size on every update, so the value here doesn't matter.
        self.kf = ExtendedKalmanFilter(dim_x=4, dim_z=1)
        # Per-anchor noise memory etc. for the adaptive rules.
        self.adaptive = initial_state(layout.ids, self.cfg)
        # No position yet: the first process() call with enough anchors starts the track.
        self.initialized = False
        # Consecutive frames with a very high NIS (see process()).
        self._bad_frames = 0
        self._start_dropped: str | None = None  # anchor the start NLOS check dropped

    # -- state access ------------------------------------------------------

    @property
    def x(self) -> np.ndarray:
        """Current state [px, py, vx, vy] as a flat array."""
        return self.kf.x[:, 0].copy()

    @property
    def P(self) -> np.ndarray:
        """Current 4 x 4 state covariance."""
        return self.kf.P.copy()

    # -- the three steps ---------------------------------------------------

    def start(self, position_xy: np.ndarray) -> None:
        """(Re)start the track at a position fix, with zero velocity.

        The covariance is set wide (init_pos_sigma, init_vel_sigma) so the
        first few updates can move the estimate freely.

        This only resets the Kalman state. The adaptive memory is reset
        separately in _restart (which is what process() calls).
        """
        # filterpy stores x as a 4 x 1 column vector.
        self.kf.x = np.array([[position_xy[0]], [position_xy[1]], [0.0], [0.0]])
        self.kf.P = np.diag([self.cfg.init_pos_sigma_m ** 2] * 2 + [self.cfg.init_vel_sigma_mps ** 2] * 2)
        self.initialized = True
        self._bad_frames = 0

    def predict(self, dt: float) -> None:
        """Move the state forward by dt seconds with the constant-velocity model.

        Q is scaled by the motion-adaptation rule's current multiplier.

        F and Q are rebuilt every call because dt changes when superframes
        are missed (0.1 s normally, 0.2 s after one missed frame, ...).
        """
        self.kf.F = transition_matrix(dt)
        self.kf.Q = process_noise(dt, self.cfg.accel_sigma_mps2) * self.adaptive.q_scale
        self.kf.predict()

    def update(self, ranges: dict[str, float]) -> FrameContext:
        """Correct the state with this frame's ranges, running the adaptive rules.

        Steps:
            1. Compute each anchor's innovation and its expected spread.
            2. Rules' before_update: set this frame's R per anchor, maybe skip some.
            3. Kalman update with the ranges still in use.
            4. Rules' after_update: e.g. adjust Q for the next predict.

        Args:
            ranges: {anchor_id: floor range in meters} for anchors that replied.

        Returns:
            The FrameContext (innovations, R used, flagged anchors, NIS).

        Must be called after predict() for the same frame (process() does
        this). Ranges for anchors not in the layout are ignored.
        """
        # Keep only anchors we know the position of; fix their order once so
        # ids[i], anchors_xy[i] and z[i] always refer to the same anchor.
        ids = [a for a in ranges if a in self.layout.positions]
        anchors_xy = np.array([self.layout.xy(a) for a in ids])
        z = np.array([ranges[a] for a in ids])

        # 1. Innovation = measured - predicted; hph = state-uncertainty part of its spread.
        H = range_jacobian(self.kf.x, anchors_xy)
        frame = FrameContext(
            anchor_ids=ids,
            innovation=z - predicted_ranges(self.kf.x, anchors_xy)[:, 0],
            hph=np.einsum("ij,jk,ik->i", H, self.kf.P, H),  # diagonal of H P H^T
            r_frame=np.array([self.adaptive.r_var[a] for a in ids]),
            use=np.ones(len(ids), dtype=bool),
        )

        # During the post-start warm-up, keep the anchor the start NLOS check
        # found blocked out of the update (it's back in once warm-up ends).
        if self.adaptive.warmup_frames_left > 0 and self._start_dropped in ids:
            frame.use[ids.index(self._start_dropped)] = False
            frame.flagged.add(self._start_dropped)

        # 2. Let the rules adjust R / pick readings.
        for rule in self.rules:
            rule.before_update(frame, self.adaptive)

        # 3. Kalman update with the chosen readings and their per-anchor R.
        #    filterpy calls range_jacobian / predicted_ranges itself, passing
        #    used_xy as the extra argument.
        use = frame.use
        if np.any(use):
            used_xy = anchors_xy[use]
            self.kf.update(
                z[use].reshape(-1, 1),
                HJacobian=range_jacobian,
                Hx=predicted_ranges,
                R=np.diag(frame.r_frame[use]),
                args=(used_xy,),
                hx_args=(used_xy,),
            )
            # NIS = nu^T S^-1 nu: one "surprise" number for the whole frame.
            # (kf.y and kf.S are the innovation and its covariance that
            # filterpy stored during the update above.)
            frame.nis = float((self.kf.y.T @ np.linalg.solve(self.kf.S, self.kf.y)).item())

        # 4. Rules that react to the finished update.
        for rule in self.rules:
            rule.after_update(frame, self.adaptive)
        # Count down the post-start warm-up (one frame per update).
        if self.adaptive.warmup_frames_left > 0:
            self.adaptive.warmup_frames_left -= 1
        return frame

    def process(self, ranges: dict[str, float], dt: Optional[float], superframe: int = 0) -> Optional[PositionEstimate]:
        """Handle one frame end to end: start, or predict + update.

        Args:
            ranges: {anchor_id: floor range (m)} for anchors that replied.
            dt: Seconds since the previous frame, or None for the first frame.
            superframe: Copied into the result.

        Returns:
            The new PositionEstimate, or None if the track can't start yet
            (fewer than min_anchors_to_start ranges).

        Cases, in order:
            1. Not started yet, first frame, or gap > max_gap_s:
               start from a fresh fix (needs 3+ anchors, else return None).
            2. Started, but no anchors heard: predict only (the estimate
               coasts on its velocity and its uncertainty grows).
            3. Normal: predict + update. If the filter has been "too
               surprised" for reset_after_bad_frames frames in a row,
               restart from a fresh fix.
        """
        ids = [a for a in ranges if a in self.layout.positions]
        # Enough anchors heard this frame for a direct position fix?
        can_fix = len(ids) >= self.cfg.min_anchors_to_start

        # Start (or restart after a long gap) from a direct position fix.
        if not self.initialized or dt is None or dt > self.cfg.max_gap_s:
            if not can_fix:
                # Can't start here; mark as not started so the next frame tries again.
                self.initialized = False
                return None
            # dropped = anchor left out as blocked by the start NLOS check, or None.
            dropped = self._restart(ranges, ids)
            return self._estimate(superframe, [a for a in ids if a != dropped],
                                  (dropped,) if dropped else (), nis=float("nan"), reinitialized=True)

        self.predict(dt)
        if not ids:
            # Nothing heard this frame: report the prediction alone.
            return self._estimate(superframe, (), (), nis=float("nan"))
        frame = self.update(ranges)

        # Restart if the filter has been badly surprised for many frames in a row
        # (e.g. it locked onto a reflection and can't recover on its own).
        too_surprised = frame.n_used > 0 and frame.nis > self.cfg.reset_nis_ratio * frame.n_used
        self._bad_frames = self._bad_frames + 1 if too_surprised else 0
        if self._bad_frames >= self.cfg.reset_after_bad_frames and can_fix:
            dropped = self._restart(ranges, ids)
            return self._estimate(superframe, [a for a in ids if a != dropped],
                                  (dropped,) if dropped else (), frame.nis, reinitialized=True)

        # Normal frame: report which anchors were used and which were distrusted.
        used = tuple(a for a, u in zip(frame.anchor_ids, frame.use) if u)
        return self._estimate(superframe, used, tuple(sorted(frame.flagged)), frame.nis)

    # -- helpers -----------------------------------------------------------

    def _restart(self, ranges: dict[str, float], ids: list[str]) -> str | None:
        """Start the track from an NLOS-checked position fix.

        Also resets the adaptive memory (every anchor back to the default
        noise, Q multiplier back to 1) and starts the warm-up countdown.

        Args:
            ranges: {anchor_id: floor range (m)} for this frame.
            ids: The anchors from ``ranges`` that are in the layout (3+).

        Returns:
            The anchor dropped as blocked, or None.
        """
        anchors_xy = np.array([self.layout.xy(a) for a in ids])
        fix, dropped, excess = nlos_checked_fix(
            anchors_xy, np.array([ranges[a] for a in ids]),
            self.cfg.start_nlos_threshold_m, self.cfg.start_nlos_ambiguity_ratio,
        )
        self.start(fix)
        # Fresh noise memory: a restart usually means the old estimates were wrong.
        self.adaptive = initial_state(self.layout.ids, self.cfg)
        self.adaptive.warmup_frames_left = self.cfg.start_warmup_frames
        self._start_dropped = None
        if dropped is None:
            return None
        # Start the blocked anchor out distrusted, with its excess as its noise
        # level. Otherwise the noise learning sees the GOOD anchors disagree with
        # the blocked one and, at a fresh start, can't tell which side is wrong.
        # It still re-trusts the anchor within ~0.5 s once its path clears.
        # (dropped is an index into ids; turn it into the anchor's name.)
        blocked = ids[dropped]
        # Only seed the distrust if noise learning is running: it is what
        # un-learns the distrust if the guess was wrong or the path clears.
        # Without it (plain EKF) a wrong guess would distrust a clean anchor forever.
        if any(isinstance(rule, NoiseLearning) for rule in self.rules):
            sigma_max = self.config.adaptation.noise_sigma_max_m
            self.adaptive.r_var[blocked] = min(excess, sigma_max) ** 2
        self._start_dropped = blocked  # kept out of updates until warm-up ends
        return blocked

    def _estimate(self, superframe, used, flagged, nis, reinitialized=False) -> PositionEstimate:
        """Package the current filter state into a PositionEstimate.

        Args:
            superframe: Superframe number to stamp on it.
            used: Anchors whose ranges went into this frame.
            flagged: Anchors distrusted this frame.
            nis: This frame's NIS (NaN if there was no update).
            reinitialized: True if the track (re)started this frame.
        """
        px, py, vx, vy = self.x
        return PositionEstimate(
            wearable=self.wearable, superframe=superframe, x=px, y=py, vx=vx, vy=vy,
            cov=self.P, nis=nis, used_anchors=tuple(used), flagged_anchors=tuple(flagged),
            reinitialized=reinitialized,
        )
