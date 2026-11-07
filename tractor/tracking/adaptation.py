# Author: Delia Jasper
# Updated: 2026-11-03

# TODO: DEAL WITH THIS LATER IF OTHER THINGS WORK

"""Adaptive rules for the EKF: how the filter keeps up with a changing stage.

A plain Kalman filter uses fixed noise numbers: R (how noisy each range is)
and Q (how unpredictably the actor moves). On a real stage both change all
the time: an actor walks behind a set piece and one anchor's range turns
noisy or reads long; an actor stops, then suddenly crosses the stage. These
rules adjust R and Q on the fly, using the filter's own "innovations".

    innovation  nu_i = measured range_i - range_i predicted from the state
    expected spread of nu_i:  S_ii = (H P H^T)_ii + R_i
                              (state uncertainty + measurement noise)

If innovations are consistently larger than S says they should be, the
filter is trusting something too much.

Each rule is a small class with two hooks that the EKF calls every frame:
    before_update(frame, state)  - may change this frame's R or skip anchors
    after_update(frame, state)   - may change what the next frame uses (Q)
Rules run in list order, and any of them can be left out to compare.

Symbols used below (all per frame, per anchor i):
    nu_i     innovation: measured range minus predicted range (m)
    R_i      variance of the range noise for anchor i (m^2); sigma_i = sqrt(R_i)
    HPH_i    (H P H^T)_ii: the part of the innovation's spread caused by the
             filter's own position uncertainty (m^2)
    S_ii     HPH_i + R_i: total expected spread of nu_i (m^2)
    NIS      nu^T S^-1 nu over all anchors used: one "surprise" number
             per frame; averages about (number of anchors used) when the
             filter's noise numbers are right.

Where the rule objects live: each wearable's AdaptiveEKF has its own list of
rule objects and its own AdaptiveState. Nothing is shared between wearables.

HARDWARE CHECK: all thresholds here were tuned on the simulator, whose NLOS
model is "range reads long by a fixed amount, plus optional random excess".
Real blockages (bodies, flats, metal truss) may behave differently, e.g.
signal lost entirely, or a strong reflection that reads long by meters.
Record real rehearsals (sources.write_log) and replay them with rules
switched on/off to check each rule actually helps.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from tractor.config import AdaptationConfig, EKFConfig


@dataclass
class AdaptiveState:
    """What the adaptive rules remember between frames, for one wearable.

    Attributes:
        r_var: Learned range variance per anchor (m^2). Starts at
            EKFConfig.range_sigma_m^2 for every anchor.
        q_scale: Multiplier on the process noise Q for the next predict.
        nis_history: Recent NIS-per-anchor values (used by MotionAdaptation).
        warmup_frames_left: Frames left in the post-start warm-up. While > 0,
            the filter is still settling and its innovations aren't a fair
            test of the anchors, so NoiseLearning and MotionAdaptation wait.

    This is reset (replaced with a fresh one) every time the track restarts;
    see AdaptiveEKF._restart. For debugging on real hardware,
    ``tracker.filters[wearable].adaptive.r_var`` shows how much the filter
    currently trusts each anchor (sqrt gives sigma in meters).
    """

    r_var: dict[str, float]
    q_scale: float = 1.0
    warmup_frames_left: int = 0
    nis_history: deque = field(default_factory=lambda: deque(maxlen=50))


@dataclass
class FrameContext:
    """One frame's measurements, as the rules see them.

    Arrays all have one entry per anchor in ``anchor_ids``.

    Attributes:
        anchor_ids: Anchors that replied this frame.
        innovation: nu_i = measured - predicted range (m).
        hph: (H P H^T)_ii, how much of the innovation spread comes from the
            filter's own position uncertainty (m^2).
        r_frame: Range variance to use for THIS update (m^2). Rules may raise it.
        use: Whether each range goes into the update. Rules may switch it off.
        flagged: Anchors a rule distrusted this frame.
        nis: Normalized innovation squared of the update (filled in after it).

    Built fresh by AdaptiveEKF.update every frame and thrown away after; the
    rules use it to talk to the EKF (before_update edits r_frame / use /
    flagged; the EKF then uses those for the Kalman update).
    """

    anchor_ids: list[str]
    innovation: np.ndarray
    hph: np.ndarray
    r_frame: np.ndarray
    use: np.ndarray
    flagged: set[str] = field(default_factory=set)
    nis: float = float("nan")

    @property
    def n_used(self) -> int:
        """How many anchors' ranges are still switched on for this update."""
        return int(np.count_nonzero(self.use))


class AdaptationRule:
    """Base class: a rule that does nothing. Override one or both hooks.

    To write a new rule, subclass this and override before_update and/or
    after_update, then add it to the list in default_rules (or pass it via
    AdaptiveEKF(rules=...) / Tracker(rules_factory=...)).
    """

    def before_update(self, frame: FrameContext, state: AdaptiveState) -> None:
        """Called after innovations are computed, BEFORE the Kalman update.

        May change frame.r_frame (this frame's R), frame.use (skip readings),
        frame.flagged, and the long-term memory in ``state``.
        """
        pass

    def after_update(self, frame: FrameContext, state: AdaptiveState) -> None:
        """Called AFTER the Kalman update (frame.nis is filled in).

        May change ``state`` (e.g. state.q_scale for the next predict).
        """
        pass


class NoAdaptation(AdaptationRule):
    """The plain-EKF baseline: fixed R and Q. Useful for comparing."""


class NoiseLearning(AdaptationRule):
    """Learn each anchor's range noise R_i from its recent innovations.

    This is the Sage-Husa / covariance-matching idea from adaptive Kalman
    filtering. Since  E[nu_i^2] = (H P H^T)_ii + R_i,  one frame's estimate of
    R_i is  nu_i^2 - (H P H^T)_ii. That single estimate is very noisy, so it is
    blended into a running value with a forgetting factor b:

        R_i <- b * R_i + (1 - b) * (nu_i^2 - (H P H^T)_ii)

    then clamped between noise_sigma_min^2 and noise_sigma_max^2. An anchor
    whose path is partly blocked gets a larger R_i, so the filter leans on
    the other anchors; when the path clears, R_i comes back down.

    b is asymmetric: ``noise_forgetting_up`` when the new estimate is above the
    current R_i (learn distrust carefully) and ``noise_forgetting_down`` when
    it's below (re-trust quickly). See AdaptationConfig for why.

    Example: an anchor normally at sigma 3 cm starts reading 40 cm long. Each
    frame the one-frame estimate is roughly 0.4^2 = 0.16 m^2, so R moves 5 %
    of the way toward it per frame; after ~2 s (20 frames) sigma is ~0.3 m
    and the filter mostly ignores that anchor. When the path clears, R moves
    20 % of the way down per frame and sigma is back under ~6 cm in 1-2 s.

    Note: this updates R from the CURRENT frame's innovation before the
    gate (NlosGate) looks at it, and it also learns from readings that a
    later rule then drops.
    """

    def __init__(self, cfg: AdaptationConfig):
        """Copy the settings; variances (m^2) are stored, not sigmas."""
        self.b_up = cfg.noise_forgetting_up
        self.b_down = cfg.noise_forgetting_down
        self.r_min = cfg.noise_sigma_min_m ** 2
        self.r_max = cfg.noise_sigma_max_m ** 2

    def before_update(self, frame: FrameContext, state: AdaptiveState) -> None:
        """Blend this frame's evidence into each anchor's R and use it for this update."""
        if state.warmup_frames_left > 0:
            return  # still settling after a start; keep the noise levels as they are
        for i, anchor in enumerate(frame.anchor_ids):
            # What this ONE frame says R_i is. Can be negative (a lucky small
            # innovation); the clip below handles that.
            one_frame_estimate = frame.innovation[i] ** 2 - frame.hph[i]
            # Rising -> slow factor (careful to distrust), falling -> fast (quick to re-trust).
            b = self.b_up if one_frame_estimate > state.r_var[anchor] else self.b_down
            blended = b * state.r_var[anchor] + (1.0 - b) * one_frame_estimate
            # Keep R between the configured floor and ceiling, and remember it.
            state.r_var[anchor] = float(np.clip(blended, self.r_min, self.r_max))
            # Use the freshly learned value for THIS frame's update too.
            frame.r_frame[i] = state.r_var[anchor]


class NlosGate(AdaptationRule):
    """Catch single readings that are statistically too far off (blocked signal).

    For each anchor the test statistic  t_i = nu_i^2 / S_ii  should follow a
    chi-square distribution with 1 degree of freedom when everything is
    healthy, so  t_i > gate_chi2  (6.63 = 99 %) is a 1-in-100 event. A blocked
    line of sight makes the range read long, which shows up as a large t_i.

    gate_mode "inflate": raise this frame's R_i just enough that t_i equals
        the threshold, so the reading still counts but can't drag the estimate.
    gate_mode "drop": leave the reading out this frame (only while at least
        3 anchors remain, so the position stays solvable).

    Difference from NoiseLearning: this acts on ONE frame and forgets it
    straight away (it only changes frame.r_frame, never state.r_var), so it
    reacts instantly to a sudden blockage, while NoiseLearning takes ~2 s.

    Note: the gate tests readings that are too far off in EITHER direction
    (nu^2 is the same for +/-), even though a blockage only makes ranges long.

    Example: sigma 3 cm, filter fairly sure of its position (HPH ~ 1 cm^2),
    so S ~ 10 cm^2. A reading 20 cm off gives t = 400 / 10 = 40 > 6.63: flagged,
    and in "inflate" mode its R is raised to 20^2 / 6.63 - 1 ~ 59 cm^2
    (sigma ~ 7.7 cm) for this frame only.
    """

    # "drop" mode never drops below this many anchors in one frame.
    MIN_ANCHORS_AFTER_DROP = 3

    def __init__(self, cfg: AdaptationConfig):
        """Copy the threshold and check gate_mode (raises ValueError if it's not "inflate"/"drop")."""
        self.chi2 = cfg.gate_chi2
        if cfg.gate_mode not in ("inflate", "drop"):
            raise ValueError(f"gate_mode must be 'inflate' or 'drop', not {cfg.gate_mode!r}")
        self.mode = cfg.gate_mode

    def before_update(self, frame: FrameContext, state: AdaptiveState) -> None:
        """Flag each anchor whose reading is too surprising; inflate or drop it."""
        # Expected spread of each innovation, and how many "spreads^2" off each one is.
        s = frame.hph + frame.r_frame
        t = frame.innovation ** 2 / s
        # Handle the worst readings first, so "drop" removes the most suspicious one.
        for i in np.argsort(-t):
            # Skip readings that look normal, or that are already switched off.
            if t[i] <= self.chi2 or not frame.use[i]:
                continue
            frame.flagged.add(frame.anchor_ids[i])
            if self.mode == "drop" and frame.n_used > self.MIN_ANCHORS_AFTER_DROP:
                frame.use[i] = False
            else:
                # "inflate" mode, or "drop" mode with too few anchors left to drop one.
                # Want nu^2 / (hph + r_new) == chi2  ->  r_new = nu^2 / chi2 - hph
                frame.r_frame[i] = max(frame.innovation[i] ** 2 / self.chi2 - frame.hph[i], frame.r_frame[i])


class MotionAdaptation(AdaptationRule):
    """Scale the process noise Q to how well the motion model is fitting.

    The constant-velocity model assumes the actor keeps its speed and
    direction, give or take Q. When an actor starts, stops or turns sharply,
    the predictions miss and NIS (the normalized innovation squared) rises
    above the number of anchors used; when the actor is steady it sits at or
    below it. We average NIS / n_used over the last ``motion_window`` frames
    and use that ratio (clamped) as the Q multiplier for the next frame.

    Example: an actor standing still sets off at a run. The predictions lag,
    NIS/anchor jumps well above 1, the 5-frame average climbs, and Q is
    multiplied by up to 10 so the filter follows the new velocity quickly.
    Once the actor is moving steadily, the average falls back to ~1 and Q
    returns to normal (never below 1x, see AdaptationConfig.motion_scale_min).

    Caveat: a high NIS can also come from a blocked anchor, not just from
    motion. The NLOS gate and noise learning run first, which keeps most of
    that out of NIS, but a blockage can still raise Q a little.
    """

    def __init__(self, cfg: AdaptationConfig):
        """Copy the window length and the clamp limits for the Q multiplier."""
        self.window = cfg.motion_window
        self.lo = cfg.motion_scale_min
        self.hi = cfg.motion_scale_max

    def after_update(self, frame: FrameContext, state: AdaptiveState) -> None:
        """Set state.q_scale (used by the NEXT predict) from recent NIS per anchor."""
        # Skip during warm-up, when no anchors were used, or if NIS wasn't computed.
        if state.warmup_frames_left > 0 or frame.n_used == 0 or not np.isfinite(frame.nis):
            return
        # NIS per anchor is ~1 when the model fits, whatever the number of anchors.
        state.nis_history.append(frame.nis / frame.n_used)
        recent = list(state.nis_history)[-self.window:]
        state.q_scale = float(np.clip(np.mean(recent), self.lo, self.hi))


def default_rules(cfg: AdaptationConfig) -> list[AdaptationRule]:
    """The rules switched on in the config, in the order they should run.

    Order matters: noise learning first (sets this frame's R from history),
    then the gate (judges this frame's readings against that R), then motion
    adaptation (looks at the finished update).

    Returns NEW rule objects every call. If every rule is switched off it
    returns [NoAdaptation()], i.e. a plain EKF.
    """
    rules: list[AdaptationRule] = []
    if cfg.enable_noise_learning:
        rules.append(NoiseLearning(cfg))
    if cfg.enable_nlos_gate:
        rules.append(NlosGate(cfg))
    if cfg.enable_motion_adaptation:
        rules.append(MotionAdaptation(cfg))
    return rules or [NoAdaptation()]


def initial_state(anchor_ids, ekf_cfg: EKFConfig) -> AdaptiveState:
    """Fresh adaptive memory: every anchor starts at the configured range noise.

    Args:
        anchor_ids: Every anchor in the layout (not just those heard this frame).
        ekf_cfg: Supplies range_sigma_m (the starting sigma for every anchor).

    q_scale starts at 1.0 and warmup_frames_left at 0; the EKF sets the
    warm-up count itself when it (re)starts a track.
    """
    return AdaptiveState(r_var={a: ekf_cfg.range_sigma_m ** 2 for a in anchor_ids})
