# Author: Delia Jasper
# Updated: 2026-11-03

"""All tunable numbers for the TrActor desktop app, in one place.

Each section is a dataclass with documented defaults, so the app works with no
config file at all. To override values, put them in a TOML file with the same
section and field names (see ``config.toml`` in the repo root) and load it with
``load_config(path)``.

Anchor *positions* are not here: they are measured at every startup by the
anchor calibration and saved separately (``anchors.toml``, see
``calibration/calibrate.py``).

Sections and which code reads them:
    [ranging]      RangingConfig      -> twr.py via calibration/clean.py and tracking/tracker.py
    [calibration]  CalibrationConfig  -> calibration/clean.py, solve.py, calibrate.py
    [ekf]          EKFConfig          -> tracking/ekf.py, tracking/tracker.py
    [adaptation]   AdaptationConfig   -> tracking/adaptation.py

The values most likely to need changing for the REAL setup (marked
``HARDWARE CHECK`` below): ``antenna_delay_m``, ``height_offset_m``,
``winding``, ``range_sigma_m`` and ``superframe_period_s``. The rest were
tuned on the simulator and are a reasonable starting point.

Example usage::

    config = load_config("config.toml")
    result = calibrate(samples, config)
    tracker = Tracker(result.layout, config)
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class RangingConfig:
    """Settings for turning raw DW3000 times into distances (twr.py)."""

    # Per-node fixed range bias in meters, keyed by node name ("MA", "A1",
    # "W1", ...). Every board's antenna and RF path add a small constant delay
    # that makes ranges read long. The pair bias for a range between nodes i
    # and j is antenna_delay_m[i] + antenna_delay_m[j], which is subtracted from
    # the measured distance. The survey cannot measure these (6 pair distances
    # can't pin down positions AND 4 delays), so each board is measured once on
    # the bench at a known distance. Missing nodes default to 0.0.
    #
    # Wearables are keyed "W<short address>" (e.g. "W1"); see
    # tracking/tracker.py::wearable_node_name for why that is temporary.
    #
    # HARDWARE CHECK (how to measure): put two boards a known distance apart
    # (e.g. 3.000 m, tape-measured antenna to antenna, clear line of sight),
    # collect a few hundred ranges, and take (mean measured - true). That is
    # the PAIR bias. With three boards measured pairwise (AB, AC, BC) you can
    # solve for each board's own value: d_A = (AB + AC - BC) / 2, etc.
    # HARDWARE CHECK (double correction): the DW3000 also has its own antenna
    # delay registers (dwt_settxantennadelay / dwt_setrxantennadelay). If the
    # firmware already sets those to calibrated values, the raw times are
    # already corrected and these numbers should only hold what is LEFT OVER.
    # Measure with the firmware you will actually run on show day.
    antenna_delay_m: dict[str, float] = field(default_factory=dict)

    # Height difference between the anchors' antennas and the wearable on the
    # actor's belt, in meters. UWB measures straight-line (3D) distance; if the
    # anchors sit higher than the belt, every range reads longer than the
    # floor distance. 0.0 = same height (current plan). Example: 1.0 m of
    # height difference at 3 m range adds ~16 cm, so set this if stands are tall.
    #
    # Only used in TRACKING (wearable <-> anchor). The calibration survey is
    # anchor <-> anchor and assumes all anchors are at the SAME height.
    # One number for all anchors: all anchor antennas are assumed to be at
    # the same height as each other.
    # HARDWARE CHECK: measure floor-to-antenna height on each anchor stand
    # and on a wearable worn on an actor's belt; set this to the difference.
    # If the anchors are at different heights from EACH OTHER, the survey
    # distances will be 3D too and the solved layout will be slightly too big.
    height_offset_m: float = 0.0


@dataclass
class CalibrationConfig:
    """Settings for the anchor self-calibration (calibration/)."""

    # Minimum samples that must survive outlier removal in EACH direction of a
    # pair. TRA-CB-05 plans N = 20 exchanges per initiator, i.e. 20 per
    # direction, so 10 allows half of them to be lost.
    # HARDWARE CHECK: if the firmware's survey uses a different N, scale this.
    min_samples_per_direction: int = 10

    # Outlier cut: drop samples more than this many robust standard deviations
    # (MAD x 1.4826) away from the median of their pair. Applied separately to
    # each direction (a->b and b->a). 3.0 keeps ~99.7 % of normal noise.
    outlier_k: float = 3.0

    # Floor on the robust standard deviation used for the outlier cut, in
    # meters. Stops a very tight cluster from rejecting perfectly good samples
    # that are only a few millimeters off.
    outlier_sigma_floor_m: float = 0.02

    # If the two directions of a pair (a->b vs b->a) disagree by more than this
    # many meters, warn that the pair probably had a blocked line of sight.
    direction_gap_warn_m: float = 0.15

    # Tolerance for the triangle check (d_ab <= d_ac + d_cb + tolerance), in
    # meters. Noise can break the inequality by a few cm on a flat triangle.
    triangle_tolerance_m: float = 0.05

    # "Not in a line" check: the second-largest over the largest spread of the
    # anchor cloud (classical-MDS eigenvalue ratio). A 15 x 12 m rectangle gives
    # ~0.64, four anchors in a line give ~0. Below this the layout is rejected.
    min_flatness_ratio: float = 0.05

    # Validation thresholds on how well the solved layout reproduces the six
    # measured distances. 5 cm RMS is half the 10 cm tracking target (SR 1.8.3).
    # Starting values; tune them with scripts/run_sim_calibration.py.
    max_rms_residual_m: float = 0.05
    max_pair_residual_m: float = 0.10

    # How the anchors are placed around the stage, used to resolve the mirror
    # ambiguity (distances alone can't tell a layout from its mirror image).
    # "ccw": walking MA -> A1 -> A2 -> A3 goes counter-clockwise seen from above.
    # "cw": clockwise.
    #
    # HARDWARE CHECK: this is a promise about how the crew PLACED the anchors.
    # Stand above the stage (or look at a floor plan) and walk MA -> A1 -> A2
    # -> A3: if that turns left (counter-clockwise), use "ccw". If it is set
    # wrong, calibration still passes, but the whole layout comes out
    # mirrored (stage left and stage right swapped) and nothing will warn you.
    # Check once with someone standing near a known anchor.
    winding: str = "ccw"


@dataclass
class EKFConfig:
    """Settings for the extended Kalman filter (tracking/ekf.py)."""

    # Starting standard deviation of each range measurement, in meters. The
    # adaptive noise learning moves each anchor's value from here.
    # Deliberately a bit pessimistic: the simulator uses 3 cm noise.
    # HARDWARE CHECK: once real boards range, measure the standard deviation
    # of ~200 ranges at a fixed distance with clear line of sight. Setting
    # this near that value (rounded up) helps a new track settle faster.
    range_sigma_m: float = 0.10

    # Random-acceleration strength of the constant-velocity motion model, in
    # m/s^2. Roughly "how hard can an actor speed up or turn". Walking actors
    # rarely exceed ~1-2 m/s^2. The motion-adaptation rule scales this.
    accel_sigma_mps2: float = 1.5

    # Uncertainty given to a brand-new track's position and velocity.
    # A new track starts at a direct position fix with zero velocity; these
    # say "the fix could be ~0.5 m off and the actor could be moving at
    # ~1 m/s", so the first few updates are allowed to move it a lot.
    init_pos_sigma_m: float = 0.5
    init_vel_sigma_mps: float = 1.0

    # TDMA superframe length in seconds (100 ms -> 10 Hz, TRA-CB-05).
    # The tracker turns superframe-number differences into seconds with this,
    # so it has to match the firmware's real period.
    # HARDWARE CHECK: confirm the master anchor's beacon period. If it is
    # really e.g. 105 ms, every velocity estimate is 5 % off and the motion
    # model fights the measurements.
    superframe_period_s: float = 0.1

    # A new track needs at least this many anchors in one frame to get a
    # position fix (3 is the minimum for a unique 2D fix).
    min_anchors_to_start: int = 3

    # If no update arrives for this long, the old state is stale: restart the
    # track from a fresh fix instead of predicting across the gap.
    # (Example: a wearable's battery connector blips and it misses 15
    # superframes; predicting 1.5 s ahead at the old velocity would put the
    # actor somewhere silly, so it restarts instead.)
    max_gap_s: float = 1.0

    # Restart the track if the NIS (surprise score) stays above
    # reset_nis_ratio x (number of anchors) for this many frames in a row.
    # Healthy NIS is about 1 per anchor, so 25x is "every reading is ~5 sigma
    # off", for a full second (10 frames). It's a last-resort recovery for a
    # filter that got stuck on a wrong position, not part of normal tracking.
    reset_after_bad_frames: int = 10
    reset_nis_ratio: float = 25.0

    # NLOS check when a track starts (or restarts) with 4+ anchors heard.
    # Each anchor is left out in turn and a position is solved from the rest.
    # If the left-out anchor reads longer than that position predicts by more
    # than this (m), it's treated as blocked: the track starts from the fix
    # without it and that anchor starts out distrusted. Measured over 3000
    # random positions with 3 cm noise: at 0.12 m a clean anchor is wrongly
    # dropped on 0.6 % of starts (harmless: it rejoins after the warm-up), and
    # a 0.2 m blockage is caught 80 % of the time (0.15 m: 0 % and 73 %).
    # Blockages under ~0.1 m mostly go unnoticed. Without this check, a track
    # that started while A2 was blocked locked onto a position ~0.3-1 m wrong
    # (tests/test_tracking_nlos.py).
    start_nlos_threshold_m: float = 0.12

    # The NLOS check only drops an anchor when it's a clear winner: the
    # runner-up left-out subset must disagree this many times more (+1 cm)
    # than the best. Near the middle of a 4-corner layout two answers can
    # fit almost equally well, and guessing there was wrong too often.
    # Measured over 2000 random positions (3 cm noise), with ratio 2.0:
    #   blockage   right anchor dropped   wrong anchor dropped   nothing dropped
    #   0.2 m      49 %                   2.5 %                  49 %
    #   0.3 m      67 %                   2.0 %                  31 %
    #   0.6 m      87 %                   0.9 %                  12 %
    #   none       -                      0.2 %                  99.8 %
    start_nlos_ambiguity_ratio: float = 2.0

    # Warm-up after a (re)start, in frames (10 = 1 s at 10 Hz). Right after a
    # start the position uncertainty is still large, which makes the noise
    # learning think every anchor is quieter than it is, so it un-learns the
    # blocked anchor within ~0.5 s and the wrong-position lock-in comes back.
    # During warm-up: the anchor dropped by the NLOS check stays out, and the
    # noise learning and motion adaptation pause.
    start_warmup_frames: int = 10


@dataclass
class AdaptationConfig:
    """Settings for the adaptive rules (tracking/adaptation.py).

    The three rules can each be switched off with their enable_* flag, e.g. to
    compare against a plain EKF on a recorded rehearsal. With all three off
    the filter is a plain EKF with fixed R and Q.
    """

    # --- Per-anchor noise learning ---------------------------------------
    # Learns how noisy each anchor's ranges currently are (R per anchor).
    enable_noise_learning: bool = True
    # Forgetting factors: how much of the old noise estimate to keep each frame.
    # A factor b "remembers" roughly the last 1/(1-b) frames. Two factors are
    # used because distrusting and re-trusting should not be equally slow:
    #   up   (noise rising):  0.95 -> ~20 frames (~2 s) to learn an anchor
    #                         became unreliable, so one spike can't do it.
    #   down (noise falling): 0.80 -> ~5 frames (~0.5 s) to trust it again once
    #                         the path clears. With one shared 0.97, a cleared
    #                         anchor stayed distrusted for ~15 s, and a blockage
    #                         moving between anchors gave 45 cm errors in
    #                         simulation (scripts/run_sim_tracking.py,
    #                         "rotating blockage"); with 0.95 / 0.80 it's ~7 cm.
    noise_forgetting_up: float = 0.95
    noise_forgetting_down: float = 0.80
    # Bounds on each anchor's learned range standard deviation, in meters.
    # The floor stops the filter becoming overconfident; the ceiling stops one
    # anchor being ignored forever.
    # HARDWARE CHECK: the floor should be about the real line-of-sight noise
    # of the boards (3 cm matches the simulator). If real boards are noisier,
    # raise it; if it's far below the real noise, the filter gets jumpy.
    noise_sigma_min_m: float = 0.03
    noise_sigma_max_m: float = 1.0

    # --- Blocked-signal (NLOS) gate ---------------------------------------
    # Catches single readings in one frame that are much further off than
    # expected (e.g. an actor suddenly steps in front of an anchor).
    enable_nlos_gate: bool = True
    # Chi-square threshold for one range (1 degree of freedom). 6.63 is the
    # 99 % point: a healthy reading exceeds it only 1 time in 100.
    gate_chi2: float = 6.63
    # "inflate": keep the reading but trust it less (safe default).
    # "drop": skip it this frame.
    gate_mode: str = "inflate"

    # --- Motion adaptation -------------------------------------------------
    # Raises the process noise Q when the actor's motion stops matching the
    # constant-velocity model (starting, stopping, turning).
    enable_motion_adaptation: bool = True
    # Number of recent frames averaged to decide whether the motion model fits.
    # Short (0.5 s), so the filter loosens up quickly when an actor sets off.
    motion_window: int = 5
    # Limits on how far the process noise may be scaled down / up. The floor
    # is 1.0 (only ever RAISE Q): letting Q shrink while an actor stood still
    # made the filter slow to follow them when they started walking again
    # (stop-and-go 95th percentile went from 9 cm to 15 cm in simulation).
    motion_scale_min: float = 1.0
    motion_scale_max: float = 10.0


@dataclass
class TractorConfig:
    """The whole app configuration: one section per subsystem.

    ``TractorConfig()`` with no arguments gives every default. Most functions
    in the app accept ``config=None`` and build this themselves.
    Each field matches a [section] in config.toml.
    """

    ranging: RangingConfig = field(default_factory=RangingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    ekf: EKFConfig = field(default_factory=EKFConfig)
    adaptation: AdaptationConfig = field(default_factory=AdaptationConfig)


def _fill(section: Any, values: dict[str, Any], where: str) -> None:
    """Copy TOML values onto a config dataclass, rejecting unknown keys.

    Rejecting typos ("range_sigma" instead of "range_sigma_m") matters: a
    silently ignored setting is very hard to notice on a rehearsal day.

    Args:
        section: The config dataclass to modify in place (e.g. config.ekf).
        values: The table read from TOML for that section, {key: value}.
        where: Dotted name of the section, only used in error messages.

    Raises:
        ValueError: If ``values`` contains a key the dataclass doesn't have.

    Note: values are NOT type-checked. ``range_sigma_m = "0.1"`` (a string)
    in the TOML would be accepted here and fail later inside the math.
    """
    # Every field name the dataclass defines, e.g. {"range_sigma_m": Field(...), ...}.
    known = {f.name: f for f in fields(section)}
    for key, value in values.items():
        if key not in known:
            raise ValueError(f"Unknown config key '{where}.{key}'")
        current = getattr(section, key)
        if is_dataclass(current):
            # A nested section: recurse into it instead of replacing it.
            _fill(current, value, f"{where}.{key}")
        else:
            # A plain value (number, string, bool, or a dict like
            # antenna_delay_m): replace the default wholesale.
            setattr(section, key, value)


def load_config(path: Optional[str | Path] = None) -> TractorConfig:
    """Load the app configuration.

    Args:
        path: TOML file to read. If None or the file doesn't exist, every
            setting keeps its default.

    Returns:
        A TractorConfig with defaults overridden by the file's values.

    Raises:
        ValueError: Unknown [section] or key in the file.
        tomllib.TOMLDecodeError: The file is not valid TOML.

    Careful: a MISSING file is not an error, it silently gives all
    defaults. If you edit config.toml and nothing changes, check the path
    you passed (relative paths are relative to the current working directory,
    not to this file).
    """
    config = TractorConfig()
    if path is None or not Path(path).exists():
        return config
    # tomllib needs the file opened in binary mode ("rb").
    with open(path, "rb") as f:
        data = tomllib.load(f)
    # data looks like {"ekf": {"range_sigma_m": 0.1, ...}, "ranging": {...}}.
    for section_name, values in data.items():
        if not hasattr(config, section_name):
            raise ValueError(f"Unknown config section '[{section_name}]'")
        _fill(getattr(config, section_name), values, section_name)
    return config
