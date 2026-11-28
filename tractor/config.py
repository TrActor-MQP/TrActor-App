# Author: Delia Jasper
# Updated: 2026-11-03

# IDK IF ANY OF THIS WILL BE USED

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
    height_offset_m: float = 0.0


@dataclass
class CalibrationConfig: # NEEDS TO BE TUNED WITH TESTING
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
class EKFConfig: # NEEDS TO BE TUNED WITH TESTING
    """Settings for the extended Kalman filter (tracking/ekf.py).
    """

    # Standard deviation of each range measurement, in meters.
    # Deliberately a bit pessimistic: the simulator uses 3 cm noise.
    # HARDWARE CHECK: once real boards range, measure the standard deviation
    # of ~200 ranges at a fixed distance with clear line of sight. Setting
    # this near that value (rounded up) helps a new track settle faster.
    range_sigma_m: float = 0.10

    # Random-acceleration strength of the constant-velocity motion model, in
    # m/s^2. Roughly "how hard can an actor speed up or turn". Walking actors
    # rarely exceed ~1-2 m/s^2.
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
    # start the position uncertainty is still large. During warm-up the
    # anchor dropped by the NLOS check stays out.
    start_warmup_frames: int = 10

    # Feed the IMU (accel x/y, gyro z) into the filter. Keep OFF until the IMU
    # biases (imu_bias_*) and noise (imu_*_sigma) below are measured on hardware: in
    # simulation, uncalibrated IMU data made tracking 3-8x worse than UWB-only
    # (UWB-only held ~3 cm). Turn on with `use_imu = true` in config.toml.
    use_imu: bool = False

    # --- Filter noise / bias (moved here from ekf.py placeholders) ----------
    # Process noise Q diagonal, one variance per state
    # [x, y, theta, vx, vy, ax, ay, w], per ONE superframe_period_s.
    # ekf.predict() scales it by dt / superframe_period_s, so dropped
    # superframes add the right amount. PLACEHOLDER: tune with hardware logs.
    q_diag: list[float] = field(
        default_factory=lambda: [1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-2, 1e-2, 1e-3]
    )

    # IMU measurement noise (standard deviations) -> R_imu diagonal.
    # HARDWARE CHECK: measure with `scripts/hw_test.py imu-still`.
    imu_accel_sigma_mps2: float = 0.05
    imu_gyro_sigma_rps: float = 0.005

    # Constant IMU biases, added to the predicted IMU reading (h_imu).
    # HARDWARE CHECK: mean of `hw_test.py imu-still` with the wearable flat.
    imu_bias_ax_mps2: float = 0.0
    imu_bias_ay_mps2: float = 0.0
    imu_bias_w_rps: float = 0.0

    # A range further than this (m) from what the filter expects is treated
    # as blocked (NLOS) and skipped for that frame.
    nlos_threshold_m: float = 0.9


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


def _fill(section: Any, values: dict[str, Any], where: str) -> None:
    """Copy TOML values onto a config dataclass, rejecting unknown keys.

    Rejecting typos ("range_sigma" instead of "range_sigma_m") matters: a
    silently ignored setting is very hard to notice on a rehearsal day.

    Args:
        section: The config dataclass to modify in place (e.g. config.ekf).
        values: The table read from TOML for that section, {key: value}.
        where: Dotted name of the section, only used in error messages.

    Raises:
        ValueError: If ``values`` contains a key the dataclass doesn't have,
            or a value of the wrong type (checked against the default's type).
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
            # A plain value (number, string, bool, list, or a dict like
            # antenna_delay_m): replace the default wholesale.
            setattr(section, key, _check_type(current, value, f"{where}.{key}"))


def _check_type(default: Any, value: Any, where: str) -> Any:
    """Return ``value`` if it has the same type as ``default``, else raise.

    ``1`` is accepted (and converted) where a float is expected, because
    TOML writes ``range_sigma_m = 1`` as an int. bool is NOT accepted as a
    number even though Python treats it as one.
    """
    expected = type(default)
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, bool) != (expected is bool) or not isinstance(value, expected):
        raise ValueError(
            f"Config '{where}': expected {expected.__name__}, got "
            f"{type(value).__name__} ({value!r})"
        )
    return value


def validate_config(config: TractorConfig) -> None:
    """Check values that are the right type but make no sense.

    Raises:
        ValueError: listing EVERY problem found, so one run shows them all.
    """
    problems: list[str] = []

    def need(ok: bool, msg: str) -> None:
        if not ok:
            problems.append(msg)

    r, c, e = config.ranging, config.calibration, config.ekf
    need(r.height_offset_m >= 0, "ranging.height_offset_m must be >= 0")
    need(all(isinstance(v, (int, float)) and not isinstance(v, bool)
             for v in r.antenna_delay_m.values()),
         "ranging.antenna_delay_m values must be numbers (meters)")

    need(c.winding in ("ccw", "cw"), f"calibration.winding must be 'ccw' or 'cw', got {c.winding!r}")
    need(c.min_samples_per_direction >= 1, "calibration.min_samples_per_direction must be >= 1")

    for name in ("range_sigma_m", "accel_sigma_mps2", "init_pos_sigma_m", "init_vel_sigma_mps",
                 "superframe_period_s", "max_gap_s", "imu_accel_sigma_mps2",
                 "imu_gyro_sigma_rps", "nlos_threshold_m"):
        need(getattr(e, name) > 0, f"ekf.{name} must be > 0")
    need(e.min_anchors_to_start >= 3, "ekf.min_anchors_to_start must be >= 3 (2D fix)")
    need(e.reset_after_bad_frames >= 1, "ekf.reset_after_bad_frames must be >= 1")
    need(len(e.q_diag) == 8 and all(isinstance(q, (int, float)) and q >= 0 for q in e.q_diag),
         "ekf.q_diag must be 8 non-negative numbers [x, y, theta, vx, vy, ax, ay, w]")

    if problems:
        raise ValueError("Invalid config:\n  " + "\n  ".join(problems))


def load_config(path: Optional[str | Path] = None) -> TractorConfig:
    """Load the app configuration.

    Args:
        path: TOML file to read. If None, every setting keeps its default.

    Returns:
        A TractorConfig with defaults overridden by the file's values.

    Raises:
        FileNotFoundError: ``path`` was given but doesn't exist (relative paths
            are relative to the current working directory, not to this file).
        ValueError: Unknown [section] or key, wrong type, or a value that
            fails ``validate_config``.
        tomllib.TOMLDecodeError: The file is not valid TOML.
    """
    config = TractorConfig()
    if path is None:
        return config
    if not Path(path).exists():
        raise FileNotFoundError(f"Config file not found: {Path(path).resolve()}")
    # tomllib needs the file opened in binary mode ("rb").
    with open(path, "rb") as f:
        data = tomllib.load(f)
    # data looks like {"ekf": {"range_sigma_m": 0.1, ...}, "ranging": {...}}.
    for section_name, values in data.items():
        if not hasattr(config, section_name):
            raise ValueError(f"Unknown config section '[{section_name}]'")
        _fill(getattr(config, section_name), values, section_name)
    validate_config(config)
    return config
