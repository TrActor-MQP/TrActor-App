# Author: Delia Jasper
# Updated: 2026-12-20

"""All tunable numbers for the TrActor desktop app, in one place.

Each section is a dataclass with documented defaults, so the app works with no
config file at all. To override values, put them in a TOML file with the same
section and field names (see ``config.toml`` in the repo root) and load it with
``load_config(path)``. Unknown sections or keys and wrong types are rejected
(a typo'd setting would otherwise be silently ignored), and
``validate_config`` rejects values that make no sense (e.g. a negative noise).

Anchor *positions* are not here: they are measured at every startup by the
anchor calibration and saved separately (``anchors.toml`` via ``save_layout``,
or tape-measured by hand like ``anchors_measured.toml``; see
``calibration/calibrate.py``).

Sections and which code reads them:
    [ranging]      RangingConfig      -> twr.py via calibration/calibrate.py and tracking/tracker.py
    [calibration]  CalibrationConfig  -> calibration/calibrate.py
    [ekf]          EKFConfig          -> tracking/ekf.py, tracking/tracker.py

No value here has been tuned on real hardware yet. The ones most likely to
need changing for the REAL setup are marked ``HARDWARE CHECK`` below:
``antenna_delay_m``, ``height_offset_m``, ``winding``, ``range_sigma_m``,
``superframe_period_s``, and the EKF noise / bias placeholders (``q_diag``,
``imu_*``). The rest are reasonable starting points checked only against the
recorded USB fixture and the simulated tests.

Example usage::

    config = load_config("config.toml")
    result = calibrate(survey, config)
    tracker = Tracker(result.coords, config)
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
    # constants.wearable_name for why "W1" means join order, not a specific board.
    # HARDWARE CHECK: measure each board on the bench (hw_test.py static prints
    # the per-anchor bias).
    antenna_delay_m: dict[str, float] = field(default_factory=dict)

    # Height difference between the anchors' antennas and the wearable on the
    # actor's belt, in meters. UWB measures straight-line (3D) distance; if the
    # anchors sit higher than the belt, every range reads longer than the
    # floor distance. 0.0 = same height (current plan). Example: 1.0 m of
    # height difference at 3 m range adds ~16 cm, so set this if stands are tall.
    #
    # Only used in TRACKING (wearable <-> anchor, twr.to_floor_distance). The
    # calibration survey is anchor <-> anchor and assumes all anchor antennas
    # are at the SAME height as each other, so one number covers every anchor.
    # HARDWARE CHECK: measure on the real stands and belt.
    height_offset_m: float = 0.0


@dataclass
class CalibrationConfig: # NEEDS TO BE TUNED WITH TESTING
    """Settings for the anchor self-calibration (calibration/)."""

    # Minimum samples that must survive outlier removal in EACH direction of a
    # pair. TRA-CB-05 plans N = 20 exchanges per initiator, i.e. 20 per
    # direction (the fixture and UsbSource.DEFAULT_SURVEY_N agree), so 10
    # allows half of them to be lost.
    # HARDWARE CHECK: if the firmware's survey uses a different N (SURVEY DONE
    # reports it, see SurveySummary.nPerInitiator), scale this.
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
    # Starting values; tune them on the first real surveys (compare
    # CalibrationResult.residuals with tape-measured anchor distances).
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
    #
    # TODO(frame): remove ``winding``. It only resolves the mirror when the
    # crew places the anchors in walk order with MA and A1 on adjacent
    # corners; for any other formation calibration's mirror is random (see
    # FRAME PLAN in calibration/calibrate.py). Replace it with show-frame
    # settings, per SHOW rather than in the app-wide config.toml (a new
    # ShowConfig, or a show file), e.g.:
    #     stage_width_m  (W, along +x, MA -> A1 edge)
    #     stage_depth_m  (D, along +y)
    #     frame_tolerance_m  (how far outside the rectangle an anchor may
    #                         solve before calibration fails; a few cm)
    # Also drop the winding line from validate_config and tests/test_config.py.
    winding: str = "ccw"


@dataclass
class EKFConfig: # NEEDS TO BE TUNED WITH TESTING
    """Settings for the extended Kalman filter (tracking/ekf.py, tracking/tracker.py).

    The noise values (range_sigma_m, q_diag, imu_*) are the filter's sensor
    noise R and process noise Q. tests/test_ekf_math.py checks the filter is
    statistically consistent when they match the real noise, so measuring them
    on hardware matters more than guessing them well.
    """

    # Standard deviation of each range measurement, in meters.
    # Range part of the sensor noise R (variance range_sigma_m^2 per anchor).
    # Deliberately a bit pessimistic: the recorded USB fixture and the
    # simulated tests use 3 cm noise.
    # HARDWARE CHECK: once real boards range, measure the standard deviation
    # of ~200 ranges at a fixed distance with clear line of sight. Setting
    # this near that value (rounded up) helps a new track settle faster.
    range_sigma_m: float = 0.10

    # Uncertainty given to a brand-new track's position and velocity (the
    # starting covariance, built in Tracker._new_filter).
    # A new track starts at a direct position fix with zero velocity; these
    # say "the fix could be ~0.5 m off and the actor could be moving at
    # ~1 m/s", so the first few updates are allowed to move it a lot.
    # (Heading starts at 0 with a pi^2 variance; accel and yaw rate at 0 with
    # variance 1.0. Those aren't configurable.)
    init_pos_sigma_m: float = 0.5
    init_vel_sigma_mps: float = 1.0

    # TDMA superframe length in seconds (100 ms -> 10 Hz, TRA-CB-05).
    # The tracker turns superframe-number differences into seconds with this,
    # so it has to match the firmware's real period.
    # HARDWARE CHECK: confirm the master anchor's beacon period. If it is
    # really e.g. 105 ms, every velocity estimate is 5 % off and the motion
    # model fights the measurements.
    superframe_period_s: float = 0.1

    # A new track (or a restart) needs at least this many anchors in one frame
    # to get a position fix by trilateration (3 is the minimum for a unique 2D
    # fix; lower values are treated as 3).
    min_anchors_to_start: int = 3

    # If a wearable's reports are further apart than this (measured in
    # superframes, not PC time), the old state is stale: restart the
    # track from a fresh fix instead of predicting across the gap.
    # (Example: a wearable's battery connector blips and it misses 15
    # superframes; predicting 1.5 s ahead at the old velocity would put the
    # actor somewhere silly, so it restarts instead.)
    max_gap_s: float = 1.0

    # Lost-track recovery: if fewer than 2 of a frame's ranges pass the NLOS
    # check (nlos_threshold_m) for this many frames in a row (10 = 1 s at
    # 10 Hz), the filter is stuck on a wrong position; restart the track from
    # a fresh fix, keeping the heading. A last resort, not normal tracking.
    reset_after_bad_frames: int = 10

    # Feed the IMU (TrackerReport.imu: accel x/y, gyro z) into the filter.
    # Turn on with `use_imu = true` in config.toml. Keep OFF until, on hardware:
    #   1. the board axes are mapped (tracker.imu_from_report): forward, left, and
    #      the gyro sign. A rotated frame is absorbed into the heading, but a
    #      mirrored one (e.g. flipped gyro sign) breaks tracking by metres;
    #   2. imu_bias_* and imu_*_sigma below are measured (hw_test.py imu-still);
    #   3. tracks start with a real heading. They currently start at theta = 0,
    #      and with a wrong starting heading the IMU makes tracking worse than
    #      UWB-only (tests/test_tracking_realtime.py, the xfail test).
    # With all three right, tests show the IMU halving the error (~3.5 -> ~1.8 cm)
    # and holding the track when only one anchor is heard.
    use_imu: bool = False

    # --- Filter noise / bias: PLACEHOLDERS until measured on hardware ------
    # Process noise Q diagonal, one variance per state
    # [x, y, theta, vx, vy, ax, ay, w], per ONE superframe_period_s: how much
    # each state can change unpredictably per superframe. The big ax / ay / w
    # entries let the actor speed up and turn; tiny x / y / theta entries say
    # position and heading only change through velocity and yaw rate.
    # ekf.predict() scales it by dt / superframe_period_s, so dropped
    # superframes add the right amount. Tune with hardware logs.
    q_diag: list[float] = field(
        default_factory=lambda: [1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-2, 1e-2, 1e-3]
    )

    # IMU measurement noise (standard deviations) -> R_imu diagonal, the IMU
    # part of the sensor noise R. Only used when use_imu is on.
    # HARDWARE CHECK: measure with `scripts/hw_test.py imu-still`.
    imu_accel_sigma_mps2: float = 0.05
    imu_gyro_sigma_rps: float = 0.005

    # Constant IMU biases, added to the predicted IMU reading (h_imu), so a
    # reading of (true value + bias) is treated as the true value.
    # HARDWARE CHECK: mean of `hw_test.py imu-still` with the wearable flat.
    imu_bias_ax_mps2: float = 0.0
    imu_bias_ay_mps2: float = 0.0
    imu_bias_w_rps: float = 0.0

    # A range further than this (m) from what the filter expects is treated
    # as blocked (NLOS: the signal took a longer, reflected path) and skipped
    # for that frame. Smaller biases get through and pull the position a
    # little (in the simulated tests, a 0.4 m bias on one anchor gives ~20 cm
    # RMS position error while it lasts).
    # Frames where fewer than 2 ranges pass count toward reset_after_bad_frames.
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

    # TODO(frame): goes away with ``winding``; validate the show-frame
    # settings instead (stage_width_m, stage_depth_m > 0, tolerance >= 0).
    need(c.winding in ("ccw", "cw"), f"calibration.winding must be 'ccw' or 'cw', got {c.winding!r}")
    need(c.min_samples_per_direction >= 1, "calibration.min_samples_per_direction must be >= 1")

    for name in ("range_sigma_m", "init_pos_sigma_m", "init_vel_sigma_mps",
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
