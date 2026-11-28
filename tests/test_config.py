"""Config loading / validation, anchor-file round trip, and config reaching the EKF."""

from pathlib import Path

import numpy as np
import pytest

from tractor.calibration import load_layout, save_layout
from tractor.config import TractorConfig, load_config, validate_config
from tractor.startup import load_tracker
from tractor.tracking.ekf import EKF
from tractor.types import AnchorCoordinates

REPO = Path(__file__).resolve().parents[1]
ANCHORS = AnchorCoordinates({"MA": (0.0, 0.0), "A1": (10.0, 0.0), "A2": (10.0, 8.0), "A3": (0.0, 8.0)})


def write(tmp_path, text, name="c.toml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# ---------------------------------------------------------------- config

def test_repo_config_loads_and_defaults_are_valid():
    load_config(REPO / "config.toml")
    validate_config(TractorConfig())


def test_none_gives_defaults_but_missing_file_raises(tmp_path):
    assert load_config(None) == TractorConfig()
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.toml")


def test_overrides_and_int_to_float(tmp_path):
    cfg = load_config(write(tmp_path, "[ekf]\nrange_sigma_m = 1\nnlos_threshold_m = 0.5\n"))
    assert cfg.ekf.range_sigma_m == 1.0 and isinstance(cfg.ekf.range_sigma_m, float)
    assert cfg.ekf.nlos_threshold_m == 0.5


@pytest.mark.parametrize("text, match", [
    ("[ekf]\nrange_sigma = 0.1\n", "Unknown config key"),
    ("[ekff]\n", "Unknown config section"),
    ('[ekf]\nrange_sigma_m = "0.1"\n', "expected float, got str"),
    ("[ekf]\nuse_imu = 1\n", "expected bool"),
    ("[ekf]\nrange_sigma_m = true\n", "expected float, got bool"),
    ('[calibration]\nwinding = "left"\n', "winding"),
    ("[ekf]\nq_diag = [1e-6, 1e-6]\n", "q_diag"),
    ("[ekf]\nrange_sigma_m = -0.1\n", "range_sigma_m must be > 0"),
])
def test_bad_values_rejected(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, text))


# ---------------------------------------------------------------- anchors

def test_layout_round_trip_keeps_canonical_order(tmp_path):
    shuffled = AnchorCoordinates({k: ANCHORS.relativePositions[k] for k in ("A3", "MA", "A2", "A1")})
    path = tmp_path / "anchors.toml"
    save_layout(shuffled, path)
    loaded = load_layout(path)
    assert loaded.ids == ("MA", "A1", "A2", "A3")
    assert loaded.relativePositions == ANCHORS.relativePositions


def test_repo_measured_anchors_load():
    assert load_layout(REPO / "anchors_measured.toml").ids == ("MA", "A1", "A2", "A3")


@pytest.mark.parametrize("body, match", [
    ("MA = [0, 0]\nA1 = [10, 0]\nA2 = [10, 8]\n", "missing anchors"),
    ("MA = [0, 0]\nA1 = [10, 0]\nA2 = [10, 8]\nA3 = [0, 8]\nA4 = [1, 1]\n", "unknown anchors"),
    ("MA = [1, 0]\nA1 = [10, 0]\nA2 = [10, 8]\nA3 = [0, 8]\n", "origin|MA must be"),
    ("MA = [0, 0]\nA1 = [10, 1]\nA2 = [10, 8]\nA3 = [0, 8]\n", "x axis"),
    ('MA = [0, 0]\nA1 = [10, 0]\nA2 = "10, 8"\nA3 = [0, 8]\n', r"\[x, y\]"),
])
def test_bad_layout_rejected(tmp_path, body, match):
    with pytest.raises(ValueError, match=match):
        load_layout(write(tmp_path, "[anchors]\n" + body))


# ---------------------------------------------------------------- wiring

def test_config_reaches_ekf(tmp_path):
    cfg = write(tmp_path, "[ekf]\nnlos_threshold_m = 0.25\nrange_sigma_m = 0.2\n"
                          "imu_bias_ax_mps2 = 0.3\nq_diag = [1, 2, 3, 4, 5, 6, 7, 8]\n")
    anchors = tmp_path / "anchors.toml"
    save_layout(ANCHORS, anchors)
    tracker = load_tracker(cfg, anchors)
    filt = tracker._new_filter()
    assert filt.cfg.nlos_threshold_m == 0.25
    assert filt.r_uwb == 0.2
    assert np.allclose(np.diag(filt.Q), [1, 2, 3, 4, 5, 6, 7, 8])
    assert filt.imu_bias[0] == 0.3


def test_nlos_threshold_controls_rejection():
    ranges = {"MA": 5.0, "A1": np.hypot(6, 3), "A2": np.hypot(6, 5), "A3": np.hypot(4, 5)}
    for threshold, rejected in ((0.9, []), (0.2, ["MA"])):
        cfg = TractorConfig().ekf
        cfg.nlos_threshold_m = threshold
        f = EKF(np.zeros(8), np.eye(8), ANCHORS, cfg)
        f.start(ranges)
        f.update({**ranges, "MA": 5.5})          # MA reads 0.5 m long
        assert f.rejected == rejected
