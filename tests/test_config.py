# Author: Delia Jasper
# Updated: 2026-11-03

"""Tests for tractor/config.py."""

import pytest

from tractor.config import TractorConfig, load_config


def test_defaults_without_file(tmp_path):
    assert load_config(None) == TractorConfig()
    assert load_config(tmp_path / "missing.toml") == TractorConfig()


def test_values_override_defaults(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[ekf]\nrange_sigma_m = 0.2\n[ranging]\nantenna_delay_m = { A1 = 0.05 }\n')
    cfg = load_config(path)
    assert cfg.ekf.range_sigma_m == 0.2
    assert cfg.ranging.antenna_delay_m == {"A1": 0.05}
    assert cfg.ekf.accel_sigma_mps2 == TractorConfig().ekf.accel_sigma_mps2  # untouched


def test_typo_is_rejected(tmp_path):
    # A misspelled key must fail loudly instead of silently using the default.
    path = tmp_path / "c.toml"
    path.write_text("[ekf]\nrange_sigma = 0.2\n")
    with pytest.raises(ValueError, match="ekf.range_sigma"):
        load_config(path)


def test_repo_config_file_loads():
    # The example config.toml in the repo root must stay valid.
    load_config("config.toml")
