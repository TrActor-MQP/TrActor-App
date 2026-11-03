# Author: Delia Jasper
# Updated: 2026-11-03

"""Anchor self-calibration: the whole pipeline in one call.

    raw survey samples
        -> clean.estimate_pairs   (1) meters, outliers removed, six averages
        -> clean.check_pairs      (2) every pair present, triangles possible
        -> solve.solve_layout     (3) MDS guess + robust least squares
                                  (4) MA at origin, A1 on +x, mirror fixed
        -> validate (below)       (5) solved layout reproduces the measurements?
    -> CalibrationResult (ok + layout, or the reasons it failed)

On failure the app should show ``reasons`` to the user and offer to re-run
the survey (Code Planning: "trigger user to re-run if needed").

The anchor layout is saved to and loaded from a small TOML file so tracking
can start from the last good calibration.
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

from tractor.calibration.clean import check_pairs, estimate_pairs
from tractor.calibration.solve import solve_layout
from tractor.config import CalibrationConfig, TractorConfig
from tractor.constants import ANCHOR_IDS
from tractor.sources import DataSource
from tractor.types import AnchorLayout, CalibrationResult, SurveySample


def validate(residuals: dict[tuple[str, str], float], cfg: CalibrationConfig) -> tuple[float, list[str]]:
    """Step 5: does the solved layout agree with what was measured?

    With 4 anchors there are 6 distances but only 5 unknowns, so a perfect
    layout still leaves small residuals from noise. A large residual means at
    least one distance is inconsistent with the others (blocked path, a moved
    anchor, a reflection).

    Args:
        residuals: Solved minus measured distance per pair (m).
        cfg: Thresholds.

    Returns:
        (rms_m, reasons). reasons is empty when the layout passes.
    """
    values = list(residuals.values())
    rms = math.sqrt(sum(r * r for r in values) / len(values)) if values else float("nan")
    reasons = []
    if rms > cfg.max_rms_residual_m:
        reasons.append(
            f"layout fits the measurements with {rms * 100:.1f} cm RMS error "
            f"(limit {cfg.max_rms_residual_m * 100:.1f} cm)"
        )
    for (a, b), r in residuals.items():
        if abs(r) > cfg.max_pair_residual_m:
            reasons.append(
                f"{a}<->{b} disagrees with the solved layout by {r * 100:+.1f} cm "
                f"(limit {cfg.max_pair_residual_m * 100:.1f} cm)"
            )
    return rms, reasons


def calibrate(
    samples: list[SurveySample] | tuple[SurveySample, ...],
    config: TractorConfig | None = None,
    anchor_ids: tuple[str, ...] = ANCHOR_IDS,
) -> CalibrationResult:
    """Run the full anchor calibration on one survey's raw samples.

    Args:
        samples: Raw SurveySamples (from any DataSource).
        config: App configuration; defaults are used if None.
        anchor_ids: Anchors in the survey; the first is the origin.

    Returns:
        A CalibrationResult. Check ``ok`` before using ``layout`` for tracking.
    """
    config = config or TractorConfig()
    cfg = config.calibration

    # (1) clean
    pairs, reasons, warnings = estimate_pairs(samples, anchor_ids, config.ranging, cfg)
    # (2) check
    reasons += check_pairs(pairs, anchor_ids, cfg)
    if reasons:
        return CalibrationResult(ok=False, layout=None, pairs=pairs, reasons=reasons, warnings=warnings)

    # (3) + (4) solve and align
    layout, residuals, solve_reasons = solve_layout(pairs, anchor_ids, cfg)
    if layout is None:
        return CalibrationResult(ok=False, layout=None, pairs=pairs, reasons=solve_reasons, warnings=warnings)

    # (5) validate
    rms, fit_reasons = validate(residuals, cfg)
    return CalibrationResult(
        ok=not fit_reasons,
        layout=layout,
        pairs=pairs,
        residuals_m=residuals,
        rms_residual_m=rms,
        reasons=fit_reasons,
        warnings=warnings,
    )


def calibrate_from_source(source: DataSource, config: TractorConfig | None = None) -> CalibrationResult:
    """Collect one survey from a DataSource (USB, simulator, replay) and calibrate."""
    return calibrate(list(source.survey_samples()), config)


def save_layout(layout: AnchorLayout, path: str | Path) -> None:
    """Write anchor positions to a TOML file, e.g.

        [anchors]
        MA = [0.0, 0.0]
        A1 = [15.002, 0.0]
    """
    lines = ["# Anchor positions in meters, written by tractor anchor calibration", "[anchors]"]
    for anchor_id, (x, y) in layout.positions.items():
        lines.append(f"{anchor_id} = [{x:.4f}, {y:.4f}]")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_layout(path: str | Path) -> AnchorLayout:
    """Read anchor positions written by ``save_layout``."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return AnchorLayout({k: (float(v[0]), float(v[1])) for k, v in data["anchors"].items()})
