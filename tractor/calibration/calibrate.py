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

What the result means physically: the solved layout is in a frame where MA
is (0, 0) and A1 is on the +x axis, in meters. It is only as good as the
survey: if an anchor is moved (or knocked) after calibration, every tracked
position near it will be off until calibration is re-run.

HARDWARE CHECK: after the first real calibration, tape-measure at least one
or two anchor-to-anchor distances (e.g. MA-A1 and the diagonal MA-A2) and
compare with ``result.pairs``. They should agree within a few cm. A constant
offset on every pair points to antenna delay; a percentage error points to
the tick unit or the clock correction (see twr.py).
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
from tractor.types import AnchorLayout, CalibrationResult, CalSample

# TODO: Fix after knowing true packet contents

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

    Two checks:
        * RMS over all six residuals <= cfg.max_rms_residual_m (overall fit),
        * every single residual <= cfg.max_pair_residual_m (no one bad pair).
    A single blocked pair can hide in the RMS, which is why both exist.

    Note: with only 1 spare measurement (6 distances, 5 unknowns), an error
    on one pair is spread across ALL residuals by the solver, so the pair with
    the biggest residual is a strong hint but not proof of which pair is bad.
    """
    values = list(residuals.values())
    # Root-mean-square: sqrt(mean(r^2)). NaN if there were no residuals at all.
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
    samples: list[CalSample] | tuple[CalSample, ...],
    config: TractorConfig | None = None,
    anchor_ids: tuple[str, ...] = ANCHOR_IDS,
) -> CalibrationResult:
    """Run the full anchor calibration on one survey's raw samples.

    Args:
        samples: Raw CalSamples (from any DataSource).
        config: App configuration; defaults are used if None.
        anchor_ids: Anchors in the survey; the first is the origin.

    Returns:
        A CalibrationResult. Check ``ok`` before using ``layout`` for tracking.

    Problems with the survey DATA don't raise exceptions: they end up in
    ``result.reasons`` (failures) or ``result.warnings`` (worth a look) as
    plain-English sentences meant to be shown to the operator. A bad CONFIG
    value (e.g. winding = "left") does raise ValueError.
    """
    config = config or TractorConfig()
    cfg = config.calibration

    # (1) clean: raw ticks -> meters, outliers removed, one distance per pair.
    #     Antenna delays from config.ranging are subtracted here.
    pairs, reasons, warnings = estimate_pairs(samples, anchor_ids, config.ranging, cfg)
    # (2) check: all six pairs present, positive, and triangles possible.
    reasons += check_pairs(pairs, anchor_ids, cfg)
    if reasons:
        # Stop before solving: the solver would produce garbage from bad input.
        return CalibrationResult(ok=False, layout=None, pairs=pairs, reasons=reasons, warnings=warnings)

    # (3) + (4) solve and align: positions with MA at (0,0), A1 on +x, mirror fixed.
    layout, residuals, solve_reasons = solve_layout(pairs, anchor_ids, cfg)
    if layout is None:
        # Only happens when the anchors are (nearly) in a straight line.
        return CalibrationResult(ok=False, layout=None, pairs=pairs, reasons=solve_reasons, warnings=warnings)

    # (5) validate: does the solved layout reproduce the measured distances?
    #     The layout is returned either way so the GUI can show it.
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
    """Collect one survey from a DataSource (USB, simulator, replay) and calibrate.

    Blocks until the source's cal_samples() iterator ends, so for a live
    USB source the survey must have a clear end (e.g. the master anchor
    signals "survey done").

    HARDWARE CHECK: when UsbSource is written, make sure cal_samples()
    really does stop at the end of the survey; otherwise this call waits
    forever.
    """
    return calibrate(list(source.cal_samples()), config)


def save_layout(layout: AnchorLayout, path: str | Path) -> None:
    """Write anchor positions to a TOML file, e.g.

        [anchors]
        MA = [0.0, 0.0]
        A1 = [15.002, 0.0]

    Args:
        layout: Anchor positions to save (normally ``result.layout`` from
            a calibration with ``result.ok`` True; this function doesn't check).
        path: File to write; an existing file is overwritten.

    Positions are rounded to 0.1 mm (4 decimals), far below the ranging noise.
    The file is plain text, so it can also be written by hand for a stage
    where the anchor positions were tape-measured.
    """
    lines = ["# Anchor positions in meters, written by tractor anchor calibration", "[anchors]"]
    for anchor_id, (x, y) in layout.positions.items():
        lines.append(f"{anchor_id} = [{x:.4f}, {y:.4f}]")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_layout(path: str | Path) -> AnchorLayout:
    """Read anchor positions written by ``save_layout``.

    Args:
        path: The anchors TOML file.

    Returns:
        An AnchorLayout with the anchors in the order they appear in the file.

    Raises:
        FileNotFoundError: No such file.
        KeyError: The file has no [anchors] table.

    Note: unlike load_config, the anchor names are NOT checked against
    ANCHOR_IDS; a typo like "A4" just becomes an extra anchor the tracker
    will never hear from.
    """
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return AnchorLayout({k: (float(v[0]), float(v[1])) for k, v in data["anchors"].items()})
