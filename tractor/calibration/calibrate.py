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
from tractor.types import AnchorCalRaw, CalibrationResult, AnchorCalCleaned, AnchorCoordinates

# TODO: Fix after knowing true packet contents

def validate(residuals: dict[tuple[str, str], float], cfg: CalibrationConfig) -> None:
    """Step 5: does the solved layout agree with what was measured?
    """
    pass


def calibrate(
    samples: list[AnchorCalRaw] | tuple[AnchorCalRaw, ...],
    config: TractorConfig | None = None,
    anchor_ids: tuple[str, ...] = ANCHOR_IDS,
) -> None:
    """Run the full anchor calibration on one survey's raw samples.
    """
    pass


def calibrate_from_source(source: DataSource, config: TractorConfig | None = None) -> None:
    """Collect one survey from a DataSource (USB, simulator, replay) and calibrate.
    """
    pass


# Anchor positions further than this (m) from the frame convention
# (MA at the origin, A1 on the +x axis) are rejected by load_layout.
_FRAME_TOL_M = 1e-6


def save_layout(layout: AnchorCoordinates, path: str | Path) -> None:
    """Write anchor positions to a TOML file, e.g.::

        [anchors]
        MA = [0.0, 0.0]
        A1 = [10.0, 0.0]
        ...

    Same format as the hand-written ``anchors_measured.toml``, so either
    can be fed to ``load_layout``. Overwrites ``path``.
    """
    lines = ["# Anchor positions in meters (MA at origin, A1 on +x).", "[anchors]"]
    for anchor_id, (x, y) in layout.relativePositions.items():
        lines.append(f"{anchor_id} = [{float(x)!r}, {float(y)!r}]")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_layout(path: str | Path, anchor_ids: tuple[str, ...] = ANCHOR_IDS) -> AnchorCoordinates:
    """Read anchor positions written by ``save_layout`` (or tape-measured by hand).

    The result is ordered like ``anchor_ids`` regardless of the order in the
    file, because ``AnchorCoordinates.ids`` follows insertion order.

    Raises:
        FileNotFoundError: ``path`` doesn't exist.
        ValueError: No [anchors] table, a missing / unknown anchor, a position
            that isn't two numbers, or the frame convention broken (MA must be
            at (0, 0) and A1 must have y = 0).
    """
    with open(path, "rb") as f:
        data = tomllib.load(f)
    table = data.get("anchors")
    if not isinstance(table, dict):
        raise ValueError(f"{path}: missing [anchors] table")

    missing = [a for a in anchor_ids if a not in table]
    unknown = [a for a in table if a not in anchor_ids]
    if missing or unknown:
        raise ValueError(f"{path}: missing anchors {missing}, unknown anchors {unknown}")

    positions: dict[str, tuple[float, float]] = {}
    for anchor_id in anchor_ids:
        v = table[anchor_id]
        if (not isinstance(v, list) or len(v) != 2
                or not all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in v)):
            raise ValueError(f"{path}: {anchor_id} must be [x, y] in meters, got {v!r}")
        positions[anchor_id] = (float(v[0]), float(v[1]))

    origin, x_axis = anchor_ids[0], anchor_ids[1]
    if math.hypot(*positions[origin]) > _FRAME_TOL_M:
        raise ValueError(f"{path}: {origin} must be at [0.0, 0.0], got {list(positions[origin])}")
    if abs(positions[x_axis][1]) > _FRAME_TOL_M:
        raise ValueError(f"{path}: {x_axis} must lie on the x axis (y = 0), got {list(positions[x_axis])}")
    return AnchorCoordinates(positions)
