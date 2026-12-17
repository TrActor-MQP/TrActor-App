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
import numpy as np
import matplotlib.pyplot as plt
from sklearn import manifold
from sklearn.datasets import load_digits
from sklearn.manifold import MDS

from tractor.calibration.clean import check_pairs, estimate_pairs
from tractor.calibration.solve import solve_layout
from tractor.config import CalibrationConfig, TractorConfig
from tractor.constants import ANCHOR_IDS
from tractor.sources import DataSource
from tractor.types import CalibrationResult, AnchorCalCleaned, AnchorCoordinates, Survey

# TODO: Fix after knowing true packet contents

mds = manifold.MDS(
    n_components=2,
    max_iter=300,
    eps=1e-6,
    n_init=1,
    random_state=42,
    metric=True,
    n_jobs=1,
)

# TODO: Figure out how to compute distance matrix

def validate(residuals: dict[tuple[str, str], float], cfg: CalibrationConfig) -> None:
    """Step 5: does the solved layout agree with what was measured?
    """
    pass


def calibrate(
    survey: Survey,
    config: TractorConfig | None = None,
    anchor_ids: tuple[str, ...] = ANCHOR_IDS,
) -> None:
    """Run the full anchor calibration on one survey.

    Check ``survey.summary`` first: if it isn't complete, warn (or offer a
    re-run) before solving with what arrived.
    """
    pass


def calibrate_from_source(source: DataSource, config: TractorConfig | None = None) -> None:
    """Collect one survey from a DataSource (USB, simulator, replay) and calibrate.

    ``source.run_survey()`` returns the whole Survey, or None if it was stopped.
    """
    pass


def save_layout(layout: AnchorCoordinates, path: str | Path) -> None:
    """Write anchor positions to a TOML file, e.g.
    """
    pass


def load_layout(path: str | Path) -> None:
    """Read anchor positions written by ``save_layout``.
    """
    pass
