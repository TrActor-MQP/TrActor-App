# Author: Delia Jasper
# Updated: 2026-11-03

"""Anchor self-calibration. Most callers only need ``calibrate``.

At startup the four anchors range to EACH OTHER (the "survey"). From the six
anchor-to-anchor distances this package works out where the anchors stand,
so nobody has to tape-measure the stage.

Files, in pipeline order:
    clean.py      raw samples -> six clean pair distances, + sanity checks
    solve.py      six distances -> 2D anchor positions in a fixed frame
    calibrate.py  runs the whole pipeline, validates the result, and
                  saves / loads the layout to a TOML file

Public functions (re-exported here):
    calibrate(samples, config)            -> CalibrationResult
    calibrate_from_source(source, config) -> CalibrationResult
    save_layout(layout, path) / load_layout(path)
"""

from tractor.calibration.calibrate import calibrate, calibrate_from_source, load_layout, save_layout

__all__ = ["calibrate", "calibrate_from_source", "load_layout", "save_layout"]
