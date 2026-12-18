# Author: Delia Jasper
# Updated: 2026-11-03

"""Anchor self-calibration. Most callers only need ``calibrate``.

At startup the four anchors range to EACH OTHER (the "survey"). From the six
anchor-to-anchor distances this package works out where the anchors stand,
so nobody has to tape-measure the stage.

Everything lives in calibrate.py: Survey -> meters (via twr.py),
storing the survey, outlier removal, MDS + least-squares solve, validation,
and saving / loading the layout TOML.

Public functions (re-exported here):
    calibrate(survey, config)             -> CalibrationResult
    calibrate_from_source(source, config, survey_path, layout_path) -> CalibrationResult
    save_layout(layout, path) / load_layout(path)
    save_survey(survey, path, config) / load_survey(path) -> Survey
"""

from tractor.calibration.calibrate import (
    calibrate,
    calibrate_from_source,
    load_layout,
    load_survey,
    save_layout,
    save_survey,
)

__all__ = ["calibrate", "calibrate_from_source", "load_layout", "load_survey", "save_layout", "save_survey"]
