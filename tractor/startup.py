# Author: Delia Jasper
# Updated: 2026-11-28

"""One call to go from files on disk to a ready Tracker.

Three kinds of setting, three homes:
    constants.py   physics / firmware facts that never change per venue
    config.toml    tunables (noise, thresholds, delays) -> TractorConfig
    anchors.toml   measured anchor positions for THIS install -> AnchorCoordinates
                   (written by calibration.save_layout, or tape-measured by hand)

Example::

    tracker = load_tracker("config.toml", "anchors.toml")
    for estimate in tracker.run(source.range_records()):
        ...
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from tractor.calibration import load_layout
from tractor.config import load_config
from tractor.tracking.tracker import Tracker


def load_tracker(
    config_path: Optional[str | Path] = "config.toml",
    anchors_path: str | Path = "anchors.toml",
) -> Tracker:
    """Load the config and anchor layout and build a Tracker from them.

    Args:
        config_path: TOML settings file, or None for all defaults.
        anchors_path: TOML anchor-position file (see calibration.load_layout).

    Raises:
        FileNotFoundError / ValueError: from load_config or load_layout, with
            the offending file and key in the message.
    """
    # TODO(frame): under the show model, the layout comes from the selected
    # show's ACTIVE setup (latest successful calibration for this load-in),
    # not a fixed anchors.toml. Take a show (name or folder) instead of
    # anchors_path, load the show's frame settings (W x D) with it, and have
    # load_layout check the layout belongs to that show.
    config = load_config(config_path)
    layout = load_layout(anchors_path)
    return Tracker(layout, config)
