# Author: Delia Jasper
# Updated: 2026-11-03

"""Real-time tracking: an Adaptive EKF per wearable. Most callers only need ``Tracker``.

Files:
    tracker.py     Tracker: raw RANGE RECORDs in, PositionEstimates out.
                   Keeps one filter per wearable and works out dt.
    ekf.py         AdaptiveEKF: the Kalman filter for ONE wearable (motion
                   model, range model, start / restart logic).
    adaptation.py  The adaptive rules the EKF runs every frame
                   (noise learning, NLOS gate, motion adaptation).

Typical use::

    tracker = Tracker(layout, config)
    for record in source.range_records():
        estimate = tracker.process(record)   # None until the track can start
        if estimate is not None:
            draw(estimate.wearable, estimate.x, estimate.y)

To compare against a plain (non-adaptive) EKF::

    Tracker(layout, config, rules_factory=lambda: [NoAdaptation()])
"""

from tractor.tracking.adaptation import (
    AdaptationRule,
    MotionAdaptation,
    NlosGate,
    NoAdaptation,
    NoiseLearning,
    default_rules,
)
from tractor.tracking.ekf import AdaptiveEKF
from tractor.tracking.tracker import Tracker

__all__ = [
    "AdaptationRule", "AdaptiveEKF", "MotionAdaptation", "NlosGate",
    "NoAdaptation", "NoiseLearning", "Tracker", "default_rules",
]
