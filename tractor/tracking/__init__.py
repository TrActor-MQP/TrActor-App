# Author: Delia Jasper
# Updated: 2026-12-20

"""Real-time tracking: an EKF per wearable. Most callers only need ``Tracker``.

Nothing is re-exported here: import from the modules
(``from tractor.tracking.tracker import Tracker``), or build one with
``tractor.startup.load_tracker``.

Files:
    tracker.py     Tracker: TrackerReports in, PositionEstimates out.
                   Keeps one filter per wearable, works out dt from
                   superframe numbers, turns raw times into ranges (twr.py).
    ekf.py         EKF: the Kalman filter for ONE wearable (motion model,
                   range + IMU model, start / restart / NLOS logic).

Typical use::

    tracker = Tracker(layout, config)       # layout: AnchorCoordinates
    for record in source.range_records():
        estimate = tracker.process(record)   # None until the track can start
        if estimate is not None:
            draw(estimate.wearable, estimate.x, estimate.y)
"""

