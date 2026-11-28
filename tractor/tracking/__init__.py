# Author: Delia Jasper
# Updated: 2026-11-11

# likely not being used but leaving it for now

"""Real-time tracking: an EKF per wearable. Most callers only need ``Tracker``.

Files:
    tracker.py     Tracker: raw RANGE RECORDs in, PositionEstimates out.
                   Keeps one filter per wearable and works out dt.
    ekf.py         EKF: the Kalman filter for ONE wearable (motion
                   model, range model, start / restart logic).

Typical use::

    tracker = Tracker(layout, config)
    for record in source.range_records():
        estimate = tracker.process(record)   # None until the track can start
        if estimate is not None:
            draw(estimate.wearable, estimate.x, estimate.y)
"""

