# Author: Delia Jasper
# Updated: 2026-11-03

"""TrActor desktop app: UWB anchor calibration and real-time actor tracking.

Big picture
-----------
Four UWB anchors (MA = master anchor, plus A1, A2, A3) stand around the stage.
Actors wear a UWB "wearable" on their belt. The radios (Qorvo DW3000) do not
compute any distances themselves: they only exchange packets and record raw
timestamps. The master anchor forwards those raw timestamps to this desktop
app over USB-C, and everything else (distance math, anchor calibration,
position tracking) happens here, in Python.

There are two phases at every startup:

    1. Calibration (``tractor.calibration``): the anchors range to each other
       ("the survey") so the app can work out where they are standing. The
       result is an ``AnchorLayout`` (2D positions in meters).
    2. Tracking (``tractor.tracking``): each wearable ranges to every anchor
       once per 100 ms superframe; an Extended Kalman Filter turns
       those ranges into a smoothed position + velocity per wearable.

Data flow
---------
    DataSource (sources.py: USB / simulator / saved log)
        |  raw CalSample / RangeRecord objects (types.py)
        v
    twr.py  (raw DW3000 ticks -> meters)
        |
        +--> calibration/  (survey -> AnchorLayout)
        +--> tracking/     (RangeRecord + AnchorLayout -> PositionEstimate)

Package map:
    constants.py    fixed physical / protocol numbers (speed of light, tick size, ...)
    types.py        data containers passed between stages
    config.py       every tunable number, plus the config.toml loader
    startup.py      load_tracker(config.toml, anchors.toml) -> ready Tracker
    sources.py      where raw data comes from (USB-C, simulator, saved log)
    twr.py          raw DW3000 times -> distance
    sim.py          simulated stage for testing without hardware
    calibration/    anchor self-calibration
    tracking/       EKF, one per wearable

Checking against the real hardware
----------------------------------
Every place where the code makes an assumption about the real boards,
firmware, packet layout or physical setup is marked with a comment that
starts with ``HARDWARE CHECK:``. Search the repo for that string to get the
full list of things to confirm before trusting results from real hardware.
"""
