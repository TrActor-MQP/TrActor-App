# Author: Delia Jasper
# Updated: 2026-12-20

"""TrActor desktop app: UWB anchor calibration and real-time actor tracking.

Big picture
-----------
Four UWB anchors (MA = master anchor, plus A1, A2, A3) stand around the stage.
Actors wear a UWB "wearable" on their belt. The radios (Qorvo DW3000) do not
compute any distances themselves: they only exchange packets and record raw
timestamps. The master anchor forwards those raw timestamps (plus each
wearable's IMU readings) to this desktop app over USB-C, and everything else
(distance math, anchor calibration, position tracking) happens here, in Python.

There are two phases at every startup:

    1. Calibration (``tractor.calibration``): the anchors range to each other
       ("the survey") so the app can work out where they are standing. The
       result is an ``AnchorCoordinates`` (2D positions in meters, MA at the
       origin, A1 on the +x axis), saved to a TOML file.
    2. Tracking (``tractor.tracking``): each wearable ranges to every anchor
       once per 100 ms superframe; one Extended Kalman Filter per wearable
       turns those ranges (and, once enabled, its IMU) into a position and
       heading.

Data flow
---------
    UsbSource (sources.py: the master anchor over USB-C)
        |  run_survey()    -> Survey         (types.py)
        |  range_records() -> TrackerReport  (types.py), one per wearable per superframe
        v
    twr.py  (raw DW3000 ticks -> meters)
        |
        +--> calibration/  (Survey -> AnchorCoordinates, saved as TOML)
        +--> tracking/     (TrackerReport + AnchorCoordinates -> PositionEstimate)

Package map:
    constants.py    fixed physical / protocol numbers (speed of light, tick size, anchor addresses)
    types.py        data containers passed between stages
    config.py       every tunable number, plus the config.toml loader
    exceptions.py   every error the app raises on purpose (TractorError and below)
    startup.py      load_tracker(config.toml, anchors.toml) -> ready Tracker
    sources.py      UsbSource: USB-C framing, parsing, and conversion to types.py
    twr.py          raw DW3000 times -> distance (the only place this is done)
    calibration/    anchor self-calibration
    tracking/       Tracker + one EKF per wearable

Testing without hardware: tests/ feeds the firmware team's recorded USB
streams (tests/fixtures/usb_samples.json) through a fake serial port
(tests/usb_fakes.py), and simulates walking wearables for the tracker.

Checking against the real hardware
----------------------------------
Every place where the code makes an assumption about the real boards,
firmware, packet layout or physical setup is marked with a comment that
starts with ``HARDWARE CHECK``. Search the repo for that string to get the
full list of things to confirm before trusting results from real hardware.
"""
