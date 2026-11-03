# Author: Delia Jasper
# Updated: 2026-11-03

"""TrActor desktop app: UWB anchor calibration and real-time actor tracking.

Package map:
    constants.py    fixed physical / protocol numbers
    types.py        data containers passed between stages
    config.py       every tunable number
    sources.py      where raw data comes from (USB-C, simulator, saved log)
    twr.py          raw DW3000 times -> distance
    sim.py          simulated stage for testing without hardware
    calibration/    anchor self-calibration
    tracking/       adaptive EKF, one per wearable
"""
