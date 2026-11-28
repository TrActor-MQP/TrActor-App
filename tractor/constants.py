# Author: Delia Jasper
# Updated: 2026-11-11

# MAKE NIC LOOK AT THIS


SPEED_OF_LIGHT = 299_792_458.0  # m/s

# ---------------------------------------------------------------------------
# DW3000 timing
# ---------------------------------------------------------------------------

# TODO: CHECK THIS IS CORRECT
DW_TICKS_PER_SECOND = 128 * 499.2e6  # ticks/s
DW_TIME_OFFSET = 1.0 / DW_TICKS_PER_SECOND  # s per tick (~15.65e-12)
DW_DISTANCE_PER_TICK = 4.7e-3 # each tick covers ~4.7 mm

# TODO: CHECK THIS IS CORRECT
# The clock-offset reading ("Timesync" in PACKETS, from dwt_readclockoffset)
# is a signed 16-bit number. Dividing by 2^26 gives the fractional rate
# difference between the two radios' clocks. 
TIMESYNC_SCALE = 2 ** 26

# A wearable that misses an anchor's R1 fills that entry's Tround1 with this
# value so the app knows to skip it (TRA-CB-05 > TWR R2 layout).
MISSED_REPLY = 0xFFFF_FFFF

# ---------------------------------------------------------------------------
# System layout
# ---------------------------------------------------------------------------

# The ORDER matters in calibration: ANCHOR_IDS[0] (MA) becomes the origin
# MA is always the origin (0, 0)
ANCHOR_IDS = ("MA", "A1", "A2", "A3")

# TODO: NOT SURE IF I NEED THIS, NEED TO FIGURE OUT SUPERFRAMES
SUPERFRAME_MODULUS = 2 ** 16

# TODO: UPDATE WHEN CHASE KNOWS
EXPECTED_CAL_BYTES = 46
EXPECTED_RANGE_BYTES = 71
