# Author: Delia Jasper
# Updated: 2026-11-03

"""Physical and protocol constants used throughout the TrActor desktop app.

Everything here is fixed by physics, by the DW3000 chip, or by the TrActor
packet definitions (TRA-CB-05). Values that someone might want to tune live in
``tractor/config.py`` instead.
"""

# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------

# Speed of light in a vacuum, in meters per second. UWB travels through air,
# which is about 0.03 % slower, but that error (~0.3 mm per meter) is far below
# our 10 cm accuracy target, so we use the vacuum value like Qorvo's examples.
SPEED_OF_LIGHT = 299_792_458.0  # m/s

# ---------------------------------------------------------------------------
# DW3000 timing
# ---------------------------------------------------------------------------

# The DW3000 timestamps packets with a 40-bit counter that ticks at
# 128 x 499.2 MHz (about 63.9 GHz). One tick is therefore ~15.65 ps, which is
# ~4.7 mm of light travel. Every raw time in R1/R2 packets (Tround1, Treply1)
# is counted in these ticks.
DW_TICKS_PER_SECOND = 128 * 499.2e6  # ticks/s
DW_TIME_UNIT_S = 1.0 / DW_TICKS_PER_SECOND  # s per tick (~15.65e-12)

# The clock-offset reading ("Timesync" in PACKETS, from dwt_readclockoffset)
# is a signed 16-bit number. Dividing by 2^26 gives the fractional rate
# difference between the two radios' clocks. TRA-CB-05 > "How the server
# computes distance":  epsilon = Timesync / 2^26
TIMESYNC_SCALE = 2 ** 26

# A wearable that misses an anchor's R1 fills that entry's Tround1 with this
# value so the app knows to skip it (TRA-CB-05 > TWR R2 layout).
MISSED_REPLY = 0xFFFF_FFFF

# Raw time fields are unsigned 32-bit. 2^32 ticks covers ~67 ms, which is far
# longer than any single exchange.
U32_MAX = 0xFFFF_FFFF

# ---------------------------------------------------------------------------
# System layout
# ---------------------------------------------------------------------------

# The four anchors, in the order used everywhere in the app: the master anchor
# (MA) plus the three ranging-only anchors. TRA-CB-05 calls MA "the fourth
# anchor" in R2 entry lists; we list it first because calibration puts MA at
# the origin of the coordinate frame.
ANCHOR_IDS = ("MA", "A1", "A2", "A3")

# The superframe number in the TDMA beacon is 16 bits and wraps around.
SUPERFRAME_MODULUS = 2 ** 16
