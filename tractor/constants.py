# Author: Delia Jasper
# Updated: 2026-11-03

"""Physical and protocol constants used throughout the TrActor desktop app.

Everything here is fixed by physics, by the DW3000 chip, or by the TrActor
packet definitions (TRA-CB-05). Values that someone might want to tune live in
``tractor/config.py`` instead.

Nothing in this file should ever need to change for a different stage or a
different rehearsal. If one of these numbers turns out to be wrong for the
real boards, it means the firmware or the packet format is different from
what TRA-CB-05 describes. Fix the number here, and every module that
imports it picks up the change.

Who uses what:
    SPEED_OF_LIGHT, DW_TIME_UNIT_S, TIMESYNC_SCALE, MISSED_REPLY -> twr.py, sim.py
    ANCHOR_IDS                                                    -> calibration/, sim.py
    SUPERFRAME_MODULUS                                            -> tracking/tracker.py, sim.py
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
#
# HARDWARE CHECK: this is the same constant Qorvo's driver calls
# DWT_TIME_UNITS (1.0 / 499.2e6 / 128.0). If the firmware ever sends times in
# a different unit (e.g. already converted to picoseconds), twr.py will be
# off by a large constant factor and every distance will be nonsense.
DW_TICKS_PER_SECOND = 128 * 499.2e6  # ticks/s
DW_TIME_UNIT_S = 1.0 / DW_TICKS_PER_SECOND  # s per tick (~15.65e-12)

# The clock-offset reading ("Timesync" in PACKETS, from dwt_readclockoffset)
# is a signed 16-bit number. Dividing by 2^26 gives the fractional rate
# difference between the two radios' clocks. TRA-CB-05 > "How the server
# computes distance":  epsilon = Timesync / 2^26
#
# Size check: 1 ppm of clock difference gives a Timesync of ~67 (2^26 * 1e-6).
# Real DW3000 crystals are within about +/-20 ppm of each other, so expect
# Timesync values roughly between -1500 and +1500 on real hardware.
#
# HARDWARE CHECK: 2^26 is correct for the DW3000 (Qorvo's DW3000 examples
# divide by (1 << 26)). The older DW1000 used a different formula. Also check
# the SIGN convention: twr.py assumes the value is exactly what
# dwt_readclockoffset() returns, read by the INITIATOR on the R1 it received,
# and passed through unchanged (no sign flip, no rescaling). The test in
# tests/test_twr.py::test_without_clock_correction_the_error_is_large shows
# that getting this wrong costs meters, not centimeters.
TIMESYNC_SCALE = 2 ** 26

# A wearable that misses an anchor's R1 fills that entry's Tround1 with this
# value so the app knows to skip it (TRA-CB-05 > TWR R2 layout).
#
# HARDWARE CHECK: confirm the firmware really writes 0xFFFFFFFF (all ones, in
# the u32 Tround1 field) for a missed reply, and not e.g. 0 or a separate
# flag byte. twr.distance_m also treats it as "missed" if it appears in
# Treply1.
MISSED_REPLY = 0xFFFF_FFFF

# Raw time fields are unsigned 32-bit. 2^32 ticks covers ~67 ms, which is far
# longer than any single exchange.
#
# HARDWARE CHECK: the DW3000's own timestamps are 40-bit. This code assumes
# the FIRMWARE already subtracted the two timestamps (e.g. R1 RX - INIT TX)
# using wrapping u32 arithmetic and sends the DIFFERENCE (Tround1, Treply1),
# not the raw timestamps themselves. If the firmware ever sends raw
# timestamps, the subtraction (and the 32/40-bit wraparound) must be added
# in twr.py. (Currently unused in code; kept for the future USB parser.)
U32_MAX = 0xFFFF_FFFF

# ---------------------------------------------------------------------------
# System layout
# ---------------------------------------------------------------------------

# The four anchors, in the order used everywhere in the app: the master anchor
# (MA) plus the three ranging-only anchors. TRA-CB-05 calls MA "the fourth
# anchor" in R2 entry lists; we list it first because calibration puts MA at
# the origin of the coordinate frame.
#
# The ORDER matters in calibration: ANCHOR_IDS[0] (MA) becomes the origin
# (0, 0), ANCHOR_IDS[1] (A1) defines the +x direction, and the walking order
# MA -> A1 -> A2 -> A3 is what CalibrationConfig.winding ("ccw"/"cw") refers to.
#
# HARDWARE CHECK: on the real stage, the anchors must physically be placed so
# that walking MA -> A1 -> A2 -> A3 goes around the stage (not across a
# diagonal), in the direction set by config.toml [calibration] winding.
# The USB parser (sources.UsbSource, not written yet) must map each anchor's
# u16 short address to exactly these strings.
ANCHOR_IDS = ("MA", "A1", "A2", "A3")

# The superframe number in the TDMA beacon is 16 bits and wraps around.
# At 10 Hz, 65536 superframes is ~1 h 49 min, so a long rehearsal WILL wrap;
# tracker.py handles this by taking differences modulo this number.
#
# HARDWARE CHECK: confirm the beacon's superframe counter really is 16 bits
# and counts up by exactly 1 per superframe.
SUPERFRAME_MODULUS = 2 ** 16
