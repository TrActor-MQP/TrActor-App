# Author: Delia Jasper
# Updated: 2026-12-20

# MAKE NIC LOOK AT THIS

"""Fixed physical and protocol numbers: things that never change per venue.

Tunable values (noise, thresholds, delays) live in config.py instead. The
DW3000 and packet values below match the firmware team's recorded USB
fixture (tests/fixtures/usb_samples.json, "constants" and "distance_formula"),
which follows the PACKETS sheet's proposed layouts. They still need
confirming against real boards.
"""

from enum import IntEnum


SPEED_OF_LIGHT = 299_792_458.0  # m/s

# ---------------------------------------------------------------------------
# DW3000 timing
# ---------------------------------------------------------------------------

# One DW3000 time unit: 1 / (128 x 499.2 MHz) = ~15.65 ps. Tround1 and Treply1
# in every packet are counted in these units. Matches the fixture's dtu_per_s.
# HARDWARE CHECK: if static ranges are off by a constant PERCENTAGE, check this.
DW_TICKS_PER_SECOND = 128 * 499.2e6  # ticks/s (63.8976e9)
DW_TIME_OFFSET = 1.0 / DW_TICKS_PER_SECOND  # s per tick (~15.65e-12)
DW_DISTANCE_PER_TICK = 4.7e-3  # light travels ~4.7 mm per tick (reference only; unused)

# The clock-offset reading ("Timesync" in PACKETS, from dwt_readclockoffset)
# is a signed 16-bit number. Dividing by 2^26 gives the fractional rate
# difference between the two radios' clocks, as in the DW3000
# ss_twr_initiator example. Used in twr.message_distance_m.
TIMESYNC_SCALE = 2 ** 26

# A wearable that misses an anchor's R1 fills that entry's Tround1 with this
# value so the app knows to skip it (TRA-CB-05 > TWR R2 layout). Survey
# entries use the same marker.
MISSED_REPLY = 0xFFFF_FFFF

# ---------------------------------------------------------------------------
# System layout
# ---------------------------------------------------------------------------

class Anchor(IntEnum):
    """The four anchors and the UWB short address each one always uses.

    Fixed in the firmware (tractor-common msg.h, TRACTOR_ADDR_ASCII): the
    address is the anchor's two-letter name in ASCII, first letter in the low
    byte. So A1 = 'A' (0x41) | '1' (0x31) << 8 = 0x3141, and every message
    that names an anchor carries one of these numbers.

        Anchor(0x3141).name -> "A1"        Anchor.MA.value -> 0x414D
    """
    A1 = 0x3141
    A2 = 0x3241
    A3 = 0x3341
    MA = 0x414D


# Anchor IDs in the app's order. The ORDER matters in calibration:
# ANCHOR_IDS[0] (MA) is placed at the origin (0, 0) and ANCHOR_IDS[1] (A1) on
# the +x axis, and the winding check walks MA -> A1 -> A2 -> A3. The firmware
# lists anchors in a different order (A1, A2, A3, MA: UsbSource.READY_ORDER,
# and the anchor order inside a RANGE RECORD); that doesn't affect this one.
# TODO(frame): the order still matters under the show frame (MA = origin,
# A1 = +x edge), but "the winding check walks MA -> A1 -> A2 -> A3" goes
# away: A2 and A3 become interchangeable (anywhere inside the rectangle).
# Update this comment when winding is removed.
ANCHOR_IDS = tuple(a.name for a in (Anchor.MA, Anchor.A1, Anchor.A2, Anchor.A3))


def wearable_name(address: int) -> str:
    """Name for a wearable's short address: 0x0001 -> "W1".

    The ONE place wearable names are made, so sources.py, the tracker and the
    per-wearable settings in config.toml (antenna_delay_m) all agree.

    The master anchor hands addresses out in join order (0x0001, 0x0002, ...)
    and never reuses one in a session, so "W1" means "the first wearable to
    join this session", not a particular belt. A specific board is identified
    by its 64-bit device ID (UsbSource.wearableIds, from WEARABLE FOUND).
    """
    return f"W{address}"


# The superframe number in each RANGE RECORD is a u16: it counts up once per
# superframe and wraps 65535 -> 0. The tracker takes superframe differences
# modulo this to get dt across the wrap.
SUPERFRAME_MODULUS = 2 ** 16

# Payload sizes of SURVEY RAW (0x82) and RANGE RECORD (0x84), in bytes.
# Reference only: sources.py checks lengths against its struct layouts
# (UsbSource.SURVEY_RAW_STRUCT / RANGE_RECORD_STRUCT), which give the same sizes.
# TODO: UPDATE WHEN CHASE KNOWS (the layouts are still a proposal)
EXPECTED_CAL_BYTES = 39
EXPECTED_RANGE_BYTES = 65

# ---------------------------------------------------------------------------
# Wearable IMU (raw RANGE RECORD values; tractor-common usb_samples.json)
# ---------------------------------------------------------------------------

# Scale factors UsbSource.to_tracker_report uses to turn raw IMU counts into
# SI units (m/s^2 and rad/s). They correspond to a +-16 g accelerometer range
# and a +-2000 deg/s gyroscope range.
# HARDWARE CHECK: confirm against the IMU's configured full-scale ranges.
GRAVITY_MPS2 = 9.80665
ACCEL_LSB_PER_G = 2048      # accelerometer: raw counts per g
GYRO_LSB_PER_DPS = 16.4     # gyroscope: raw counts per degree/second
