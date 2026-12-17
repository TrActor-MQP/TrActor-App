# Author: Delia Jasper
# Updated: 2026-11-11

# MAKE NIC LOOK AT THIS

from enum import IntEnum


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


# The ORDER matters in calibration: ANCHOR_IDS[0] (MA) becomes the origin
# MA is always the origin (0, 0). (The firmware lists anchors A1, A2, A3, MA;
# that order is UsbSource.READY_ORDER and doesn't affect this one.)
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

# TODO: NOT SURE IF I NEED THIS, NEED TO FIGURE OUT SUPERFRAMES
SUPERFRAME_MODULUS = 2 ** 16

# TODO: UPDATE WHEN CHASE KNOWS
EXPECTED_CAL_BYTES = 39
EXPECTED_RANGE_BYTES = 65

# ---------------------------------------------------------------------------
# Wearable IMU (raw RANGE RECORD values; tractor-common usb_samples.json)
# ---------------------------------------------------------------------------

GRAVITY_MPS2 = 9.80665
ACCEL_LSB_PER_G = 2048      # accelerometer: raw counts per g
GYRO_LSB_PER_DPS = 16.4     # gyroscope: raw counts per degree/second
