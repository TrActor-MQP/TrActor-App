# Author: Delia Jasper
# Updated: 2026-11-11

"""Where raw data comes from: one interface, several plug-ins.

All hardware data reaches the desktop app over USB-C from the master anchor.
The calibration and tracking code never talk to USB directly. They ask a
``DataSource`` for survey samples or range records, so the same code runs on:

    * ``UsbSource``    - the real master anchor (stub until the USB message
                         byte layouts are fixed in TRA-CB-05),

"""

from __future__ import annotations
from typing import Iterator, Protocol
import serial
from cobs import cobs

from tractor.constants import EXPECTED_CAL_BYTES, EXPECTED_RANGE_BYTES
from tractor.types import AnchorCalRaw, AnchorMessage, TrackerReport

import binascii, struct, serial
from serial.tools import list_ports


class DataSource(Protocol):
    """Anything that can supply raw calibration survey samples or range records.

    Interface used to define all types of DataSources. Not used directly. Implemented
    by UsbSource, the main source of measurement data.
    """

    def cal_samples(self) -> Iterator[AnchorCalRaw]:
        """Raw anchor-to-anchor exchanges from one calibration survey.

        Should yield every AnchorCalRaw of ONE survey, then stop, so the
        caller can collect them all with ``list(...)`` and calibrate.
        """
        ...

    def range_records(self) -> Iterator[TrackerReport]:
        """Raw tracking records, one per wearable per superframe, in time order.

        For a live source this never ends on its own (it yields records as
        they arrive). Records from different wearables can be interleaved.
        """
        ...

# This part talks to the firmware, likely individual methods for handling each packet type,
# saving each entry into a log of either calibration samples or range records.
# TODO: USB IMPLEMENTATION SHOULD GO HERE
class UsbSource:

    HDR = struct.Struct("<BH")
    CRC = struct.Struct("<H")           # CRC-16/CCITT-FALSE (u16)
    SURVEY_RAW = struct.Struct("<HB" + "HIIh" * 3)     # 39 bytes
    RANGE_RECORD = struct.Struct("<HH" + "HIIh" * 4 + "6hB")  # 65 bytes
     # RANGE RECORD 0x84: 4 + 4×12 + 13 = 65 bytes
    RANGE_HEAD = struct.Struct("<HH")    # superframe (u16), wearable address (u16)
    IMU = struct.Struct("<6hB")          # accelX, accelZ, gyroY, magX, magY, magZ (i16), battery (u8)
    ANCHOR = struct.Struct("<HIIh")   # 12 bytes: address, Tround1, Treply1, Timesync
    # SURVEY RAW 0x82: 3 + 3×12 = 39 bytes
    SURVEY_HEAD = struct.Struct("<HB")   # initiator address (u16), sequence number (u8)
    READY_HEAD = struct.Struct("<BB")   # protocol version (u8), anchor count (u8)
    READY_ENTRY = struct.Struct("<H8sBB")  # address (u16), device ID (8 bytes), battery (u8), firmware (u8)
    READY_ORDER = ("A1", "A2", "A3", "MA")  # order the anchors are listed in ANCHORS READY

    # Message types 
    START_CALIBRATION = 0x01
    ACK = 0x80
    ANCHORS_READY = 0x81
    SURVEY_RAW = 0x82
    RANGE_RECORD = 0x84
    SURVEY_DONE = 0x88
    ERROR = 0x8F

    def __init__(self, portName: str, baudrate: int):
        self.portName = portName
        self.baudrate = baudrate # TODO: confirm with chase
        self.ser = serial.Serial()
        self._buf = bytearray()
        self.anchorNames: dict[int, str] = {}  # UWB address -> "MA"/"A1"/..., filled by ANCHORS READY
        self.badFrames = 0

    def openPort(self):
        self.ser.port = self.portName
        self.ser.baudrate = self.baudrate
        self.ser.timeout = 1
        self.ser.dtr = True  # the master anchor keeps the link open while DTR is held
        self.ser.open()

    def closePort(self):
        self.ser.close()
    
    def __enter__(self):
        self.openPort()
        return self

    def __exit__(self, *exc):
        self.closePort()

    # ------------------------------------------------------------------
    # RECEIVING RAW DATA
    # ------------------------------------------------------------------
    # TODO: add clean stop to stream if cable unplugged or no data
    def parse_frame(self, raw: bytes):
        f = cobs.decode(raw) # raw = bytes between two 0x00s, without the 0x00
        if len(f) < self.HDR.size + self.CRC.size:
            raise ValueError("short frame")
        ftype, length = self.HDR.unpack_from(f, 0) # first 3 bytes
        if len(f) != 3 + length + 2:
            raise ValueError("bad length")
        (crc,) = struct.unpack_from("<H", f, len(f) - 2) # last 2 bytes
        if binascii.crc_hqx(f[:-2], 0xFFFF) != crc:
            raise ValueError("bad CRC")
        return ftype, f[3:-2] # just the payload

    # ------------------------------------------------------------------
    # SENDING FRAMES
    # ------------------------------------------------------------------

    def build_frame(self, ftype: int, payload: bytes = b"") -> bytes:
        f = self.HDR.pack(ftype, len(payload)) + payload
        f += self.CRC.pack(binascii.crc_hqx(f, 0xFFFF))
        return cobs.encode(f) + b"\x00"

    def send(self, ftype: int, payload: bytes = b""):
        self.ser.write(self.build_frame(ftype, payload))

    def read_frames(self) -> Iterator[tuple[int, bytes]]:
        """Yield (type, payload) for every good frame, forever.

        Bad frames are counted in self.badFrames and skipped. ANCHORS READY is
        handled here so the address -> name map is always up to date.
        """
        while True:
            # Read whatever is waiting, or wait up to `timeout` for 1 byte.
            self._buf += self.ser.read(self.ser.in_waiting or 1)
            while b"\x00" in self._buf:
                raw, _, rest = self._buf.partition(b"\x00")
                self._buf = bytearray(rest)
                if not raw:
                    continue
                try:
                    ftype, payload = self.parse_frame(bytes(raw))
                except (cobs.DecodeError, ValueError, struct.error):
                    self.badFrames += 1
                    continue
                if ftype == self.ANCHORS_READY:
                    self.parse_anchors_ready(payload)
                yield ftype, payload

    # ------------------------------------------------------------------
    # PAYLOAD PARSING
    # ------------------------------------------------------------------
    # TODO: fix wrong payload sizes crashing everything, add error handling
    def parse_survey(self, p: bytes):
        initiator, seq = self.SURVEY_HEAD.unpack_from(p, 0)
        responders = list(self.ANCHOR.iter_unpack(p[3:39]))   # 3 tuples
        return initiator, seq, responders

    def parse_range(self, p: bytes):
        superframe, wearable = self.RANGE_HEAD.unpack_from(p, 0)
        anchors = list(self.ANCHOR.iter_unpack(p[4:52]))      # 4 tuples, the 4th is the master anchor
        ax, az, gy, mx, my, mz, battery = self.IMU.unpack_from(p, 52)
        return superframe, wearable, anchors, (ax, az, gy, mx, my, mz), battery

    def parse_anchors_ready(self, p: bytes):
            _version, count = self.READY_HEAD.unpack_from(p, 0)
            entries = self.READY_ENTRY.iter_unpack(p[2:2 + count * self.READY_ENTRY.size])
            for name, (address, _devId, _battery, _fw) in zip(self.READY_ORDER, entries):
                self.anchorNames[address] = name

    def name(self, address: int) -> str:
        """Anchor name for a UWB address, or the address in hex if not known yet."""
        return self.anchorNames.get(address, f"0x{address:04X}")

    # ------------------------------------------------------------------
    # DataSource interface (plain tuples -> data types)
    # ------------------------------------------------------------------
    # TODO: add timeout with ACK error handling, handle if SURVEY DONE lost, and figure out if start calibration will retry, likely every 250ms up to 3 tries
    # TODO: wait for ANCHORS READY before starting calibration, and handle if it gets lost 
    def cal_samples(self) -> Iterator[AnchorCalRaw]:
        """Start a survey, then yield one AnchorCalRaw per round, until SURVEY DONE.

        Each SURVEY RAW is one initiator measured against the other 3 anchors.
        One frame from each of the 4 initiators gives all 12 directed pairs,
        which is one AnchorCalRaw.
        """
        self.send(self.START_CALIBRATION)  # TODO: resend if no ACK within 250 ms (note 6)
        round_: dict[str, list] = {}  # initiator name -> its 3 responder tuples
        for ftype, payload in self.read_frames():
            if ftype == self.SURVEY_RAW:
                initiator, _seq, responders = self.parse_survey(payload)
                round_[self.name(initiator)] = responders
                if len(round_) == 4:
                    yield self.to_anchor_cal_raw(round_)
                    round_ = {}
            elif ftype == self.SURVEY_DONE:
                return
            elif ftype == self.ERROR:
                print(f"master anchor error {payload[0]}: {payload[1:].decode(errors='replace')}")

    def range_records(self) -> Iterator[TrackerReport]:
        """Yield one TrackerReport per RANGE RECORD, forever."""
        for ftype, payload in self.read_frames():
            if ftype == self.RANGE_RECORD:
                yield self.to_tracker_report(*self.parse_range(payload))
            elif ftype == self.ERROR:
                print(f"master anchor error {payload[0]}: {payload[1:].decode(errors='replace')}")

    # ------------------------------------------------------------------
    # Conversions NEEDS WORK
    # ------------------------------------------------------------------

    # TODO: This needs work
    # TODO: So this only contains data from one round, so only one anchor as initiator
    # i need to know how the anchors run calibration to know if they need to be handled by separate 
    # methods or if it can just get looped through
    def to_anchor_cal_raw(self, round_: dict[str, list]) -> AnchorCalRaw:
        # (initiator, responder) -> (init, reply, tround1, treply1, timesync)
        pairs = {}
        for init, responders in round_.items():
            for address, tround1, treply1, timesync in responders:
                reply = self.name(address)
                pairs[(init, reply)] = (init, reply, float(tround1), float(treply1), float(timesync))
        # Missing pairs (e.g. an unknown address) come out as NaN.
        nan = float("nan")
        get = lambda a, b: pairs.get((a, b), (a, b, nan, nan, nan))
        return AnchorCalRaw(
            initAnchor=next(iter(round_), "MA"),
            anchor1=get("MA", "A1"),
            anchor2=get("MA", "A2"),
            anchor3=get("MA", "A3"),
        )

    def to_tracker_report(self, superframe, wearable, anchors, imu, battery) -> TrackerReport:
        ax, az, gy, mx, my, mz = imu
        nan = float("nan")  # axes the packet doesn't send
        return TrackerReport(
            # superframe=superframe,
            wearableName=f"0x{wearable:04X}",
            # Tround1 == MISSED_REPLY (0xFFFFFFFF) means this anchor's R1 was missed.
            anchors=tuple(
                AnchorMessage(self.name(addr), float(tround1), float(treply1), float(timesync))
                for addr, tround1, treply1, timesync in anchors
            ),
            imu=(float(ax), float(az), float(gy)),
            mag=(float(mx), float(my), float(mz)),
            battery=battery,  # 0xFF = unknown
        )
