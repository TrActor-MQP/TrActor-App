# Author: Delia Jasper
# Updated: 2026-12-20

"""Where raw data comes from: the master anchor over USB-C.

All hardware data reaches the desktop app over USB-C from the master anchor.
The calibration and tracking code never talk to USB directly. They ask a
``DataSource`` for a Survey or for TrackerReports, so anything that
implements that interface (today only ``UsbSource``; tests use UsbSource on
a fake serial port, tests/usb_fakes.py) can feed them.

``UsbSource`` - the real master anchor. Message layouts follow the PACKETS
sheet ("Server (USB-C)" tab, rev 09) as recorded in
tests/fixtures/usb_samples.json. Per that fixture these layouts are still
PROPOSED, not yet sent by the firmware: re-check them when it is.

Wire format (both directions):
    COBS( type u8 | payload length u16 LE | payload | CRC-16/CCITT-FALSE u16 LE ) 0x00
The CRC covers type + length + payload (binascii.crc_hqx(buf, 0xFFFF)).
All multi-byte fields are little-endian.
"""

from __future__ import annotations
import itertools
import math
import threading
import time
from typing import Iterator, Protocol
import serial
from cobs import cobs

from tractor.constants import (ACCEL_LSB_PER_G, ANCHOR_IDS, GRAVITY_MPS2, GYRO_LSB_PER_DPS,
                               Anchor, wearable_name)
from tractor.exceptions import (AnchorsNotReady, CommandRefused, DeviceDisconnected,
                                DeviceNotFound, MasterAnchorError, MultipleDevicesFound,
                                NoAckError, NoDataError, PortOpenError, ProtocolError,
                                ProtocolVersionMismatch)
from tractor.types import (AnchorMessage, CalMessage, CalReport, Survey, SurveySummary,
                           TrackerReport)

import binascii, struct
from serial.tools import list_ports


class DataSource(Protocol):
    """Anything that can supply a calibration Survey or a stream of TrackerReports.

    A typing Protocol (structural interface): it is never instantiated.
    calibrate_from_source and the tracker accept anything with these methods.
    Implemented by UsbSource.
    """

    def run_survey(self) -> Survey | None:
        """Run ONE calibration survey and return all of it at once.

        Calibration needs the whole survey before it can do anything, so this
        returns a single Survey (every CalReport plus a SurveySummary of how
        complete it was) rather than an iterator. Returns None if the survey
        was stopped on purpose.
        """
        ...

    def range_records(self) -> Iterator[TrackerReport]:
        """Raw tracking records, one per wearable per superframe, in time order.

        For a live source this never ends on its own (it yields records as
        they arrive). Records from different wearables can be interleaved.
        """
        ...

class UsbSource:
    """The master anchor on a USB-C serial port (CDC-ACM): frames in, data types out.

    Layers, bottom up:
        read_frames / send / send_with_ack   COBS framing, CRC, ACK + resend
        parse_*                              one payload -> plain tuples
        to_*                                 plain tuples -> types.py objects
        wait_for_anchors / run_survey / range_records   the DataSource interface

    Bad frames (COBS, CRC or length errors, malformed payloads) are counted in
    ``badFrames`` and skipped, never raised, so one corrupt frame can't stop a
    rehearsal. ERROR frames from the master anchor are printed.

    Typical use::

        with UsbSource(UsbSource.find_port(), 115200) as usb:   # baud is ignored
            usb.wait_for_anchors()
            survey = usb.run_survey()
            for report in usb.range_records():
                ...
    """

    # Struct layouts (all little-endian). Sizes in the comments are payload bytes.
    HDR = struct.Struct("<BH")          # frame header: type (u8), payload length (u16)
    CRC = struct.Struct("<H")           # CRC-16/CCITT-FALSE (u16)
    SURVEY_RAW_STRUCT = struct.Struct("<HB" + "HIIh" * 3)     # 39 bytes
    # RANGE RECORD 0x84: head 4 + 4 anchors x 12 + IMU/mag/battery 13 = 65 bytes.
    # Anchors come in firmware order A1, A2, A3, MA.
    RANGE_RECORD_STRUCT = struct.Struct("<HH" + "HIIh" * 4 + "6hB")
    RANGE_HEAD = struct.Struct("<HH")    # superframe (u16), wearable address (u16)
    IMU = struct.Struct("<6hB")          # accelX, accelZ, gyroY (raw LSB), magX, magY, magZ (mG) (i16), battery (u8)
    # WEARABLE FOUND 0x83: device ID (u64), assigned address (u16), battery (u8), firmware (u8), rejoin (u8)
    WEARABLE_FOUND_STRUCT = struct.Struct("<QHBBB")
    ANCHOR = struct.Struct("<HIIh")   # 12 bytes: address, Tround1, Treply1, Timesync
    # SURVEY RAW 0x82: 3 + 3×12 = 39 bytes
    SURVEY_HEAD = struct.Struct("<HB")   # initiator address (u16), sequence number (u8)
    READY_HEAD = struct.Struct("<BB")   # protocol version (u8), anchor count (u8)
    READY_ENTRY = struct.Struct("<H8sBB")  # address (u16), device ID (8 bytes), battery (u8), firmware (u8)
    # Order the anchors are listed in ANCHORS READY (firmware tractor_anchor_order).
    READY_ORDER = (Anchor.A1, Anchor.A2, Anchor.A3, Anchor.MA)
    PROTOCOL_VERSION = 1                    # first byte of ANCHORS READY; refuse anything else
    # USB IDs of the master-anchor app (tractor-common tools/usb_link.py), for find_port().
    USB_VID = 0x2FE3
    USB_PID = 0x0100
    ACK_STRUCT = struct.Struct("<BB")      # ACK 0x80: acked message type (u8), result (u8), 0 = OK
    SURVEY_DONE_STRUCT = struct.Struct("<HHB")  # SURVEY DONE 0x88: expected (u16), sent (u16), N per initiator (u8)
    ACK_RESULTS = {0: "OK", 1: "unknown type", 2: "bad payload length",
                   3: "not allowed in current phase", 4: "address not found"}
    # Exchanges per initiator (firmware CONFIG_TRACTOR_CAL_SURVEY_N). Only used
    # when SURVEY DONE is lost; otherwise SURVEY DONE says what N was.
    DEFAULT_SURVEY_N = 20

    # Message types (0x0_: laptop -> master anchor, 0x8_: master anchor -> laptop)
    START_CALIBRATION = 0x01
    ACK = 0x80
    ANCHORS_READY = 0x81
    SURVEY_RAW = 0x82
    WEARABLE_FOUND = 0x83
    RANGE_RECORD = 0x84
    SURVEY_DONE = 0x88
    ERROR = 0x8F

    # ERROR codes (first payload byte)
    ERR_SURVEY_GAP = 3   # one survey exchange failed after every retry; no SURVEY RAW for it
    ERROR_CODES = {1: "radio reset", 2: "anchor lost", 3: "survey gap", 4: "bad USB frames",
                   5: "USB RX overflow", 6: "wearable lost", 7: "unknown type received"}

    def __init__(self, portName: str, baudrate: int):
        self.portName = portName
        self.baudrate = baudrate  # USB CDC-ACM ignores the baud rate; any value works
        self.ser = serial.Serial()
        self._buf = bytearray()
        self._stop = threading.Event()
        # Anchors the master anchor reports as joined: address -> "MA"/"A1"/..., filled by
        # ANCHORS READY. Names themselves come from the Anchor enum (see name()).
        self.anchorNames: dict[int, str] = {}
        # Wearable address -> 64-bit device ID (hex), filled by WEARABLE FOUND. Addresses are
        # handed out in join order and change between sessions; the device ID never does.
        self.wearableIds: dict[int, str] = {}
        self.badFrames = 0
        # Why the last ANCHORS READY was rejected (None if it wasn't), so a timeout
        # waiting for the anchors can say what was actually wrong.
        self.readyProblem: str | None = None

    @classmethod
    def find_port(cls) -> str:
        """COM port of the connected master anchor, found by its USB IDs.

        Raises DeviceNotFound if none is plugged in, MultipleDevicesFound if more than one.
        """
        ports = [p.device for p in list_ports.comports()
                 if (p.vid, p.pid) == (cls.USB_VID, cls.USB_PID)]
        if not ports:
            raise DeviceNotFound(cls.USB_VID, cls.USB_PID)
        if len(ports) > 1:
            raise MultipleDevicesFound(ports)
        return ports[0]

    def openPort(self):
        """Open the port. Raises PortOpenError if it is busy, missing or not allowed."""
        self.ser.port = self.portName
        self.ser.baudrate = self.baudrate
        self.ser.timeout = 0.5  # seconds, for read() to return if no data
        self.ser.dtr = True  # the master anchor keeps the link open while DTR is held
        self._stop.clear()
        try:
            self.ser.open()
        except (serial.SerialException, OSError) as e:
            raise PortOpenError(self.portName, e) from e

    def closePort(self):
        """Safe to call twice, and safe to call after the cable is already gone."""
        try:
            if self.ser.is_open:
                self.ser.close()
        except (serial.SerialException, OSError):
            pass                         # the port is already dead; nothing left to close
        self._buf.clear()
        self.anchorNames.clear()         # after a reconnect, wait for ANCHORS READY again
        self.wearableIds.clear()

    def stop(self):
        """Ask any running stream to end cleanly. Safe to call from another thread (e.g. the UI)."""
        self._stop.set()
    
    def __enter__(self):
        self.openPort()
        return self

    def __exit__(self, *exc):
        self.closePort()

    # ------------------------------------------------------------------
    # RECEIVING RAW DATA
    # ------------------------------------------------------------------
    def parse_frame(self, raw: bytes):
        """One COBS-encoded frame (the bytes between two 0x00s) -> (type, payload).

        Raises ProtocolError on a short frame, a length mismatch or a bad CRC,
        and cobs.DecodeError on broken COBS; read_frames counts both as bad frames.
        """
        f = cobs.decode(raw)
        if len(f) < self.HDR.size + self.CRC.size:
            raise ProtocolError(f"short frame ({len(f)} bytes)")
        ftype, length = self.HDR.unpack_from(f, 0) # first 3 bytes
        if len(f) != 3 + length + 2:
            raise ProtocolError(f"bad length: header says {length} payload bytes, "
                                f"frame has {len(f) - 5}")
        (crc,) = struct.unpack_from("<H", f, len(f) - 2) # last 2 bytes
        if binascii.crc_hqx(f[:-2], 0xFFFF) != crc:
            raise ProtocolError("bad CRC")
        return ftype, f[3:-2] # just the payload

    # ------------------------------------------------------------------
    # SENDING FRAMES
    # ------------------------------------------------------------------

    def build_frame(self, ftype: int, payload: bytes = b"") -> bytes:
        """(type, payload) -> wire bytes: header + payload + CRC, COBS-encoded, 0x00 terminated."""
        f = self.HDR.pack(ftype, len(payload)) + payload
        f += self.CRC.pack(binascii.crc_hqx(f, 0xFFFF))
        return cobs.encode(f) + b"\x00"

    def send(self, ftype: int, payload: bytes = b""):
        """Write one frame. Raises DeviceDisconnected if the port is gone."""
        try:
            self.ser.write(self.build_frame(ftype, payload))
        except (serial.SerialException, OSError) as e:
            self.closePort()
            raise DeviceDisconnected(self.portName, e) from e

    def send_with_ack(self, ftype: int, payload: bytes = b"", tries: int = 3,
                      ack_timeout: float = 0.25,
                      implicit_acks: tuple[int, ...] = ()) -> list[tuple[int, bytes]]:
        """Send a command and resend it every `ack_timeout` s until it is ACKed.

        The master anchor ACKs every laptop -> MA command with (acked type,
        result).
        HARDWARE CHECK: a resend after a lost ACK reaches the master anchor
        twice; confirm the firmware ignores a repeated command.

        A frame whose type is in `implicit_acks` also counts as an ACK: it means
        the master already acted on the command and only the ACK itself was lost.
        That frame is returned (in a list) so the caller can still process it.
        Other frames that arrive while waiting are dropped.

        Returns [] on a plain ACK, or if stop() is called while waiting.
        Raises NoAckError after `tries` sends with no ACK, and CommandRefused at
        once if the master ACKs with a non-zero result (it refused the command).
        """
        for _attempt in range(tries):
            self.send(ftype, payload)
            for rtype, rpayload in self.read_frames(deadline=time.monotonic() + ack_timeout):
                if rtype == self.ACK and self._acks(rpayload, ftype):
                    result = rpayload[1]
                    if result != 0:
                        raise CommandRefused(ftype, result,
                                             self.ACK_RESULTS.get(result, "unknown"))
                    return []
                if rtype in implicit_acks:
                    return [(rtype, rpayload)]
                if rtype == self.ERROR:
                    self.report_error(rpayload)
            if self._stop.is_set():
                return []
        raise NoAckError(ftype, tries, ack_timeout)

    @classmethod
    def _acks(cls, ackPayload: bytes, ftype: int) -> bool:
        """Whether an ACK payload (acked type u8, result u8) is for command `ftype`."""
        if len(ackPayload) != cls.ACK_STRUCT.size:
            return False
        ackedType, _result = cls.ACK_STRUCT.unpack(ackPayload)
        return ackedType == ftype


    def read_frames(self, deadline: float | None = None,
                    idle_timeout: float | None = None) -> Iterator[tuple[int, bytes]]:
        """Yield (type, payload) for every good frame.

        Ends normally when stop() is called or when `deadline` (a time.monotonic()
        value) passes. Raises DeviceDisconnected if the port dies, and NoDataError
        if no good frame arrives for `idle_timeout` seconds.

        Bad frames are counted in self.badFrames and skipped. ANCHORS READY is
        handled here so the address -> name map is always up to date.
        """
        lastFrame = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                return
            if idle_timeout is not None and now - lastFrame > idle_timeout:
                raise NoDataError(idle_timeout, self.badFrames)

            # Read whatever is waiting, or wait up to `timeout` for 1 byte.
            # On Windows an unplug either raises here, or read() just keeps
            # returning b"" (then the idle timeout above catches it).
            try:
                self._buf += self.ser.read(self.ser.in_waiting or 1)
            except (serial.SerialException, OSError) as e:
                self.closePort()
                raise DeviceDisconnected(self.portName, e) from e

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
                lastFrame = time.monotonic()  # only valid frames count as "data"
                if ftype == self.ANCHORS_READY:
                    self.parse_anchors_ready(payload)
                elif ftype == self.WEARABLE_FOUND:
                    self.parse_wearable_found(payload)
                yield ftype, payload

    # ------------------------------------------------------------------
    # PAYLOAD PARSING
    # ------------------------------------------------------------------
    def parse_survey(self, p: bytes):
        """SURVEY RAW payload -> (initiator address, seq, 3 responder tuples).

        ``seq`` is the initiator's own radio sequence number (it starts anywhere
        and goes up by 2 per exchange), NOT a round number: it can't be used to
        match frames from different initiators. Raises ProtocolError (a
        ValueError) on a bad length.
        """
        if len(p) != self.SURVEY_RAW_STRUCT.size:
            raise ProtocolError(f"SURVEY RAW payload is {len(p)} bytes, "
                                f"expected {self.SURVEY_RAW_STRUCT.size}")
        initiator, seq = self.SURVEY_HEAD.unpack_from(p, 0)
        responders = list(self.ANCHOR.iter_unpack(p[3:39]))   # 3 tuples
        return initiator, seq, responders

    def parse_range(self, p: bytes):
        """RANGE RECORD payload -> (superframe, wearable address, 4 anchor tuples, IMU, battery).

        Anchor tuples are (address, tround1, treply1, timesync) in firmware
        order A1, A2, A3, MA. IMU is the raw (accelX, accelZ, gyroY, magX,
        magY, magZ) counts. Raises ProtocolError (a ValueError) on a bad length.
        """
        if len(p) != self.RANGE_RECORD_STRUCT.size:
            raise ProtocolError(f"RANGE RECORD payload is {len(p)} bytes, "
                                f"expected {self.RANGE_RECORD_STRUCT.size}")
        superframe, wearable = self.RANGE_HEAD.unpack_from(p, 0)
        anchors = list(self.ANCHOR.iter_unpack(p[4:52]))      # 4 tuples: A1, A2, A3, MA
        ax, az, gy, mx, my, mz, battery = self.IMU.unpack_from(p, 52)
        return superframe, wearable, anchors, (ax, az, gy, mx, my, mz), battery

    def parse_anchors_ready(self, p: bytes) -> bool:
        """Fill self.anchorNames from an ANCHORS READY payload.

        Returns False (and counts a bad frame) if the payload is malformed, or
        doesn't list exactly the 4 anchors at the addresses in the Anchor enum,
        in READY_ORDER; the old map is kept. The reason is kept in
        self.readyProblem, so AnchorsNotReady can report it.
        """
        try:
            version, count = self.READY_HEAD.unpack_from(p, 0)
            if version != self.PROTOCOL_VERSION:
                return self._reject_ready(
                    str(ProtocolVersionMismatch(version, self.PROTOCOL_VERSION)))
            end = self.READY_HEAD.size + count * self.READY_ENTRY.size
            if count != len(self.READY_ORDER) or len(p) < end:
                return self._reject_ready(
                    f"lists {count} anchors in {len(p)} bytes, expected "
                    f"{len(self.READY_ORDER)} anchors", quiet=True)
            entries = self.READY_ENTRY.iter_unpack(p[self.READY_HEAD.size:end])
            addresses = [address for address, _devId, _battery, _fw in entries]
        except struct.error:
            return self._reject_ready(f"malformed payload ({len(p)} bytes)", quiet=True)
        if addresses != [int(a) for a in self.READY_ORDER]:
            # The firmware's fixed addresses changed: update the Anchor enum to match.
            got = ", ".join(f"0x{a:04X}" for a in addresses)
            want = ", ".join(f"{a.name}=0x{a.value:04X}" for a in self.READY_ORDER)
            return self._reject_ready(f"lists addresses {got}, expected {want}. "
                                      f"Update the Anchor enum in constants.py to match "
                                      f"the firmware.")
        self.anchorNames = {int(a): a.name for a in self.READY_ORDER}
        self.readyProblem = None
        return True

    def _reject_ready(self, problem: str, quiet: bool = False) -> bool:
        """Count a rejected ANCHORS READY, remember why, and (unless quiet) print it."""
        self.badFrames += 1
        self.readyProblem = problem
        if not quiet:
            print(f"ANCHORS READY ignored: {problem}")
        return False

    @property
    def anchors_ready(self) -> bool:
        """True once a valid ANCHORS READY has named all 4 anchors."""
        return len(self.anchorNames) == len(self.READY_ORDER)

    def parse_wearable_found(self, p: bytes) -> bool:
        """Remember a joined wearable's device ID (WEARABLE FOUND). False if malformed."""
        try:
            deviceId, address, _battery, _fw, _rejoin = self.WEARABLE_FOUND_STRUCT.unpack(p)
        except struct.error:
            self.badFrames += 1
            return False
        self.wearableIds[address] = f"{deviceId:016X}"
        return True

    def to_error(self, payload: bytes) -> MasterAnchorError:
        """Turn an ERROR frame's payload (code u8, then optional text) into an exception."""
        if not payload:
            return MasterAnchorError(None)
        code, text = payload[0], payload[1:].decode(errors="replace")
        return MasterAnchorError(code, self.ERROR_CODES.get(code, "unknown"), text)

    def report_error(self, payload: bytes) -> int | None:
        """Print an ERROR frame and return its code (None if the payload is empty)."""
        err = self.to_error(payload)
        print(err)
        return err.code

    @staticmethod
    def name(address: int) -> str:
        """Anchor name for a UWB address ("A1", ...), or the address in hex if it isn't an anchor.

        Comes from the Anchor enum, so it works before ANCHORS READY arrives.
        """
        try:
            return Anchor(address).name
        except ValueError:
            return f"0x{address:04X}"

    # ------------------------------------------------------------------
    # DataSource interface (plain tuples -> data types)
    # ------------------------------------------------------------------
    def wait_for_anchors(self, timeout: float = 5.0) -> None:
        """Block until a valid ANCHORS READY has arrived, or raise after `timeout` s.

        Returns at once if the anchors are already known. Raises AnchorsNotReady
        (a TimeoutError) if none arrives (and DeviceDisconnected if the cable is pulled meanwhile).
        Returns without raising if stop() is called; check anchors_ready after.
        """
        if self.anchors_ready:
            return
        # The master anchor sends ANCHORS READY as its first frame after DTR goes high
        # (openPort sets DTR) and again after every survey, so it can't be missed for long.
        # HARDWARE CHECK: confirm it arrives within `timeout` of opening the port.
        for ftype, payload in self.read_frames(deadline=time.monotonic() + timeout):
            if ftype == self.ERROR:
                self.report_error(payload)
            if self.anchors_ready:
                return
        if not self._stop.is_set():
            raise AnchorsNotReady(timeout, sorted(self.anchorNames.values()),
                                  self.readyProblem)

    def run_survey(self, idle_timeout: float = 2.0, done_wait: float = 0.5) -> Survey | None:
        """Run one anchor survey and return all of it as one Survey.

        The master anchor sends the survey blocked by initiator, not round by
        round: all N of A1's SURVEY RAW frames, then A2's, A3's and MA's, then
        SURVEY DONE. So frames are filed under the anchor that initiated them,
        and the rounds are built only once the survey is over (see
        to_cal_reports).

        Waits for ANCHORS READY first, then sends START CALIBRATION, resending
        every 250 ms up to 3 times until it is ACKed (NoAckError if never,
        CommandRefused if refused). An ERROR 3 (survey gap) is counted, not fatal.

        Ends when SURVEY DONE arrives. If SURVEY DONE is lost but every anchor
        has sent DEFAULT_SURVEY_N frames, it waits `done_wait` s for it, then
        ends anyway. Returns None if stop() is
        called (a half-finished survey is dropped). Raises NoDataError if
        frames stop for `idle_timeout` s before the survey is over.
        """
        self.wait_for_anchors()
        if self._stop.is_set():
            return None
        # A SURVEY RAW before the ACK means the survey already started and only the ACK was lost.
        early = self.send_with_ack(self.START_CALIBRATION, implicit_acks=(self.SURVEY_RAW,))
        if self._stop.is_set():
            return None

        byInit: dict[str, list[CalMessage]] = {name: [] for name in ANCHOR_IDS}
        gaps = 0
        done: tuple[int, int, int] | None = None   # (expected, sent, N) from SURVEY DONE
        # HARDWARE CHECK: idle_timeout should be a few times the real gap between
        # SURVEY RAW frames (about 12 ms, longer when the initiator changes).
        frames = itertools.chain(early, self.read_frames(idle_timeout=idle_timeout))
        allArrived = False
        while (frame := next(frames, None)) is not None:
            ftype, payload = frame
            if ftype == self.SURVEY_RAW:
                try:
                    msg = self.to_cal_message(*self.parse_survey(payload))
                except (ValueError, struct.error):
                    self.badFrames += 1
                    continue
                if msg.initAnchor not in byInit:
                    print(f"SURVEY RAW from unknown initiator {msg.initAnchor}; dropped")
                    self.badFrames += 1
                    continue
                byInit[msg.initAnchor].append(msg)
                if not allArrived and all(len(msgs) >= self.DEFAULT_SURVEY_N
                                          for msgs in byInit.values()):
                    # Everything is here: give SURVEY DONE only a short time, in case it was lost.
                    allArrived = True
                    frames = self.read_frames(deadline=time.monotonic() + done_wait)
            elif ftype == self.SURVEY_DONE:
                try:
                    done = self.SURVEY_DONE_STRUCT.unpack(payload)
                except struct.error:
                    self.badFrames += 1      # still the end of the survey
                break
            elif ftype == self.ERROR:
                if self.report_error(payload) == self.ERR_SURVEY_GAP:
                    gaps += 1
        if self._stop.is_set():
            return None

        if done is not None:
            expected, sent, n = done
        else:
            n = self.DEFAULT_SURVEY_N
            expected = len(ANCHOR_IDS) * n
            sent = sum(len(msgs) for msgs in byInit.values())
        summary = SurveySummary(
            expected=expected,
            sent=sent,
            nPerInitiator=n,
            framesByInitiator={name: len(msgs) for name, msgs in byInit.items()},
            gaps=gaps,
            doneReceived=done is not None,
        )
        return Survey(reports=self.to_cal_reports(byInit, n), summary=summary)

    def range_records(self, idle_timeout: float = 2.0,
                      first_record_timeout: float | None = None) -> Iterator[TrackerReport]:
        """Yield one TrackerReport per RANGE RECORD until stop() is called.

        Until the first RANGE RECORD arrives (no wearable has joined yet, so
        the master anchor may be quiet for a long time) it waits
        `first_record_timeout` s, by default forever. After that, NoDataError
        is raised if no frame at all arrives for `idle_timeout` s (2 s is 20
        missed 100 ms superframes). DeviceDisconnected if unplugged.

        A RANGE RECORD with a bad length is counted in badFrames and skipped.
        """
        frames = self.read_frames(idle_timeout=first_record_timeout)
        armed = False
        while (frame := next(frames, None)) is not None:
            ftype, payload = frame
            if ftype == self.RANGE_RECORD:
                try:
                    report = self.to_tracker_report(*self.parse_range(payload))
                except (ValueError, struct.error):
                    self.badFrames += 1
                    continue
                if not armed:
                    # Wearables are reporting now: silence from here on means trouble.
                    armed = True
                    frames = self.read_frames(idle_timeout=idle_timeout)
                yield report
            elif ftype == self.ERROR:
                self.report_error(payload)

    # ------------------------------------------------------------------
    # Conversions (plain tuples -> data types)
    # ------------------------------------------------------------------

    def to_cal_message(self, initiator: int, seq: int, responders: list) -> CalMessage:
        """Convert one SURVEY RAW frame (any initiator, any 3 responders) into a CalMessage.

        ``responders`` is the list of (address, tround1, treply1, timesync)
        tuples from ``parse_survey``, kept in the order the frame lists them.
        """
        if len(responders) != 3:
            raise ProtocolError(f"expected 3 responders, got {len(responders)}")
        anchor1, anchor2, anchor3 = (
            AnchorMessage(self.name(address), float(tround1), float(treply1), float(timesync))
            for address, tround1, treply1, timesync in responders
        )
        return CalMessage(
            initAnchor=self.name(initiator),
            sequenceNumber=seq,
            anchor1=anchor1,
            anchor2=anchor2,
            anchor3=anchor3,
        )
    
    @staticmethod
    def to_cal_reports(byInit: dict[str, list[CalMessage]], n: int) -> tuple[CalReport, ...]:
        """Group a survey's frames into rounds: round k = the k-th frame of each initiator.

        ``byInit`` maps each initiator to its CalMessages in arrival order
        (which is exchange order). Frames are paired by that position, not by
        sequence number, because each anchor numbers its own frames.

        A round has fewer than 4 messages when an initiator lost an exchange.
        After a gap that initiator's later frames move up one round; that is
        harmless, since each CalMessage names its own initiator and responders
        and calibration only averages per direction. Rounds beyond ``n`` are
        kept if an initiator somehow sent more frames.
        """
        rounds = max([n, *(len(msgs) for msgs in byInit.values())])
        reports = []
        for k in range(rounds):
            calData = tuple(byInit[name][k] for name in ANCHOR_IDS
                            if name in byInit and k < len(byInit[name]))
            if calData:
                reports.append(CalReport(round=k, calData=calData))
        return tuple(reports)

    def to_tracker_report(self, superframe, wearable, anchors, imu, battery) -> TrackerReport:
        """Convert one parsed RANGE RECORD into a TrackerReport.

        IMU readings are converted from raw sensor units to SI: accel
        (2048 LSB/g) to m/s^2, gyro (16.4 LSB/deg/s) to rad/s, and kept in
        packet order as TrackerReport.imu = (accelX, accelY, gyroZ). The packet's
        board-axis names are Accel X, Accel Z, Gyro Y (board Y is up).
        Magnetometer values stay in milligauss.
        """
        ax, az, gy, mx, my, mz = imu
        accel = GRAVITY_MPS2 / ACCEL_LSB_PER_G           # LSB -> m/s^2
        gyro = math.radians(1.0) / GYRO_LSB_PER_DPS      # LSB -> rad/s
        # parse_range always gives exactly 4 entries (A1, A2, A3, MA); unpacking them
        # by name keeps the 4-tuple type TrackerReport.anchors declares.
        # Tround1 == MISSED_REPLY (0xFFFFFFFF) means that anchor's R1 was missed.
        a1, a2, a3, ma = (
            AnchorMessage(self.name(addr), float(tround1), float(treply1), float(timesync))
            for addr, tround1, treply1, timesync in anchors
        )
        return TrackerReport(
            superframe=superframe,
            wearableName=wearable_name(wearable),
            anchors=(a1, a2, a3, ma),
            imu=(ax * accel, az * accel, gy * gyro),
            mag=(float(mx), float(my), float(mz)),
            battery=battery,  # 0xFF = unknown
        )
