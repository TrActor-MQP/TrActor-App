"""Errors raised by the TrActor desktop app.

Everything derives from TractorError, so the UI can catch that one class to
report any failure the app knows about. Below it there are two families:

    TractorError
    ├── SourceError                 the USB data stream failed (tractor.sources)
    │   ├── DeviceNotFound          no master anchor plugged in
    │   ├── MultipleDevicesFound    more than one master anchor plugged in
    │   ├── PortOpenError           the COM port exists but can't be opened
    │   ├── DeviceDisconnected      the port went away mid-session
    │   ├── NoDataError             port open, but no valid frames arrive  (also a TimeoutError)
    │   ├── NoAckError              a command was never ACKed               (also a TimeoutError)
    │   ├── CommandRefused          the master anchor ACKed with an error result
    │   ├── AnchorsNotReady         no valid ANCHORS READY in time          (also a TimeoutError)
    │   ├── ProtocolError           a frame or payload is malformed         (also a ValueError)
    │   │   └── ProtocolVersionMismatch  firmware speaks another protocol version
    │   └── MasterAnchorError       the master anchor sent an ERROR frame
    └── CalibrationError            the calibration process failed (not raised yet, see below)

Where it helps, an error keeps the details as attributes (port name, command
type, timeout...) so callers can react without parsing the message. Each
message says what went wrong and, where there is one, what the user can do.

Classes that also derive from TimeoutError / ValueError do so on purpose:
code that already catches those built-ins keeps working.

Calibration doesn't raise for a bad survey: ``calibrate`` returns a
CalibrationResult with ``finished=False`` and the ``reasons``.
``calibrate_from_source`` raises a plain RuntimeError when the survey is
stopped; CalibrationError is reserved for that kind of failure but nothing
raises it yet.
"""

from __future__ import annotations


def _hex(ftype: int) -> str:
    return f"0x{ftype:02X}"


class TractorError(Exception):
    """Base class for every error the app raises on purpose."""


# ----------------------------------------------------------------------
# Data source (USB) errors
# ----------------------------------------------------------------------
class SourceError(TractorError):
    """Base class: the data stream ended for a reason other than a normal stop."""


class DeviceNotFound(SourceError):
    """No master anchor is plugged in (nothing with its USB VID:PID was found)."""

    def __init__(self, vid: int, pid: int):
        self.vid, self.pid = vid, pid
        super().__init__(
            f"No master anchor found (looking for USB {vid:04X}:{pid:04X}). "
            f"Check the USB-C cable and that the master anchor is powered on.")


class MultipleDevicesFound(SourceError):
    """More than one master anchor is plugged in, so it isn't clear which to use."""

    def __init__(self, ports: list[str]):
        self.ports = list(ports)
        super().__init__(
            f"Found {len(ports)} master anchors ({', '.join(ports)}). "
            f"Unplug all but one, or pass the port name explicitly.")


class PortOpenError(SourceError):
    """The COM port exists but couldn't be opened (in use, no permission, vanished)."""

    def __init__(self, port: str, reason: object = ""):
        self.port, self.reason = port, str(reason)
        super().__init__(
            f"Could not open {port}: {reason}. Close any other program using the port "
            f"(serial monitor, another TrActor window) and try again.")


class DeviceDisconnected(SourceError):
    """The master anchor went away (cable unplugged, port lost)."""

    def __init__(self, port: str, reason: object = ""):
        self.port, self.reason = port, str(reason)
        detail = f": {reason}" if reason else ""
        super().__init__(f"Lost connection to the master anchor on {port}{detail}. "
                         f"Check the USB-C cable, then reconnect.")


class NoDataError(SourceError, TimeoutError):
    """The port is open but no valid frames arrived within the idle timeout."""

    def __init__(self, idle_timeout: float, bad_frames: int = 0):
        self.idle_timeout, self.bad_frames = idle_timeout, bad_frames
        msg = f"No data from the master anchor for {idle_timeout:.1f} s"
        if bad_frames:
            # Lots of bad frames and no good ones points at a link or protocol problem,
            # not a quiet device.
            msg += f" ({bad_frames} corrupt frames dropped so far)"
        super().__init__(msg + ".")


class NoAckError(SourceError, TimeoutError):
    """The master anchor never acknowledged a command, even after resending it."""

    def __init__(self, command: int, tries: int, ack_timeout: float):
        self.command, self.tries, self.ack_timeout = command, tries, ack_timeout
        super().__init__(
            f"Master anchor did not acknowledge command {_hex(command)} after {tries} tries "
            f"({ack_timeout * 1000:.0f} ms apart).")


class CommandRefused(SourceError):
    """The master anchor ACKed a command with a non-zero result: it refused it."""

    def __init__(self, command: int, result: int, meaning: str = "unknown"):
        self.command, self.result, self.meaning = command, result, meaning
        super().__init__(
            f"Master anchor refused command {_hex(command)}: result {result} ({meaning}).")


class AnchorsNotReady(SourceError, TimeoutError):
    """No valid ANCHORS READY arrived in time, so the anchors' addresses aren't known."""

    def __init__(self, timeout: float, have: list[str], problem: str | None = None):
        self.timeout, self.have, self.problem = timeout, list(have), problem
        msg = (f"Anchors not ready after {timeout:.1f} s "
               f"(known: {', '.join(have) if have else 'none'}).")
        if problem:
            msg += f" Last ANCHORS READY was rejected: {problem}"
        else:
            msg += " Check that all four anchors are powered on."
        super().__init__(msg)


class ProtocolError(SourceError, ValueError):
    """A frame or payload doesn't match the USB protocol (bad CRC, wrong length...).

    These are normally counted in UsbSource.badFrames and skipped, not fatal.
    """


class ProtocolVersionMismatch(ProtocolError):
    """The firmware speaks a different USB protocol version than this app."""

    def __init__(self, got: int, expected: int):
        self.got, self.expected = got, expected
        super().__init__(
            f"Firmware speaks USB protocol version {got}, this app speaks {expected}. "
            f"Update the app or the master anchor firmware so they match.")


class MasterAnchorError(SourceError):
    """The master anchor reported an ERROR frame (code + optional text)."""

    def __init__(self, code: int | None, meaning: str = "unknown", text: str = ""):
        self.code, self.meaning, self.text = code, meaning, text
        if code is None:
            msg = "Master anchor reported an error with no code"
        else:
            msg = f"Master anchor error {code} ({meaning})"
        super().__init__(msg + (f": {text}" if text else ""))


# ----------------------------------------------------------------------
# Calibration errors
# ----------------------------------------------------------------------
class CalibrationError(TractorError):
    """Base class: the calibration process failed for a reason other than a normal stop.

    Not raised anywhere yet (see the module docstring).
    """
