"""Shared helpers: replay the firmware team's recorded USB streams into UsbSource.

fixtures/usb_samples.json comes from TrActor-MQP/tractor-common (see
fixtures/README.md). Each scenario's ma_to_laptop_stream is exactly the bytes
the laptop reads from the master anchor.
"""

import json
from pathlib import Path

from tractor.sources import UsbSource

SAMPLES = json.loads((Path(__file__).parent / "fixtures" / "usb_samples.json").read_text())
SCENARIOS = {sc["id"]: sc for sc in SAMPLES["scenarios"]}


def stream(scenario_id: str) -> bytes:
    """Bytes the laptop reads from the master anchor in one scenario."""
    return b"".join(bytes.fromhex(p)
                    for p in SCENARIOS[scenario_id]["ma_to_laptop_stream"]["usb_packets"])


class FakeSerial:
    """Stands in for serial.Serial: plays back bytes, records what is written."""

    def __init__(self, data: bytes, chunk: int = 64):
        self.data = bytearray(data)
        self.chunk = chunk           # hand bytes out in USB-packet-sized pieces
        self.written = bytearray()
        self.is_open = True

    @property
    def in_waiting(self) -> int:
        return min(len(self.data), self.chunk)

    def read(self, n: int = 1) -> bytes:
        out = bytes(self.data[:n])
        del self.data[:n]
        return out

    def write(self, b: bytes) -> int:
        self.written += b
        return len(b)

    def open(self):
        """UsbSource.openPort sets port / baudrate / timeout / dtr, then calls this."""
        self.is_open = True

    def close(self):
        self.is_open = False


def source_for(data: bytes) -> UsbSource:
    """A UsbSource whose serial port plays back ``data`` (see FakeSerial)."""
    src = UsbSource("FAKE", 115200)
    src.ser = FakeSerial(data)
    return src


# The connect scenario is ANCHORS READY, which the app waits for before surveying.
CONNECT = stream("connect")
