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

import dataclasses
import json
from pathlib import Path
from typing import Iterable, Iterator, Protocol

from tractor.types import AnchorCalRaw, AnchorMessage, TrackerReport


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
    # TODO: Fix after talking to chase
    def __init__(self, port: str, baudrate: int = 115200):
        """
        Args:
            port: Serial port name, e.g. "COM5" on Windows or "/dev/ttyACM0"
                on Linux. Check Device Manager / ``ls /dev/tty*`` with the
                master anchor plugged in.
            baudrate: Serial speed. For a true USB CDC-ACM device this is
                usually ignored (USB runs at full speed regardless), but some
                USB-serial bridges do use it.
        """
        self.port = port
        self.baudrate = baudrate
    
    # some implementation of pyserial


# ---------------------------------------------------------------------------
# Record / replay: save every hardware session so it can be re-run offline
# with different noise values, biases or use_imu.
# ---------------------------------------------------------------------------

def save_records(records: Iterable[TrackerReport], path: str | Path) -> Iterator[TrackerReport]:
    """Write each record to ``path`` as one JSON line while passing it through.

    Wrap a live stream so it is logged as it is used::

        for est in tracker.run(save_records(usb.range_records(), "logs/run1.jsonl")):
            ...

    Each line is flushed, so a crash or Ctrl+C keeps everything up to that point.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(dataclasses.asdict(record)) + "\n")
            f.flush()
            yield record


def _report_from_dict(d: dict) -> TrackerReport:
    return TrackerReport(
        superframe=d["superframe"],
        wearableName=d["wearableName"],
        anchors=tuple(AnchorMessage(**a) for a in d["anchors"]),  # type: ignore[arg-type]
        accel=tuple(d["accel"]),  # type: ignore[arg-type]
        gyro=tuple(d["gyro"]),  # type: ignore[arg-type]
        mag=tuple(d["mag"]),  # type: ignore[arg-type]
        battery=d["battery"],
    )


class LogSource:
    """A DataSource that replays a JSONL file written by ``save_records``."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def range_records(self) -> Iterator[TrackerReport]:
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield _report_from_dict(json.loads(line))

    def cal_samples(self) -> Iterator[AnchorCalRaw]:
        return iter(())  # tracking logs only

