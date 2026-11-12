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

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator, Protocol

from tractor.types import RangeEntry, RangeRecord, CalSample


class DataSource(Protocol):
    """Anything that can supply raw calibration survey samples or range records.

    Interface used to define all types of DataSources. Not used directly. Implemented
    by UsbSource, the main source of measurement data.
    """

    def cal_samples(self) -> Iterator[CalSample]:
        """Raw anchor-to-anchor exchanges from one calibration survey.

        Should yield every CalSample of ONE survey, then stop, so the
        caller can collect them all with ``list(...)`` and calibrate.
        """
        ...

    def range_records(self) -> Iterator[RangeRecord]:
        """Raw tracking records, one per wearable per superframe, in time order.

        For a live source this never ends on its own (it yields records as
        they arrive). Records from different wearables can be interleaved.
        """
        ...

# This part talks to the firmware, likely individual methods for handling each packet type,
# saving each entry into a log of either calibration samples or range records.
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

    def cal_samples(self) -> Iterator[CalSample]:
        """Not implemented yet: always raises NotImplementedError."""
        raise NotImplementedError("USB message layouts for SURVEY RAW (0x82) are not defined yet")

    def range_records(self) -> Iterator[RangeRecord]:
        """Not implemented yet: always raises NotImplementedError."""
        raise NotImplementedError("USB message layouts for RANGE RECORD (0x84) are not defined yet")

