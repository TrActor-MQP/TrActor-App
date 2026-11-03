# Author: Delia Jasper
# Updated: 2026-11-03

"""Where raw data comes from: one interface, several plug-ins.

All hardware data reaches the desktop app over USB-C from the master anchor.
The calibration and tracking code never talk to USB directly. They ask a
``DataSource`` for survey samples or range records, so the same code runs on:

    * ``UsbSource``    - the real master anchor (stub until the USB message
                         byte layouts are fixed in TRA-CB-05),
    * ``ListSource``   - data already in memory, e.g. from tractor.sim,
    * ``ReplaySource`` - a log saved from an earlier session (JSON lines), so
                         a rehearsal can be re-run through new filter settings.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator, Protocol

from tractor.types import RangeEntry, RangeRecord, SurveySample


class DataSource(Protocol):
    """Anything that can supply raw survey samples and range records."""

    def survey_samples(self) -> Iterator[SurveySample]:
        """Raw anchor-to-anchor exchanges from one calibration survey."""
        ...

    def range_records(self) -> Iterator[RangeRecord]:
        """Raw tracking records, one per wearable per superframe, in time order."""
        ...


class ListSource:
    """A DataSource backed by lists already in memory (simulator output, tests)."""

    def __init__(self, survey: Iterable[SurveySample] = (), records: Iterable[RangeRecord] = ()):
        self._survey = list(survey)
        self._records = list(records)

    def survey_samples(self) -> Iterator[SurveySample]:
        return iter(self._survey)

    def range_records(self) -> Iterator[RangeRecord]:
        return iter(self._records)


class UsbSource:
    """The real master anchor over USB-C (CDC-ACM serial, COBS framing).

    Not implemented yet. TRA-CB-05 > "USB-C messages" lists the fields of
    SURVEY RAW (0x82) and RANGE RECORD (0x84) but not their byte sizes or
    order. Once those are fixed this class will:
        1. open the serial port (pyserial),
        2. split the stream on 0x00 bytes and COBS-decode each frame,
        3. check the CRC-16/CCITT,
        4. parse 0x82 into SurveySamples and 0x84 into RangeRecords,
           mapping the u16 anchor addresses to "MA", "A1", "A2", "A3".
    """

    def __init__(self, port: str, baudrate: int = 115200):
        self.port = port
        self.baudrate = baudrate

    def survey_samples(self) -> Iterator[SurveySample]:
        raise NotImplementedError("USB message layouts for SURVEY RAW (0x82) are not defined yet")

    def range_records(self) -> Iterator[RangeRecord]:
        raise NotImplementedError("USB message layouts for RANGE RECORD (0x84) are not defined yet")


# ---------------------------------------------------------------------------
# Saved logs (JSON lines: one record per line, with a "type" tag)
# ---------------------------------------------------------------------------


def write_log(path: str | Path, survey: Iterable[SurveySample] = (), records: Iterable[RangeRecord] = ()) -> None:
    """Save raw data to a JSON-lines log file that ReplaySource can read back."""
    with open(path, "w", encoding="utf-8") as f:
        for s in survey:
            f.write(json.dumps({"type": "survey", **asdict(s)}) + "\n")
        for r in records:
            f.write(json.dumps({"type": "range", **asdict(r)}) + "\n")


class ReplaySource:
    """A DataSource that replays a log written by ``write_log``."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _lines(self, kind: str) -> Iterator[dict]:
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row.pop("type") == kind:
                        yield row

    def survey_samples(self) -> Iterator[SurveySample]:
        for row in self._lines("survey"):
            yield SurveySample(**row)

    def range_records(self) -> Iterator[RangeRecord]:
        for row in self._lines("range"):
            entries = tuple(RangeEntry(**e) for e in row["entries"])
            imu = tuple(row["imu_raw"]) if row.get("imu_raw") is not None else None
            yield RangeRecord(row["superframe"], row["wearable"], entries, imu)
