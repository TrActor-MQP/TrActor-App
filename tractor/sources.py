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

Typical use::

    source = ReplaySource("rehearsal_2026-11-03.jsonl")   # or UsbSource("COM5")
    result = calibrate_from_source(source, config)
    tracker = Tracker(result.layout, config)
    for estimate in tracker.run(source.range_records()):
        ...

Recommendation for real-hardware testing: once UsbSource works, write every
session to a log with ``write_log`` as well. Then any odd behavior seen on the
day can be replayed and debugged at a desk with ReplaySource, with exactly
the same raw numbers.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator, Protocol

from tractor.types import RangeEntry, RangeRecord, CalSample


class DataSource(Protocol):
    """Anything that can supply raw calibration survey samples or range records.

    This is a ``Protocol`` (structural typing): a class doesn't have to
    inherit from DataSource, it only needs these two methods with these
    signatures. ListSource, UsbSource and ReplaySource all follow it.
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

# Just for testing and sims
class ListSource:
    """A DataSource backed by lists already in memory (simulator output, tests).

    Example::

        sim = StageSim(default_stage_anchors(), seed=1)
        source = ListSource(survey=sim.survey(20))
    """

    def __init__(self, survey: Iterable[CalSample] = (), records: Iterable[RangeRecord] = ()):
        """
        Args:
            survey: Survey samples to hand out from cal_samples().
            records: Range records to hand out from range_records().
        """
        # Copied into lists so the data can be iterated more than once.
        self._survey = list(survey)
        self._records = list(records)

    def cal_samples(self) -> Iterator[CalSample]:
        """Yield the stored survey samples, in the order they were given."""
        return iter(self._survey)

    def range_records(self) -> Iterator[RangeRecord]:
        """Yield the stored range records, in the order they were given."""
        return iter(self._records)

# This part talks to the firmware, likely individual methods for handling each packet type,
# saving each entry into a log of either calibration samples or range records.
class UsbSource:
    """The real master anchor over USB-C (CDC-ACM serial, COBS framing).

    Not implemented yet. TRA-CB-05 > "USB-C messages" lists the fields of
    SURVEY RAW (0x82) and RANGE RECORD (0x84) but not their byte sizes or
    order. Once those are fixed this class will:
        1. open the serial port (pyserial),
        2. split the stream on 0x00 bytes and COBS-decode each frame,
        3. check the CRC-16/CCITT,
        4. parse 0x82 into CalSamples and 0x84 into RangeRecords,
           mapping the u16 anchor addresses to "MA", "A1", "A2", "A3".

    HARDWARE CHECK (when writing the parser):
        * byte order (endianness) of every multi-byte field; the DW3000 and
          most MCUs are little-endian, but check the firmware,
        * Timesync is SIGNED 16-bit (two's complement): read it as int16,
          not uint16, or every negative offset becomes ~65000,
        * Tround1 / Treply1 are unsigned 32-bit,
        * missed replies: Tround1 == 0xFFFFFFFF (constants.MISSED_REPLY),
        * the 0x84 RANGE RECORD's superframe is the one the ranging
          happened in,
        * which u16 address belongs to which anchor ID (MA, A1, A2, A3).
        A good test: log a few seconds of real traffic, hand-decode one
        frame, and turn it into a unit test for the parser.
    """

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


# ---------------------------------------------------------------------------
# Saved logs (JSON lines: one record per line, with a "type" tag)
# ---------------------------------------------------------------------------


def write_log(path: str | Path, survey: Iterable[CalSample] = (), records: Iterable[RangeRecord] = ()) -> None:
    """Save raw data to a JSON-lines log file that ReplaySource can read back.

    Each line is one JSON object with a "type" tag, for example:
        {"type": "survey", "initiator": "MA", "responder": "A1", "seq": 1,
         "tround1": ..., "treply1": ..., "timesync": ...}
        {"type": "range", "superframe": 42, "wearable": 1,
         "entries": [{"anchor": "A1", "tround1": ..., ...}, ...], "imu_raw": null}

    Args:
        path: File to write. An existing file is OVERWRITTEN (mode "w").
        survey: Survey samples to save (written first).
        records: Range records to save (written after the survey).

    Only RAW data is saved (no distances, no estimates), so a replay goes
    through the full twr -> calibration / tracking path with whatever config
    is current at replay time.
    """
    with open(path, "w", encoding="utf-8") as f:
        # asdict turns the dataclass (and nested RangeEntry tuples) into plain
        # dicts/lists that json can write.
        for s in survey:
            f.write(json.dumps({"type": "survey", **asdict(s)}) + "\n")
        for r in records:
            f.write(json.dumps({"type": "range", **asdict(r)}) + "\n")


class ReplaySource:
    """A DataSource that replays a log written by ``write_log``.

    Records are replayed as fast as the caller asks for them, not in real
    time. The tracker works out dt from superframe numbers, so the result is
    the same as it was live.
    """

    def __init__(self, path: str | Path):
        """
        Args:
            path: The .jsonl log file. It is only opened when data is asked
                for, so a wrong path fails on the first cal_samples() /
                range_records() call, not here.
        """
        self.path = Path(path)

    def _lines(self, kind: str) -> Iterator[dict]:
        """Yield every row of one type ("survey" or "range"), with the tag removed.

        The file is re-read from the start on every call, so cal_samples()
        and range_records() can each be called independently.
        """
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():  # skip blank lines
                    row = json.loads(line)
                    # pop removes "type" so the rest maps 1:1 onto the dataclass fields.
                    if row.pop("type") == kind:
                        yield row

    def cal_samples(self) -> Iterator[CalSample]:
        """Yield every saved CalSample, in file order."""
        for row in self._lines("survey"):
            yield CalSample(**row)

    def range_records(self) -> Iterator[RangeRecord]:
        """Yield every saved RangeRecord, in file order."""
        for row in self._lines("range"):
            # JSON has no tuples: rebuild the nested RangeEntry objects and
            # turn lists back into tuples so the records compare equal to the
            # originals (tests/test_sources.py checks this).
            entries = tuple(RangeEntry(**e) for e in row["entries"])
            imu = tuple(row["imu_raw"]) if row.get("imu_raw") is not None else None
            yield RangeRecord(row["superframe"], row["wearable"], entries, imu)
