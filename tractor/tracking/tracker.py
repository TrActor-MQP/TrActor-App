# Author: Delia Jasper
# Updated: 2026-11-28

"""Tracker: one EKF per wearable, fed from raw TrackerReports.

This is the piece the desktop app talks to during a rehearsal. For every
TrackerReport (one wearable, one superframe) it:
    1. turns each raw anchor entry into a floor distance (twr.py),
    2. works out how much time passed from the superframe numbers,
    3. hands the ranges (and the IMU, if config.ekf.use_imu) to that wearable's EKF,
    4. returns the PositionEstimate for the GUI.

A new filter is created automatically the first time a wearable is seen;
filters are never removed (a wearable that goes quiet restarts from a fresh
fix when it comes back, because of config.ekf.max_gap_s).

HARDWARE CHECK (timing): dt comes ONLY from superframe numbers, never from
the PC clock, so USB delays and PC hiccups don't affect the filter. That
relies on the superframe number in each record being correct. Records for
one wearable must arrive in order: an old record arriving late looks like a
~6553 s jump forward (the modulo wraps it), which restarts that wearable's track.
"""

from __future__ import annotations

from typing import Iterable, Iterator, Optional

import numpy as np

from tractor import twr
from tractor.config import TractorConfig
from tractor.constants import SUPERFRAME_MODULUS
from tractor.tracking.ekf import EKF
from tractor.types import AnchorCoordinates, PositionEstimate, TrackerReport


def wearable_node_name(address: int) -> str:
    '''Assigns each wearable a unique identifier based on ID from firmware

    Attributes:
        address: address from firmware, may need to not be an int
    '''
    return f"W{address}"


def imu_from_report(record: TrackerReport) -> list[float]:
    """[ax, ay, gyro_z] in the body frame, as the EKF expects (m/s^2, m/s^2, rad/s).

    HARDWARE CHECK: confirm which sensor axes are "forward" (x) and "left" (y)
    on the belt, and the units the firmware sends. If accel is in g multiply
    by 9.80665; if gyro is in deg/s multiply by pi/180.
    """
    return [record.accel[0], record.accel[1], record.gyro[2]]


class Tracker:
    """Keeps one filter per wearable and routes each record to the right one.

    Attributes:
        layout: Anchor positions every filter uses.
        config: App configuration shared by every filter.
        filters: {wearable name: EKF}. Useful for debugging,
            e.g. ``tracker.filters["W1"].rejected``.

    Not thread-safe: call process() from one thread only.
    """

    def __init__(
        self,
        layout: AnchorCoordinates,
        config: Optional[TractorConfig] = None,
    ):
        """
        Args:
            layout: Anchor positions from calibration (or tape-measured).
            config: App configuration (defaults if None).
        """
        self.layout = layout
        self.config = config or TractorConfig()
        self.filters: dict[str, EKF] = {}
        # Last superframe number seen per wearable, used to compute dt.
        self._last_superframe: dict[str, int] = {}

    def ranges_from_record(self, record: TrackerReport) -> dict[str, float]:
        """Raw entries -> {anchor_id: floor distance (m)}; missed replies are left out.

        Example result: {"A1": 7.21, "A3": 9.84, "MA": 4.02} (A2 missed).

        Handy for real-hardware checks: call this on records from a wearable
        standing at a tape-measured spot and compare each range with the
        true floor distance to each anchor.
        """
        return twr.report_ranges(record, self.layout.ids, self.config.ranging)

    def _dt(self, record: TrackerReport) -> float | None:
        """Seconds since this wearable's previous record (None for its first).

        The superframe number is 16 bits and wraps, so the difference is taken
        modulo 65536. Dropped superframes simply make dt a multiple of 100 ms.

        Example: last = 65535, now = 1 -> (1 - 65535) % 65536 = 2 frames = 0.2 s.
        Returns 0.0 for a repeat of the same superframe (process() skips it).
        """
        last = self._last_superframe.get(record.wearableName)
        self._last_superframe[record.wearableName] = record.superframe
        if last is None:
            return None
        frames = (record.superframe - last) % SUPERFRAME_MODULUS
        return frames * self.config.ekf.superframe_period_s

    def _new_filter(self) -> EKF:
        e = self.config.ekf
        sigma0 = np.diag([e.init_pos_sigma_m**2, e.init_pos_sigma_m**2, np.pi**2,
                          e.init_vel_sigma_mps**2, e.init_vel_sigma_mps**2, 1.0, 1.0, 1.0])
        # position comes from start() (trilateration)
        return EKF(np.zeros(8), sigma0, self.layout, e)

    def process(self, record: TrackerReport) -> PositionEstimate | None:
        """Update the right wearable's filter with one TrackerReport.

        Returns:
            The new estimate, or None if the record was a duplicate or the
            track can't start yet (too few anchors heard).
        """
        name = record.wearableName
        filt = self.filters.get(name)
        if filt is None:
            filt = self.filters[name] = self._new_filter()

        dt = self._dt(record)
        if dt == 0:
            return None  # duplicate superframe
        ranges = self.ranges_from_record(record)
        # UWB-only unless config.ekf.use_imu is on (see EKFConfig.use_imu).
        imu = imu_from_report(record) if self.config.ekf.use_imu else None

        restarts_before = filt.restarts
        filt.process(imu, dt, ranges)  # type: ignore[arg-type]  # dt is None only before start
        if not filt.started:
            return None
        used = tuple(a for a in ranges if a not in filt.rejected)
        x, y = filt.position
        return PositionEstimate(
            wearable=name,
            superframe=record.superframe,
            x=float(x),
            y=float(y),
            theta=float(filt.yaw),
            anchors_used=used,
            restarted=filt.restarts > restarts_before,
        )

    def run(self, records: Iterable[TrackerReport]) -> Iterator[PositionEstimate]:
        """Process a stream of records (from any DataSource), yielding estimates.

        Records that give no estimate (duplicates, a track that can't start
        yet) are silently skipped. Example::

            for estimate in tracker.run(source.range_records()):
                print(estimate.wearable, estimate.x, estimate.y)
        """
        for record in records:
            est = self.process(record)
            if est is not None:
                yield est
