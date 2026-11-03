# Author: Delia Jasper
# Updated: 2026-11-03

"""Tracker: one Adaptive EKF per wearable, fed from raw RANGE RECORDs.

This is the piece the desktop app talks to during a rehearsal. For every
RANGE RECORD (one wearable, one superframe) it:
    1. turns each raw anchor entry into a floor distance (twr.py),
    2. works out how much time passed from the superframe numbers,
    3. hands the ranges to that wearable's AdaptiveEKF,
    4. returns the PositionEstimate for the GUI.
"""

from __future__ import annotations

from typing import Callable, Iterable, Iterator, Optional, Sequence

from tractor.config import TractorConfig
from tractor.constants import SUPERFRAME_MODULUS
from tractor.tracking.adaptation import AdaptationRule
from tractor.tracking.ekf import AdaptiveEKF
from tractor.twr import distance_m, pair_bias_m, to_floor_distance
from tractor.types import AnchorLayout, PositionEstimate, RangeRecord

# Builds a fresh list of rules for each new wearable (rules may keep state,
# so wearables must not share rule objects).
RulesFactory = Callable[[], Sequence[AdaptationRule]]


def wearable_node_name(address: int) -> str:
    """Name used for a wearable in RangingConfig.antenna_delay_m.

    TODO: addresses are handed out at startup in admission order, so the same
    board can get a different address next time. Once WEARABLE FOUND (0x83) is
    parsed, key antenna delays by the board's device ID instead.
    """
    return f"W{address}"


class Tracker:
    """Keeps one filter per wearable and routes each record to the right one."""

    def __init__(
        self,
        layout: AnchorLayout,
        config: Optional[TractorConfig] = None,
        rules_factory: Optional[RulesFactory] = None,
    ):
        """
        Args:
            layout: Anchor positions from calibration.
            config: App configuration (defaults if None).
            rules_factory: Makes the adaptive rules for each new wearable. None =
                the rules enabled in config.adaptation.
        """
        self.layout = layout
        self.config = config or TractorConfig()
        self.rules_factory = rules_factory
        self.filters: dict[int, AdaptiveEKF] = {}
        self._last_superframe: dict[int, int] = {}

    def ranges_from_record(self, record: RangeRecord) -> dict[str, float]:
        """Raw entries -> {anchor_id: floor distance (m)}; missed replies are left out."""
        ranging = self.config.ranging
        node = wearable_node_name(record.wearable)
        ranges = {}
        for entry in record.entries:
            if entry.anchor not in self.layout.positions:
                continue
            bias = pair_bias_m(ranging.antenna_delay_m, entry.anchor, node)
            d = distance_m(entry.tround1, entry.treply1, entry.timesync, bias)
            if d is not None:
                ranges[entry.anchor] = to_floor_distance(d, ranging.height_offset_m)
        return ranges

    def _dt(self, record: RangeRecord) -> Optional[float]:
        """Seconds since this wearable's previous record (None for its first).

        The superframe number is 16 bits and wraps, so the difference is taken
        modulo 65536. Dropped superframes simply make dt a multiple of 100 ms.
        """
        last = self._last_superframe.get(record.wearable)
        if last is None:
            return None
        frames = (record.superframe - last) % SUPERFRAME_MODULUS
        return frames * self.config.ekf.superframe_period_s

    def process(self, record: RangeRecord) -> Optional[PositionEstimate]:
        """Update the right wearable's filter with one RANGE RECORD.

        Returns:
            The new estimate, or None if the record was a duplicate or the
            track can't start yet (too few anchors heard).
        """
        dt = self._dt(record)
        if dt == 0.0:
            return None  # same superframe twice: a repeated USB message
        self._last_superframe[record.wearable] = record.superframe

        if record.wearable not in self.filters:
            rules = list(self.rules_factory()) if self.rules_factory else None
            self.filters[record.wearable] = AdaptiveEKF(self.layout, self.config, rules, record.wearable)
        return self.filters[record.wearable].process(self.ranges_from_record(record), dt, record.superframe)

    def run(self, records: Iterable[RangeRecord]) -> Iterator[PositionEstimate]:
        """Process a stream of records (from any DataSource), yielding estimates."""
        for record in records:
            estimate = self.process(record)
            if estimate is not None:
                yield estimate
