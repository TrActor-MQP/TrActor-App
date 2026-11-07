# Author: Delia Jasper
# Updated: 2026-11-03

"""Tracker: one Adaptive EKF per wearable, fed from raw RANGE RECORDs.

This is the piece the desktop app talks to during a rehearsal. For every
RANGE RECORD (one wearable, one superframe) it:
    1. turns each raw anchor entry into a floor distance (twr.py),
    2. works out how much time passed from the superframe numbers,
    3. hands the ranges to that wearable's AdaptiveEKF,
    4. returns the PositionEstimate for the GUI.

A new filter is created automatically the first time a wearable address is
seen; filters are never removed (a wearable that goes quiet just restarts
from a fresh fix when it comes back, because of EKFConfig.max_gap_s).

HARDWARE CHECK (timing): dt comes ONLY from superframe numbers, never from
the PC clock, so USB delays and PC hiccups don't affect the filter. That
relies on the superframe number in each record being correct (see
types.RangeRecord). Records for one wearable must arrive in order: an
old record arriving late looks like a ~6553 s jump forward (the modulo
wraps it), which restarts that wearable's track.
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
# TODO: Figure out what rules are

def wearable_node_name(address: int) -> str:
    """Name used for a wearable in RangingConfig.antenna_delay_m.

    TODO: addresses are handed out at startup in admission order, so the same
    board can get a different address next time. Once WEARABLE FOUND (0x83) is
    parsed, key antenna delays by the board's device ID instead.

    Example: address 3 -> "W3", so config.toml would hold
    ``antenna_delay_m = { ..., W3 = 0.04 }``.

    HARDWARE CHECK: until the TODO is done, a per-wearable antenna delay in
    config.toml may be applied to the WRONG board after a restart. If the
    wearables' delays are all similar, leave them out (0) and fold an
    average into the anchors' values instead.
    """
    return f"W{address}"


class Tracker:
    """Keeps one filter per wearable and routes each record to the right one.

    Attributes:
        layout: Anchor positions every filter uses.
        config: App configuration shared by every filter.
        filters: {wearable address: AdaptiveEKF}. Useful for debugging,
            e.g. ``tracker.filters[1].adaptive.r_var``.

    Not thread-safe: call process() from one thread only.
    """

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
        # Last superframe number seen per wearable, used to compute dt.
        self._last_superframe: dict[int, int] = {}

    def ranges_from_record(self, record: RangeRecord) -> dict[str, float]:
        """Raw entries -> {anchor_id: floor distance (m)}; missed replies are left out.

        For each entry: subtract the anchor + wearable antenna delays
        (twr.distance_m), then remove the height difference
        (twr.to_floor_distance). Entries for anchors that aren't in the
        layout are skipped.

        Example result: {"A1": 7.21, "A3": 9.84, "MA": 4.02} (A2 missed).

        Handy for real-hardware checks: call this on records from a wearable
        standing at a tape-measured spot and compare each range with the
        true floor distance to each anchor.
        """

        # TODO: Figure out what this is trying to do

        ranging = self.config.ranging
        curNode = wearable_node_name(record.wearableID)
        ranges = {}
        for entry in record.entries:
            if entry.anchor not in self.layout.relativePositions:
                continue
            bias = pair_bias_m(ranging.antenna_delay_m, entry.anchor, curNode)
            d = distance_m(entry.tround1, entry.treply1, entry.timesync, bias)
            if d is not None:  # None = missed reply
                ranges[entry.anchor] = to_floor_distance(d, ranging.height_offset_m)
        return ranges

    def _dt(self, record: RangeRecord) -> Optional[float]:
        """Seconds since this wearable's previous record (None for its first).

        The superframe number is 16 bits and wraps, so the difference is taken
        modulo 65536. Dropped superframes simply make dt a multiple of 100 ms.

        Example: last = 65535, now = 1 -> (1 - 65535) % 65536 = 2 frames = 0.2 s.
        Returns 0.0 for a repeat of the same superframe (process() skips it).
        """
        last = self._last_superframe.get(record.wearableID)
        if last is None:
            return None
        frames = (record.superframe - last) % SUPERFRAME_MODULUS
        # TODO: Make sure this calculation is correct for us
        return frames * self.config.ekf.superframe_period_s

# TODO: Make sure this is what we want to do
    def process(self, record: RangeRecord) -> Optional[PositionEstimate]:
        """Update the right wearable's filter with one RANGE RECORD.

        Returns:
            The new estimate, or None if the record was a duplicate or the
            track can't start yet (too few anchors heard).
        """
        dt = self._dt(record)
        if dt == 0.0:
            return None  # same superframe twice: a repeated USB message
        # Remember this superframe even if the track can't start yet, so the
        # next record's dt is measured from here.
        self._last_superframe[record.wearableID] = record.superframe

        # First record from this wearable: give it its own filter (and its
        # own rule objects, since rules keep per-wearable state).
        if record.wearableID not in self.filters:
            rules = list(self.rules_factory()) if self.rules_factory else None
            self.filters[record.wearableID] = AdaptiveEKF(self.layout, self.config, rules, record.wearableID)
        return self.filters[record.wearableID].process(self.ranges_from_record(record), dt, record.superframe)

# TODO: Make sure this is what we want to do
    def run(self, records: Iterable[RangeRecord]) -> Iterator[PositionEstimate]:
        """Process a stream of records (from any DataSource), yielding estimates.

        Records that give no estimate (duplicates, a track that can't start
        yet) are silently skipped. Example::

            for estimate in tracker.run(source.range_records()):
                print(estimate.wearable, estimate.x, estimate.y)
        """
        for record in records:
            estimate = self.process(record)
            if estimate is not None:
                yield estimate
