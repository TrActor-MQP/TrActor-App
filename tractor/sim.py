# Author: Delia Jasper
# Updated: 2026-11-03

"""A simulated stage that produces the same raw data the hardware will send.

No TrActor board has been verified yet, so this module stands in for the
master anchor's USB-C stream. It generates *raw DW3000 times* (Tround1,
Treply1, Timesync), not distances, so the simulated data goes through exactly
the same twr.py -> calibration / tracking code as real data will.

What it models:
    * per-node crystal error (each radio's clock runs a few ppm fast or slow),
    * per-node antenna delay (a constant bias on every range),
    * Gaussian ranging noise,
    * blocked line of sight (NLOS), which makes ranges read LONG. Three ways:
        - a fixed bias per anchor or survey direction, switched by the test,
        - obstacles (set pieces, flats): a straight wall segment that adds
          a bias to any range whose path crosses it, so blockage depends on
          where the actor is standing,
        - an optional random excess on top of every NLOS bias, because a
          real blocked signal's extra delay varies from frame to frame,
    * missed replies (dropouts),
    * tick quantization of every timestamp.

What it does NOT model (so real hardware may behave differently):
    * anchors and wearables at different heights from each other in the
      SURVEY (survey ranges are always 2D here),
    * multipath (a reflection that arrives first, or a range that jumps
      between two values),
    * received-power effects (DW3000 ranges shift slightly with signal
      strength: "range bias vs. RX level"), so close-range and far-range
      biases differ,
    * the human body: a wearable on a belt is partly blocked by its own
      wearer for anchors behind them, which changes as the actor turns,
    * clock drift over time (each crystal's error is constant here),
    * USB packet loss, duplicates or out-of-order records,
    * correlated noise (here every exchange's noise is independent).

HARDWARE CHECK: once real data exists, compare its statistics with the sim:
range noise (``range_sigma_m``, default 3 cm), dropout rate, typical
Timesync values, and how much a person standing in the path adds. Updating
the StageSim defaults to match makes every test and script more realistic.

Typical use::

    sim = StageSim(default_stage_anchors(), seed=1)
    samples = sim.survey(n_per_initiator=20)          # calibration input
    frames = simulate_tracking(sim, circle_path(...))  # tracking input
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from tractor.constants import (
    ANCHOR_IDS,
    DW_TICKS_PER_SECOND,
    MISSED_REPLY,
    SPEED_OF_LIGHT,
    SUPERFRAME_MODULUS,
    TIMESYNC_SCALE,
)
from tractor.types import RangeEntry, RangeRecord, SurveySample

# A path is any function of time (seconds) that returns the true (x, y).
# (Named Path for readability; it has nothing to do with pathlib.Path.)
Path = Callable[[float], tuple[float, float]]

# Order anchors answer a wearable's TWR INIT during tracking (TRA-CB-05).
# Slot k replies 500 us + k x 300 us after the INIT (see range_record).
# HARDWARE CHECK: compare with the real firmware's reply slots. The order
# itself doesn't matter to the app, but the reply delay sets how much
# clock error the Timesync correction has to remove.
TRACKING_REPLY_ORDER = ("A1", "A2", "A3", "MA")


def default_stage_anchors(width_m: float = 15.0, depth_m: float = 12.0) -> dict[str, tuple[float, float]]:
    """Anchors at the corners of the baseline 15 x 12 m tracking area.

    Placed counter-clockwise (MA -> A1 -> A2 -> A3), which matches the default
    ``CalibrationConfig.winding``. MA is at the origin and A1 on the +x axis,
    so this is already in the frame calibration produces.

    Args:
        width_m: Stage width along x (MA -> A1), meters.
        depth_m: Stage depth along y (A1 -> A2), meters.

    Returns:
        {"MA": (0, 0), "A1": (width, 0), "A2": (width, depth), "A3": (0, depth)}.
    """
    return {"MA": (0.0, 0.0), "A1": (width_m, 0.0), "A2": (width_m, depth_m), "A3": (0.0, depth_m)}


@dataclass(frozen=True)
class Obstacle:
    """A straight piece of scenery that blocks UWB line of sight.

    Seen from above, a flat, a wall or a row of people is a line segment.
    Any range whose straight path crosses it reads ``bias_m`` meters long
    (the signal goes through or around it more slowly than in open air).

    Attributes:
        start, end: The segment's end points on the stage floor (m).
        bias_m: Extra range error for a path that crosses it (m).
        name: Label for test messages.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    bias_m: float
    name: str = ""


def segments_cross(p1, p2, q1, q2) -> bool:
    """True if segment p1-p2 crosses segment q1-q2 (touching counts as crossing).

    Standard orientation test: the segments cross when q1 and q2 lie on
    opposite sides of the line through p1-p2, AND p1 and p2 lie on opposite
    sides of the line through q1-q2. ``side`` is the sign of the 2D cross
    product, which says whether point c is left (+) or right (-) of a->b.

    Args:
        p1, p2: End points of the first segment, e.g. wearable and anchor.
        q1, q2: End points of the second segment, e.g. an Obstacle.

    Known gap: two segments lying on the SAME line count as crossing even
    if they don't overlap (all four sides are 0). That doesn't happen in the
    current scenarios.
    """

    def side(a, b, c) -> float:
        """2D cross product (b - a) x (c - a): > 0 left of a->b, < 0 right, 0 on the line."""
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = side(q1, q2, p1), side(q1, q2, p2)
    d3, d4 = side(p1, p2, q1), side(p1, p2, q2)
    # A product <= 0 means the two points are on opposite sides (or one is on the line).
    return d1 * d2 <= 0 and d3 * d4 <= 0


@dataclass
class StageSim:
    """Simulated UWB nodes on a stage.

    Attributes:
        anchors: True anchor positions in meters.
        range_sigma_m: Standard deviation of line-of-sight ranging noise (m).
            DW3000 parts are typically ~2-5 cm.
        clock_ppm_sigma: Spread of crystal errors across nodes, in ppm.
        antenna_delay_m: True per-node range bias (m). Nodes not listed get 0.
        nlos_directions: Extra (positive) range error per (initiator,
            responder) direction during the survey, in meters. List both
            directions for a blockage that affects the pair both ways.
        nlos_anchors: Extra range error on every wearable range to that
            anchor during tracking (m). Can be changed between frames to
            simulate someone stepping in front of an anchor.
        obstacles: Scenery that blocks any path crossing it, in tracking AND
            the survey (see Obstacle).
        nlos_spread_m: Mean of a random, always-positive (exponential) extra
            error added to every exchange that has any NLOS bias (m). 0 =
            NLOS bias is exactly constant.
        drop_probability: Chance that any single reply is missed.
        height_offset_m: True height difference between anchor and wearable
            antennas during tracking (m).
        seed: Random seed, so every run of a test sees the same numbers.

    All the randomness comes from one generator (self.rng), so results
    depend on the ORDER of calls too: e.g. adding an extra survey() call
    before a tracking run changes the tracking noise as well.
    """

    anchors: dict[str, tuple[float, float]]
    range_sigma_m: float = 0.03
    clock_ppm_sigma: float = 10.0
    antenna_delay_m: dict[str, float] = field(default_factory=dict)
    nlos_directions: dict[tuple[str, str], float] = field(default_factory=dict)
    nlos_anchors: dict[str, float] = field(default_factory=dict)
    obstacles: list[Obstacle] = field(default_factory=list)
    nlos_spread_m: float = 0.0
    drop_probability: float = 0.0
    height_offset_m: float = 0.0
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        """Set up the random generator (runs automatically after the dataclass __init__)."""
        self.rng = np.random.default_rng(self.seed)
        # Each node's crystal error in parts per million, drawn once and kept
        # (a real crystal's error drifts slowly; constant is close enough).
        self._ppm: dict[str, float] = {}

    # -- low level ---------------------------------------------------------

    def _node_ppm(self, node: str) -> float:
        """Crystal error of a node in ppm (created the first time it's asked for).

        Tests can set ``sim._ppm`` directly to force specific values
        (tests/test_twr.py does this).
        """
        if node not in self._ppm:
            self._ppm[node] = float(self.rng.normal(0.0, self.clock_ppm_sigma))
        return self._ppm[node]

    def obstacle_bias(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        """Total NLOS bias from every obstacle the straight path a-b crosses (m).

        Public so tests can ask "was this anchor really blocked right now?".
        """
        return sum(o.bias_m for o in self.obstacles if segments_cross(a, b, o.start, o.end))

    def blocked_anchors(self, position: tuple[float, float]) -> set[str]:
        """Anchors whose path to a wearable at ``position`` has any NLOS bias.

        Ground truth for tests: the filter never sees this.
        """
        return {
            a for a, xy in self.anchors.items()
            if self.nlos_anchors.get(a, 0.0) > 0.0 or self.obstacle_bias(position, xy) > 0.0
        }

    def nlos_bias_now(self, position: tuple[float, float], anchor: str) -> float:
        """NLOS error for one wearable range right now (fixed + obstacles + random excess)."""
        return self._nlos_error(self.nlos_anchors.get(anchor, 0.0) + self.obstacle_bias(position, self.anchors[anchor]))

    def _nlos_error(self, bias_m: float) -> float:
        """The NLOS error for one exchange: the bias plus its random excess (m).

        A clear path (bias 0) gets no excess at all; only blocked paths jitter.
        """
        if bias_m <= 0.0 or self.nlos_spread_m <= 0.0:
            return bias_m
        return bias_m + float(self.rng.exponential(self.nlos_spread_m))

    def raw_exchange(
        self, initiator: str, responder: str, true_distance_m: float, extra_bias_m: float = 0.0,
        reply_delay_s: float = 500e-6,
    ) -> tuple[int, int, int]:
        """Make the raw (Tround1, Treply1, Timesync) of one TWR exchange.

        This runs the TRA-CB-05 ranging formula *backwards*: start from what
        physically happened and compute what each radio's counter would read.

        Args:
            initiator, responder: Node names.
            true_distance_m: Real distance between the antennas (m).
            extra_bias_m: Additional error for this exchange, e.g. NLOS (m).
            reply_delay_s: How long the responder waits before replying (s).

        Returns:
            (tround1, treply1, timesync) exactly as they would appear in R2.
        """
        # The distance the radio "sees": truth + noise + both antenna delays + NLOS.
        apparent_m = (
            true_distance_m
            + self.rng.normal(0.0, self.range_sigma_m)
            + self.antenna_delay_m.get(initiator, 0.0)
            + self.antenna_delay_m.get(responder, 0.0)
            + extra_bias_m
        )
        tof_s = apparent_m / SPEED_OF_LIGHT  # one-way time of flight in real seconds

        # Each radio's counter runs at the nominal rate times (1 + its error).
        f_init = DW_TICKS_PER_SECOND * (1.0 + self._node_ppm(initiator) * 1e-6)
        f_resp = DW_TICKS_PER_SECOND * (1.0 + self._node_ppm(responder) * 1e-6)

        # The responder counts its reply delay on its own clock.
        treply1 = int(round(reply_delay_s * f_resp))
        # The initiator counts flight out + reply delay + flight back on ITS clock.
        tround1 = int(round((2.0 * tof_s + treply1 / f_resp) * f_init))

        # Clock offset as the initiator would read it: (1 - eps) = f_init / f_resp.
        epsilon = 1.0 - f_init / f_resp
        timesync = int(round(epsilon * TIMESYNC_SCALE))
        timesync = max(-32768, min(32767, timesync))  # it's a signed 16-bit field
        return tround1, treply1, timesync

    def _dropped(self) -> bool:
        """Randomly decide whether this one reply is lost (True = lost)."""
        # The first check avoids using up a random number when dropouts are off,
        # so turning dropouts on/off doesn't shift every other random draw.
        return self.drop_probability > 0.0 and self.rng.random() < self.drop_probability

    # -- calibration -------------------------------------------------------

    def survey(self, n_per_initiator: int = 20, anchor_ids: tuple[str, ...] = ANCHOR_IDS) -> list[SurveySample]:
        """Simulate the startup anchor survey.

        Follows TRA-CB-05: each anchor takes a turn as initiator; per exchange
        the other three reply in ascending order; this repeats N times per
        initiator. Missed replies are simply absent (the real R2 would carry a
        MISSED marker that the USB reader filters out).

        Args:
            n_per_initiator: N, exchanges per initiator (TRA-CB-05 plans 20).
            anchor_ids: Anchors taking part, in the order they initiate.

        Returns:
            One SurveySample per successful reply (4 x 3 x N when nothing is dropped).
        """
        samples: list[SurveySample] = []
        seq = 0
        for initiator in anchor_ids:
            responders = [a for a in anchor_ids if a != initiator]
            for _ in range(n_per_initiator):
                seq = (seq + 1) % 256  # sequence number is one byte in the header
                for slot, responder in enumerate(responders):
                    if self._dropped():
                        continue
                    true_d = math.dist(self.anchors[initiator], self.anchors[responder])
                    bias = self._nlos_error(
                        self.nlos_directions.get((initiator, responder), 0.0)
                        + self.obstacle_bias(self.anchors[initiator], self.anchors[responder])
                    )
                    # Responders reply one after another, ~300 us apart.
                    tround1, treply1, timesync = self.raw_exchange(
                        initiator, responder, true_d, bias, reply_delay_s=500e-6 + 300e-6 * slot
                    )
                    samples.append(SurveySample(initiator, responder, seq, tround1, treply1, timesync))
        return samples

    # -- tracking ----------------------------------------------------------

    def range_record(self, superframe: int, wearable: int, position: tuple[float, float]) -> RangeRecord:
        """Simulate one wearable's RANGE RECORD for one superframe.

        Args:
            superframe: Superframe number to stamp on the record.
            wearable: Wearable short address.
            position: The wearable's TRUE (x, y) at this moment (m).

        Returns:
            A RangeRecord with one entry per anchor in TRACKING_REPLY_ORDER
            (that exists in self.anchors). Dropped replies appear as entries
            with MISSED_REPLY in both time fields, like the real R2.
        """
        # Same naming as tracking.tracker.wearable_node_name, so antenna_delay_m
        # keys like "W1" line up between the simulator and the tracker.
        node = f"W{wearable}"
        entries = []
        for slot, anchor in enumerate(TRACKING_REPLY_ORDER):
            if anchor not in self.anchors:
                continue
            if self._dropped():
                entries.append(RangeEntry(anchor, MISSED_REPLY, MISSED_REPLY, 0))
                continue
            floor_d = math.dist(position, self.anchors[anchor])
            true_d = math.hypot(floor_d, self.height_offset_m)  # 3D range
            tround1, treply1, timesync = self.raw_exchange(
                node, anchor, true_d, self.nlos_bias_now(position, anchor), reply_delay_s=500e-6 + 300e-6 * slot
            )
            entries.append(RangeEntry(anchor, tround1, treply1, timesync))
        return RangeRecord(superframe % SUPERFRAME_MODULUS, wearable, tuple(entries))


# ---------------------------------------------------------------------------
# Paths for a simulated actor
# ---------------------------------------------------------------------------


def static_path(x: float, y: float) -> Path:
    """An actor standing still at (x, y). Returns a Path (function of time)."""
    return lambda t: (x, y)


def circle_path(cx: float, cy: float, radius_m: float, speed_mps: float) -> Path:
    """An actor walking a circle at constant speed, starting at angle 0.

    Args:
        cx, cy: Center of the circle (m).
        radius_m: Radius (m).
        speed_mps: Walking speed along the circle (m/s). Counter-clockwise.

    Starts at (cx + radius, cy). One lap takes 2*pi*radius / speed seconds.
    """
    omega = speed_mps / radius_m  # angular speed, rad/s
    return lambda t: (cx + radius_m * math.cos(omega * t), cy + radius_m * math.sin(omega * t))


def waypoint_path(points: list[tuple[float, float]], speed_mps: float, pause_s: float = 0.0) -> Path:
    """An actor walking straight between waypoints, pausing at each one.

    Pauses give "stop and go" motion, which is what the motion-adaptation rule
    is for. After the last waypoint the actor stays there.

    Args:
        points: Waypoints (x, y) in meters, visited in order, starting at points[0].
        speed_mps: Walking speed between waypoints (m/s).
        pause_s: How long the actor stands still at each waypoint (s).

    Note the speed changes instantly (0 -> full speed), which is harsher
    than a real actor and a good stress test for the motion model.
    """
    # Precompute when each leg starts and how long walking it takes.
    legs = []
    t = 0.0
    for p0, p1 in zip(points[:-1], points[1:]):
        walk = math.dist(p0, p1) / speed_mps
        legs.append((t, walk, p0, p1))
        t += walk + pause_s

    def position(time_s: float) -> tuple[float, float]:
        """True (x, y) at time_s: walking a leg, paused at its end, or finished."""
        for start, walk, p0, p1 in legs:
            if time_s < start + walk:
                # Still walking this leg: s = fraction walked so far (0..1),
                # then interpolate along the straight line p0 -> p1.
                s = max(0.0, (time_s - start) / walk) if walk > 0 else 1.0
                return (p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1]))
            if time_s < start + walk + pause_s:
                # Arrived; pausing at the waypoint.
                return p1
        return points[-1]

    return position


def simulate_tracking(
    sim: StageSim,
    path: Path,
    duration_s: float,
    wearable: int = 1,
    period_s: float = 0.1,
    first_superframe: int = 0,
    on_frame: Optional[Callable[[float, StageSim], None]] = None,
) -> list[tuple[tuple[float, float], RangeRecord]]:
    """Run an actor along a path and record one RANGE RECORD per superframe.

    Args:
        sim: The simulated stage.
        path: Function giving the true (x, y) at time t.
        duration_s: How long to simulate (s).
        wearable: Wearable short address.
        period_s: Superframe period (s); 0.1 = 10 Hz.
        first_superframe: Superframe number of the first record.
        on_frame: Optional hook called as on_frame(t, sim) before each frame,
            e.g. to switch an NLOS blockage on and off.

    Returns:
        A list of (true_position, record) pairs, one per superframe.
    """
    out = []
    n_frames = int(round(duration_s / period_s))
    for k in range(n_frames):
        t = k * period_s
        # Let the test change the stage (e.g. switch a blockage on) before this frame.
        if on_frame is not None:
            on_frame(t, sim)
        truth = path(t)
        out.append((truth, sim.range_record(first_superframe + k, wearable, truth)))
    return out
