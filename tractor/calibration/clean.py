# Author: Delia Jasper
# Updated: 2026-11-03

"""Calibration steps 1-2: turn raw survey samples into six clean pair distances.

Step 1 (clean):  convert every raw exchange to meters, group them by pair and
                 direction, throw out outliers, and average what's left.
Step 2 (check):  make sure the six distances can describe a real layout
                 (every pair present, triangle rules hold).

The "anchors not all in a line" check needs the solver's geometry, so it lives
in solve.py.

Why both directions are measured: in a survey, every anchor takes a turn as
initiator, so each pair is ranged twice (a->b with a's clock doing the
round-trip timing, and b->a with b's). On a clear path both directions read
the same. If something stands closer to one anchor, or a reflection is
picked up in only one direction, they can differ, which is the direction-gap
warning below.

HARDWARE CHECK: on the first real survey, print the per-direction lists
from ``survey_distances`` and look at them. Expect a tight cluster (a few cm
wide) per direction. Two separate clusters for one direction usually means
a reflection is sometimes picked up instead of the direct path.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Iterable

import numpy as np

from tractor.config import CalibrationConfig, RangingConfig
from tractor.twr import distance_m, pair_bias_m
from tractor.types import PairDistance, CalSample

# Scale factor that turns a median absolute deviation into a standard
# deviation for normally distributed data.
# (It's 1 / 0.6745, where 0.6745 is the 75th percentile of a standard normal:
# half of normal samples lie within 0.6745 sigma of the median.)
MAD_TO_SIGMA = 1.4826

# TODO: Fix after knowing true packet contents

def survey_distances(
    samples: Iterable[CalSample], ranging: RangingConfig
) -> dict[tuple[str, str], list[float]]:
    """Convert raw survey samples into distances, grouped by direction.

    Args:
        samples: Raw exchanges from the survey.
        ranging: Supplies each node's antenna delay.

    Returns:
        {(initiator, responder): [distance_m, ...]}. Missed replies are skipped.
        Example: {("MA", "A1"): [15.01, 14.99, ...], ("A1", "MA"): [...], ...}

    The height offset is NOT applied: anchors are assumed to all be at the
    same height, so anchor-to-anchor ranges are already floor distances.
    """
    # defaultdict(list) makes an empty list the first time a direction is seen.
    by_direction: dict[tuple[str, str], list[float]] = defaultdict(list)
    for s in samples:
        # Fixed hardware delay of this pair of boards (sum of both).
        bias = pair_bias_m(ranging.antenna_delay_m, s.initiator, s.responder)
        d = distance_m(s.tround1, s.treply1, s.timesync, bias)
        if d is not None:  # None = missed reply
            by_direction[(s.initiator, s.responder)].append(d)
    return dict(by_direction)


def robust_average(values: list[float], k: float, sigma_floor: float) -> tuple[float, float, int, int]:
    """Average a list of ranges after removing outliers.

    Uses the median and the median absolute deviation (MAD) to decide what an
    outlier is, because a plain mean and standard deviation are themselves
    dragged around by the outliers we're trying to find.

    Args:
        values: Distances in meters.
        k: Keep values within k robust standard deviations of the median.
        sigma_floor: Smallest robust standard deviation allowed (m), so a very
            tight cluster doesn't reject good values a few mm away.

    Returns:
        (mean_m, std_m, n_kept, n_rejected). With no values, mean and std are NaN.

    Example: 20 readings near 5.00 m plus two reflections at 6.5 m. The median
    stays ~5.00, the MAD is ~1-2 cm, so anything beyond 5.00 +/- 3 x 2 cm
    (floor) = +/- 6 cm is rejected: both reflections go, the 20 good ones stay.

    Limitation: if MORE than half the samples are bad (e.g. a reflection is
    picked up most of the time), the median follows the bad ones and the
    good ones are thrown out instead. Nothing here can detect that.
    """
    if not values:
        return float("nan"), float("nan"), 0, 0
    x = np.asarray(values, dtype=float)
    # The median ignores outliers (unless more than half the values are outliers).
    median = np.median(x)
    # Typical distance from the median, scaled to match a standard deviation,
    # but never below sigma_floor.
    robust_sigma = max(MAD_TO_SIGMA * np.median(np.abs(x - median)), sigma_floor)
    # True for every value close enough to the median to keep.
    keep = np.abs(x - median) <= k * robust_sigma
    kept = x[keep]
    # Sample standard deviation (ddof=1) of what's left; 0 if only one value.
    std = float(np.std(kept, ddof=1)) if kept.size > 1 else 0.0
    return float(np.mean(kept)), std, int(kept.size), int(x.size - kept.size)


def estimate_pairs(
    samples: Iterable[CalSample],
    anchor_ids: tuple[str, ...],
    ranging: RangingConfig,
    cfg: CalibrationConfig,
) -> tuple[list[PairDistance], list[str], list[str]]:
    """Step 1: one clean distance per anchor pair.

    Each direction (a->b and b->a) is cleaned on its own, then the two
    direction averages are averaged with equal weight, so losing a few samples
    in one direction doesn't tilt the result toward the other.

    Args:
        samples: Raw survey exchanges.
        anchor_ids: The anchors that should be in the survey.
        ranging: Antenna delays for the distance math.
        cfg: Outlier and sample-count settings.

    Returns:
        (pairs, reasons, warnings). ``reasons`` lists problems that make the
        calibration fail (too few samples); ``warnings`` lists problems worth
        showing the user (directions disagree, many outliers).

    A pair with data in only ONE direction is still returned (using that one
    direction), but the missing direction also adds a "too few samples"
    reason, so the calibration as a whole fails.
    """
    by_direction = survey_distances(samples, ranging)
    pairs: list[PairDistance] = []
    reasons: list[str] = []
    warnings: list[str] = []

    # combinations(("MA","A1","A2","A3"), 2) gives the 6 pairs, each once,
    # always in ANCHOR_IDS order: (MA,A1), (MA,A2), (MA,A3), (A1,A2), (A1,A3), (A2,A3).
    for a, b in combinations(anchor_ids, 2):
        direction_stats = []
        # Clean each direction separately: a->b, then b->a.
        for initiator, responder in ((a, b), (b, a)):
            mean, std, n_kept, n_rej = robust_average(
                by_direction.get((initiator, responder), []), cfg.outlier_k, cfg.outlier_sigma_floor_m
            )
            if n_kept < cfg.min_samples_per_direction:
                reasons.append(
                    f"{initiator}->{responder}: only {n_kept} good samples "
                    f"(need {cfg.min_samples_per_direction}); check that both anchors are on and in view"
                )
            direction_stats.append((mean, std, n_kept, n_rej))

        # Unpack: m = mean, s = std, n = samples kept, r = samples rejected,
        # for a->b ("_ab") and b->a ("_ba").
        (m_ab, s_ab, n_ab, r_ab), (m_ba, s_ba, n_ba, r_ba) = direction_stats
        if n_ab == 0 and n_ba == 0:
            continue  # nothing at all for this pair; already reported above

        # Equal-weight average of the directions that have data.
        means = [m for m, _, n, _ in direction_stats if n > 0]
        distance = float(np.mean(means))
        # How much the two directions disagree; NaN if one direction is empty
        # (NaN > threshold is False, so no gap warning is raised in that case).
        gap = abs(m_ab - m_ba) if (n_ab > 0 and n_ba > 0) else float("nan")
        # Pooled spread of the two directions (root-mean-square of their stds).
        stds = [s for _, s, n, _ in direction_stats if n > 0]
        spread = float(np.sqrt(np.mean(np.square(stds))))

        if gap > cfg.direction_gap_warn_m:
            warnings.append(
                f"{a}<->{b}: the two directions differ by {gap * 100:.0f} cm; "
                f"something may be blocking the line of sight"
            )
        n_used, n_rejected = n_ab + n_ba, r_ab + r_ba
        # Warn if more than a quarter of the pair's samples were outliers:
        # the average is probably still fine, but the path is unhealthy.
        if n_rejected > 0.25 * (n_used + n_rejected):
            warnings.append(f"{a}<->{b}: {n_rejected} of {n_used + n_rejected} samples were outliers")

        pairs.append(PairDistance(a, b, distance, spread, n_used, n_rejected, gap))

    return pairs, reasons, warnings


def check_pairs(pairs: list[PairDistance], anchor_ids: tuple[str, ...], cfg: CalibrationConfig) -> list[str]:
    """Step 2: can these six distances describe a real layout?

    Checks:
        * every pair of anchors has a distance,
        * every distance is positive,
        * every triangle of three anchors obeys the triangle inequality
          (one side can't be longer than the other two together).

    Returns:
        A list of reasons the layout is impossible; empty when it passes.

    These checks only catch distances that are IMPOSSIBLE. A distance that is
    wrong but still possible (e.g. one pair 30 cm long) passes here and is
    caught later by the residual check in calibrate.validate.

    With 4 anchors there are 4 triangles: MA-A1-A2, MA-A1-A3, MA-A2-A3, A1-A2-A3.
    """
    reasons: list[str] = []
    # Lookup table of distances that works in both orders: d[("A1","MA")] == d[("MA","A1")].
    d = {(p.anchorInit, p.anchorReply): p.distance_m for p in pairs}
    d.update({(p.anchorReply, p.anchorInit): p.distance_m for p in pairs})

    missing = [f"{a}<->{b}" for a, b in combinations(anchor_ids, 2) if (a, b) not in d]
    if missing:
        reasons.append("no distance for " + ", ".join(missing))
        return reasons  # the triangle checks need every side

    for p in pairs:
        if p.distance_m <= 0.0:
            reasons.append(f"{p.anchorInit}<->{p.anchorReply}: distance {p.distance_m:.2f} m is not positive")

    for a, b, c in combinations(anchor_ids, 3):
        sides = {(a, b): d[(a, b)], (b, c): d[(b, c)], (a, c): d[(a, c)]}
        # Only the longest side can break the triangle inequality, so test that one.
        longest_pair, longest = max(sides.items(), key=lambda kv: kv[1])
        others = sum(sides.values()) - longest
        if longest > others + cfg.triangle_tolerance_m:
            reasons.append(
                f"triangle {a}-{b}-{c}: {longest_pair[0]}<->{longest_pair[1]} = {longest:.2f} m is longer "
                f"than the other two sides combined ({others:.2f} m); a range is badly wrong"
            )
    return reasons
