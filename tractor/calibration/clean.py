# Author: Delia Jasper
# Updated: 2026-11-03

"""Calibration steps 1-2: turn raw survey samples into six clean pair distances.

Step 1 (clean):  convert every raw exchange to meters, group them by pair and
                 direction, throw out outliers, and average what's left.
Step 2 (check):  make sure the six distances can describe a real layout
                 (every pair present, triangle rules hold).

The "anchors not all in a line" check needs the solver's geometry, so it lives
in solve.py.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Iterable

import numpy as np

from tractor.config import CalibrationConfig, RangingConfig
from tractor.twr import distance_m, pair_bias_m
from tractor.types import PairDistance, SurveySample

# Scale factor that turns a median absolute deviation into a standard
# deviation for normally distributed data.
MAD_TO_SIGMA = 1.4826


def survey_distances(
    samples: Iterable[SurveySample], ranging: RangingConfig
) -> dict[tuple[str, str], list[float]]:
    """Convert raw survey samples into distances, grouped by direction.

    Args:
        samples: Raw exchanges from the survey.
        ranging: Supplies each node's antenna delay.

    Returns:
        {(initiator, responder): [distance_m, ...]}. Missed replies are skipped.
    """
    by_direction: dict[tuple[str, str], list[float]] = defaultdict(list)
    for s in samples:
        bias = pair_bias_m(ranging.antenna_delay_m, s.initiator, s.responder)
        d = distance_m(s.tround1, s.treply1, s.timesync, bias)
        if d is not None:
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
    """
    if not values:
        return float("nan"), float("nan"), 0, 0
    x = np.asarray(values, dtype=float)
    median = np.median(x)
    robust_sigma = max(MAD_TO_SIGMA * np.median(np.abs(x - median)), sigma_floor)
    keep = np.abs(x - median) <= k * robust_sigma
    kept = x[keep]
    std = float(np.std(kept, ddof=1)) if kept.size > 1 else 0.0
    return float(np.mean(kept)), std, int(kept.size), int(x.size - kept.size)


def estimate_pairs(
    samples: Iterable[SurveySample],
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
    """
    by_direction = survey_distances(samples, ranging)
    pairs: list[PairDistance] = []
    reasons: list[str] = []
    warnings: list[str] = []

    for a, b in combinations(anchor_ids, 2):
        direction_stats = []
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

        (m_ab, s_ab, n_ab, r_ab), (m_ba, s_ba, n_ba, r_ba) = direction_stats
        if n_ab == 0 and n_ba == 0:
            continue  # nothing at all for this pair; already reported above

        # Equal-weight average of the directions that have data.
        means = [m for m, _, n, _ in direction_stats if n > 0]
        distance = float(np.mean(means))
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
    """
    reasons: list[str] = []
    d = {(p.a, p.b): p.distance_m for p in pairs}
    d.update({(p.b, p.a): p.distance_m for p in pairs})

    missing = [f"{a}<->{b}" for a, b in combinations(anchor_ids, 2) if (a, b) not in d]
    if missing:
        reasons.append("no distance for " + ", ".join(missing))
        return reasons  # the triangle checks need every side

    for p in pairs:
        if p.distance_m <= 0.0:
            reasons.append(f"{p.a}<->{p.b}: distance {p.distance_m:.2f} m is not positive")

    for a, b, c in combinations(anchor_ids, 3):
        sides = {(a, b): d[(a, b)], (b, c): d[(b, c)], (a, c): d[(a, c)]}
        longest_pair, longest = max(sides.items(), key=lambda kv: kv[1])
        others = sum(sides.values()) - longest
        if longest > others + cfg.triangle_tolerance_m:
            reasons.append(
                f"triangle {a}-{b}-{c}: {longest_pair[0]}<->{longest_pair[1]} = {longest:.2f} m is longer "
                f"than the other two sides combined ({others:.2f} m); a range is badly wrong"
            )
    return reasons
