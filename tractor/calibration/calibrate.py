# Author: Delia Jasper
# Updated: 2026-12-21

"""Anchor self-calibration: the whole pipeline in one file.

    DataSource.run_survey()                       one whole Survey (CalReports + SurveySummary)
        -> survey_distances   (0) convert every exchange to meters (twr.py),
                                  grouped by direction (a->b and b->a)
        -> save_survey            optional: store raw + converted data to JSON
        -> estimate_pairs     (1) remove outliers, one clean distance per pair
        -> check_pairs        (2) every pair present, triangle rules hold
        -> solve_layout       (3) MDS guess + robust least squares
                              (4) MA at origin, A1 on +x, mirror fixed
        -> validate           (5) solved layout reproduces the measurements?
    -> CalibrationResult (finished + coords, or the reasons it failed)
        -> save_layout            store anchor positions to TOML for tracking

On failure the app should show ``result.reasons`` to the user and offer to
re-run the survey.

MDS (step 3a): given all pairwise distances, classical multidimensional
scaling finds point positions in closed form (one eigen-decomposition, no
starting guess). Exact for perfect distances, a good start for noisy ones.
Robust least squares (3b) then refines it, trusting low-noise pairs more and
limiting how much one bad pair can pull the answer ("soft L1" loss).

Frame (step 4): distances can't say where the layout sits, which way it faces
or whether it's mirrored, so by convention MA is (0, 0), A1 is on +x, and the
mirror image is chosen so MA -> A1 -> A2 -> A3 runs per ``winding``.

TODO(frame): FRAME PLAN - one universal coordinate system per show.
    Goal: a show is set up and struck many times, with A1-A3 in any
    formation each time, and every calibration must land in the SAME show
    frame so tracking data and saved positions stay valid across setups.
    Today the frame is "wherever MA and A1 happen to be" plus a winding
    promise, which (a) picks the mirror at random when the walk
    MA -> A1 -> A2 -> A3 crosses itself (e.g. MA and A1 on diagonal corners:
    signed area is ~0, noise decides; 91/200 noisy runs flipped in a test),
    and (b) has no notion of a show at all.
    Proposed show frame:
      * Origin: MA, placed on the show's fixed origin mark (spike tape) at
        every setup. The stage rectangle is x in [0, W], y in [0, D] with MA
        at a corner; W, D stored per show.
      * Rotation: A1 is always placed somewhere along the +x stage edge (the
        same physical edge, same side of MA, every setup; any distance along
        it). Then MA -> A1 IS the show's +x axis, which align() already does.
      * Mirror: every anchor is inside the rectangle, so A2 and A3 must have
        y >= 0. Choose the mirror so that holds; this works for any
        formation and replaces ``winding`` entirely.
      * Why A1 must be constrained: anchor-to-anchor distances carry no
        information about how the formation sits on the stage. MA pins the
        translation, A1 pins the rotation, "inside the rectangle" pins the
        mirror. If A1 can't be constrained, each setup needs an extra
        reference (e.g. a wearable ranged while standing on a known mark off
        the MA line) to solve rotation + mirror, which is a bigger change.
      * Assumes all anchor antennas are at the same height (confirmed), so no
        height correction is needed in the survey.
    Places to change are tagged TODO(frame) (grep for it): align,
    solve_layout, calibrate, calibrate_from_source, save_layout, load_layout
    here; CalibrationConfig.winding in config.py and config.toml;
    AnchorCoordinates / CalibrationResult in types.py; ANCHOR_IDS in
    constants.py; startup.py; Tracker in tracking/tracker.py; ekf.py docs;
    the tests that use align(); README.

Counting unknowns: 4 anchors x 2 coords = 8, minus 3 fixed by the convention
= 5 unknowns against 6 measured distances. That one spare measurement is what
lets ``validate`` detect a bad pair at all.

The result is only as good as the survey: if an anchor is moved after
calibration, every tracked position near it is off until calibration is re-run.

HARDWARE CHECKS:
  * On the first real survey, print ``survey_summary(...)``. Expect a tight
    cluster (a few cm) per direction. Two clusters for one direction usually
    means a reflection is sometimes picked up instead of the direct path.
  * Tape-measure one or two anchor-to-anchor distances (e.g. MA-A1 and the
    diagonal MA-A2) and compare with ``result.pairDistances``. A constant
    offset on every pair points to antenna delay; a percentage error points to
    the tick unit or the clock correction (see twr.py).
  * If the layout comes out mirrored (stage left/right swapped), change
    ``winding`` in config.toml, not the code.
    TODO(frame): this check goes away with the FRAME PLAN above (mirror
    chosen by "A2/A3 inside the rectangle", no winding). Replace it with:
    stand a wearable on a marked spot and confirm its show coordinates.
"""

from __future__ import annotations

import dataclasses
import json
import math
import tomllib
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

from tractor.config import CalibrationConfig, RangingConfig, TractorConfig
from tractor.constants import ANCHOR_IDS
from tractor.sources import DataSource
from tractor.twr import message_distance_m, survey_exchanges
from tractor.types import (AnchorCalCleaned, AnchorCoordinates, AnchorMessage, CalibrationResult,
                           CalMessage, CalReport, Survey, SurveySummary)

DirectedDistances = dict[tuple[str, str], list[float]]
"""Survey distances grouped by direction (anchor -> anchor).

Key: (initiator_id, responder_id), so ("MA", "A1") and ("A1", "MA") are kept
apart. Value: every distance in meters measured in that direction, in the
order it was received, with antenna delays subtracted but no filtering or
averaging.

Example:
    {("MA", "A1"): [2.01, 2.00, 2.03],
     ("A1", "A2"): [3.48, 3.51]}
"""

# MAD -> standard deviation for normally distributed noise.
_MAD_TO_SIGMA = 1.4826
"""Conversion factor from Median Absolute Deviation to standard deviation for Gaussian noise.

MAD measures how spread out numbers are around the median; unlike the
standard deviation, a few wild outliers barely change it.
"""

# ---------------------------------------------------------------------------
# Step 0: raw survey -> meters
# ---------------------------------------------------------------------------


def survey_distances(
    survey: Survey,
    ranging: RangingConfig,
    anchor_ids: tuple[str, ...] = ANCHOR_IDS,
) -> DirectedDistances:
    """Convert a whole survey into distances (m), grouped by direction.

    Each exchange's pair antenna delay (initiator + responder, from config) is
    subtracted. No height correction: the survey assumes all anchor antennas
    are at the same height. Missed replies and exchanges naming an anchor
    outside ``anchor_ids`` are skipped.
    """
    # account for hardware based delays
    delays = ranging.antenna_delay_m
    # initializes dictionary for each anchor pair and distances in meters
    out: DirectedDistances = defaultdict(list)
    for init, reply, msg in survey_exchanges(survey):
        # if either anchor is unknown or the same, skip it
        # TODO(test): untested - no test feeds an exchange naming an anchor outside anchor_ids (or init == reply)
        if init not in anchor_ids or reply not in anchor_ids or init == reply:
            continue
        # convert the message to a distance in meters, subtracting the hardware delay
        d = message_distance_m(msg, delays.get(init, 0.0) + delays.get(reply, 0.0))
        # skip if the distance is None, infinity, or NaN. (Missed replies are
        # already left out by survey_exchanges; a missed exchange shows up as
        # fewer samples, which estimate_pairs warns about.)
        if d is None or not math.isfinite(d):
            continue
        # append distance to out dictionary for the anchor pair
        out[(init, reply)].append(d)
    return dict(out)

# TODO(test): untested - survey_summary is never called by any test
def survey_summary(directed: DirectedDistances) -> str:
    """Text table of a survey, one line per direction: n, mean, std, min, max.

    For the hardware check. Returns the text; print it yourself::

        print(survey_summary(survey_distances(survey, config.ranging)))
    """
    lines = []
    for (a, b), vals in sorted(directed.items()):
        v = np.asarray(vals)
        lines.append(
            f"{a}->{b}: n={len(v):3d}  mean={v.mean():.3f} m  std={v.std():.3f} m  "
            f"min={v.min():.3f}  max={v.max():.3f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Storing the survey (raw + converted) so it can be inspected / re-run
# Printing and saving functions for testing and debugging, not part of the calibration pipeline.
# ---------------------------------------------------------------------------

def rounds_by_anchor(
    survey: Survey, ranging: RangingConfig, anchor_ids: tuple[str, ...] = ANCHOR_IDS
) -> dict[str, list[dict]]:
    """Debug view: every round of every initiating anchor, converted to meters.

    Example::

        {"A1": [{"round": 0, "seq": 40,      # seq steps by 2, from wherever it started "A2": 12.001, "A3": 19.21, "MA": 15.0},
                {"round": 1, "seq": 42, "A2": 11.998, "A3": None,  "MA": 15.01}, ...],
         "A2": [...], ...}

    ``seq`` is the initiator's own sequence number (see CalMessage). A
    responder is None when its reply was missed. Antenna delays from
    ``ranging`` are subtracted, as in ``survey_distances``. Initiators are
    listed in ``anchor_ids`` order, then any unknown ones.
    """
    delays = ranging.antenna_delay_m
    out: dict[str, list[dict]] = {a: [] for a in anchor_ids}
    for report in survey.reports:
        for msg in report.calData:
            row: dict = {"round": report.round, "seq": msg.sequenceNumber}
            for reply in (msg.anchor1, msg.anchor2, msg.anchor3):
                d = message_distance_m(
                    reply, delays.get(msg.initAnchor, 0.0) + delays.get(reply.anchorName, 0.0)
                )
                row[reply.anchorName] = None if d is None else round(d, 4)
            out.setdefault(msg.initAnchor, []).append(row)
    return out


def save_survey(
    survey: Survey,
    path: str | Path,
    config: TractorConfig | None = None,
    anchor_ids: tuple[str, ...] = ANCHOR_IDS,
) -> DirectedDistances:
    """Write one survey to a JSON file and return its converted distances.

    The file holds:
        * ``summary`` + ``reports``: the whole Survey exactly as received
          (nested like the dataclasses), so it can be re-calibrated later with
          different antenna delays or thresholds:
          ``calibrate(load_survey(path), new_config)``.
        * ``by_anchor``: debug only. For each initiating anchor, every round
          in order with the distance (m) to each responder (see
          ``rounds_by_anchor``).
        * ``distances_m``: debug only. The converted per-direction distances,
          keyed "MA->A1", for plotting / the hardware check.
        * the antenna delays used for both debug sections and a UTC timestamp.

    ``load_survey`` reads only ``summary`` and ``reports``; the debug sections
    are recomputed from them, never read back.

    Overwrites ``path``; creates parent folders.
    """
    config = config or TractorConfig()
    directed = survey_distances(survey, config.ranging, anchor_ids)
    doc = {
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "anchor_ids": list(anchor_ids),
        "antenna_delay_m": dict(config.ranging.antenna_delay_m),
        "summary": dataclasses.asdict(survey.summary),
        "by_anchor": rounds_by_anchor(survey, config.ranging, anchor_ids),
        "distances_m": {f"{a}->{b}": vals for (a, b), vals in sorted(directed.items())},
        "reports": [dataclasses.asdict(r) for r in survey.reports],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return directed


def _anchor_message(d: dict) -> AnchorMessage:
    return AnchorMessage(
        anchorName=str(d["anchorName"]),
        tround1=float(d["tround1"]),
        treply1=float(d["treply1"]),
        timesync=float(d["timesync"]),
    )


def _cal_message(d: dict) -> CalMessage:
    return CalMessage(
        initAnchor=str(d["initAnchor"]),
        sequenceNumber=int(d["sequenceNumber"]),
        anchor1=_anchor_message(d["anchor1"]),
        anchor2=_anchor_message(d["anchor2"]),
        anchor3=_anchor_message(d["anchor3"]),
    )


def _survey_summary(d: dict) -> SurveySummary:
    return SurveySummary(
        expected=int(d["expected"]),
        sent=int(d["sent"]),
        nPerInitiator=int(d["nPerInitiator"]),
        framesByInitiator={str(k): int(v) for k, v in d["framesByInitiator"].items()},
        gaps=int(d["gaps"]),
        doneReceived=bool(d["doneReceived"]),
    )


def load_survey(path: str | Path) -> Survey:
    """Read a Survey back from a file written by ``save_survey``.

    Returns the same Survey that was saved, ready for ``calibrate``.

    Raises:
        ValueError: Not a survey file, or an entry with missing or malformed fields.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or "reports" not in doc or "summary" not in doc:
        raise ValueError(f"{path}: not a calibration survey file (no 'summary'/'reports')")
    # TODO(test): untested - the "bad survey summary" and "bad report" errors below
    # (only the "not a calibration survey file" error above is tested)
    try:
        summary = _survey_summary(doc["summary"])
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise ValueError(f"{path}: bad survey summary ({e!r})") from e
    reports = []
    for i, entry in enumerate(doc["reports"]):
        try:
            reports.append(CalReport(
                round=int(entry["round"]),
                calData=tuple(_cal_message(m) for m in entry["calData"]),
            ))
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            raise ValueError(f"{path}: bad report {i} ({e!r})") from e
    return Survey(reports=tuple(reports), summary=summary)


# TODO(test): untested - load_survey_distances is never called by any test
def load_survey_distances(path: str | Path) -> DirectedDistances:
    """Read the stored converted distances from a ``save_survey`` file."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out: DirectedDistances = {}
    for key, vals in doc.get("distances_m", {}).items():
        a, b = key.split("->")
        out[(a, b)] = [float(v) for v in vals]
    return out


# ---------------------------------------------------------------------------
# Step 1: outliers out, one distance per pair
# ---------------------------------------------------------------------------


def remove_outliers(values: list[float], k: float, sigma_floor: float) -> tuple[list[float], int]:
    """Drop values more than ``k`` robust sigmas from the median.

    Robust sigma = MAD x 1.4826, but never below ``sigma_floor`` so a very
    tight cluster doesn't throw away samples that are only mm off.

    Returns:
        (kept values, number rejected).
    """
    if not values:
        return [], 0
    betterVals = np.asarray(values, dtype=float)
    med = float(np.median(betterVals))
    sigma = max(_MAD_TO_SIGMA * float(np.median(np.abs(betterVals - med))), sigma_floor)
    # keeps all values within k sigma's of the median
    mask = np.abs(betterVals - med) <= k * sigma
    # returns the kept values and the number of rejected values
    return betterVals[mask].tolist(), int((~mask).sum())


def estimate_pairs(
    directed: DirectedDistances,
    anchor_ids: tuple[str, ...],
    cfg: CalibrationConfig,
) -> tuple[list[AnchorCalCleaned], list[str], list[str]]:
    """Step 1: one clean distance per anchor pair.

    Outliers are removed separately in each direction. A direction with fewer
    than ``min_samples_per_direction`` survivors is not used (warning); a pair
    with no usable direction fails (reason).

    Returns:
        (pairs, warnings, reasons)
    """
    pairs: list[AnchorCalCleaned] = []
    warnings: list[str] = []
    reasons: list[str] = []
    # iterate over all unique pairs of anchors
    for anchorA, anchorB in combinations(anchor_ids, 2):
        kept_by_dir: dict[tuple[str, str], list[float]] = {}
        n_rejected = 0
        # iterate over both directions individually, remove outliers
        for d in ((anchorA, anchorB), (anchorB, anchorA)):
            raw = directed.get(d, [])
            kept, rej = remove_outliers(raw, cfg.outlier_k, cfg.outlier_sigma_floor_m)
            n_rejected += rej
            if len(kept) >= cfg.min_samples_per_direction:
                kept_by_dir[d] = kept
            else: # if not enough samples are kept, throw warnings
                n_rejected += len(kept)
                warnings.append(
                    f"{d[0]}->{d[1]}: only {len(kept)} usable of {len(raw)} samples "
                    f"(need {cfg.min_samples_per_direction}); direction not used"
                )
        # if no direction has enough good samples, throw another warning "reason"
        if not kept_by_dir:
            reasons.append(f"Pair {anchorA}-{anchorB}: no direction had enough good samples")
            continue
        # combine the kept values from both directions for the pair, and calculate the gap between them
        all_vals = np.concatenate([np.asarray(v) for v in kept_by_dir.values()])
        if len(kept_by_dir) == 2:
            # calculate the difference between the two directions for the pair, and throw warning if it exceeds threshold
            gap = abs(float(np.mean(kept_by_dir[(anchorA, anchorB)])) - float(np.mean(kept_by_dir[(anchorB, anchorA)])))
            if gap > cfg.direction_gap_warn_m:
                warnings.append(
                    f"Pair {anchorA}-{anchorB}: directions disagree by {gap:.3f} m "
                    f"(possible blocked line of sight)"
                )
        else:
            # TODO(test): untested - a pair where only ONE direction has enough samples
            # (pair still solved from that direction, direction_gap_m = NaN)
            gap = math.nan
        # append the cleaned pair to the list of pairs, with the mean distance, standard deviation, number of used samples, 
        # number of rejected samples, and the gap between directions
        pairs.append(AnchorCalCleaned(
            anchorA=anchorA,
            anchorB=anchorB,
            distance_m=float(all_vals.mean()),
            stdev_m=float(all_vals.std(ddof=1)) if len(all_vals) > 1 else 0.0,
            n_used=int(len(all_vals)),
            n_rejected=n_rejected,
            direction_gap_m=gap,
        ))
    return pairs, warnings, reasons


# ---------------------------------------------------------------------------
# Step 2: can these distances describe a real layout?
# ---------------------------------------------------------------------------


def check_pairs(pairs: list[AnchorCalCleaned], anchor_ids: tuple[str, ...], cfg: CalibrationConfig) -> list[str]:
    """Every pair present with a positive distance, and every triangle closes.

    Returns:
        Reasons the pairs can't be solved (empty list = OK).
    """
    # TODO(test): untested - no test makes check_pairs fail. Needs tests for a missing
    # pair, a non-positive distance, and a triangle that doesn't close. Through
    # calibrate() a missing pair is caught earlier by estimate_pairs, so test this
    # function directly.
    reasons: list[str] = []
    ## Checks positive and present distances
    # build a dict of distances to use for each pair
    dist = {frozenset((p.anchorA, p.anchorB)): p.distance_m for p in pairs}
    for anchorA, anchorB in combinations(anchor_ids, 2):
        d = dist.get(frozenset((anchorA, anchorB)))
        if d is None:
            reasons.append(f"Pair {anchorA}-{anchorB}: missing")
        elif d <= 0:
            reasons.append(f"Pair {anchorA}-{anchorB}: distance {d:.3f} m is not positive")
    if reasons:
        return reasons

    # Checks there are three usable anchor pairs
    tol = cfg.triangle_tolerance_m
    for anchorA, anchorB, anchorC in combinations(anchor_ids, 3):
        # get the distances for all triangles made by all anchor pairs to make sure it can calibrate                                                                 
        ab, ac, bc = dist[frozenset((anchorA, anchorB))], dist[frozenset((anchorA, anchorC))], dist[frozenset((anchorB, anchorC))]
        for side, name, s1, s2 in ((ab, f"{anchorA}-{anchorB}", ac, bc), (ac, f"{anchorA}-{anchorC}", ab, bc), (bc, f"{anchorB}-{anchorC}", ab, ac)):
            if side > s1 + s2 + tol:
                reasons.append(
                    f"Triangle {anchorA}/{anchorB}/{anchorC}: {name} = {side:.3f} m is longer than the "
                    f"other two sides combined ({s1 + s2:.3f} m)"
                )
    return reasons

# ---------------------------------------------------------------------------
# Steps 3-4: MDS + robust least squares, then fix the frame
# ---------------------------------------------------------------------------


def distance_matrix(pairs: list[AnchorCalCleaned], anchor_ids: tuple[str, ...]) -> np.ndarray:
    """Symmetric n x n matrix of measured distances (m), zero diagonal.

    Row/column i is anchor_ids[i]. A missing pair would stay 0, which is why
    ``check_pairs`` must run first.
    """
    index = {a: i for i, a in enumerate(anchor_ids)}
    D = np.zeros((len(anchor_ids), len(anchor_ids)))
    for p in pairs:
        i, j = index[p.anchorA], index[p.anchorB]
        D[i, j] = D[j, i] = p.distance_m
    return D


def classical_mds(D: np.ndarray) -> tuple[np.ndarray, float]:
    """Closed-form 2D positions from a distance matrix.

    With squared distances D2, the double-centered matrix
        B = -1/2 * J @ D2 @ J,   J = I - (1/n) * ones
    equals X @ X.T for positions X centered on their mean. The top two
    eigenvectors of B, scaled by sqrt(eigenvalue), are those positions.

    Returns:
        (X, flatness): X is n x 2 (centered, arbitrary rotation); flatness =
        second / first eigenvalue. Near 0 means the points are almost in a
        line and the layout can't be solved reliably.
    """
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    eigvals, eigvecs = np.linalg.eigh(B)          # ascending order
    order = np.argsort(eigvals)[::-1][:2]
    top = np.clip(eigvals[order], 0.0, None)      # noise can make them slightly negative
    X = eigvecs[:, order] * np.sqrt(top)
    flatness = float(top[1] / top[0]) if top[0] > 0 else 0.0
    return X, flatness


def signed_area(X: np.ndarray) -> float:
    """Shoelace formula: positive if the points run counter-clockwise.

    Example: (0,0) -> (15,0) -> (15,12) -> (0,12) gives +180.
    """
    x, y = X[:, 0], X[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def align(X: np.ndarray, winding: str = "ccw") -> np.ndarray:
    """Row 0 (MA) to the origin, row 1 (A1) onto +x, mirror chosen per ``winding``.

    Only moves, rotates and (maybe) mirrors: distances are unchanged. Also
    useful in tests to put a TRUE layout in the same frame as a solved one.

    If the walk MA -> A1 -> A2 -> A3 crosses itself, the area's sign isn't
    meaningful and the mirror choice may be wrong.

    Raises:
        ValueError: winding is not "ccw" or "cw".
    """
    # TODO(frame): the mirror choice below (sign of the MA->A1->A2->A3 signed
    # area) only works when that walk is a simple, non-crossing polygon, i.e.
    # MA and A1 are adjacent corners and A2/A3 are in walk order. For any other
    # formation (MA/A1 diagonal, A2/A3 swapped) the area is near 0 or the
    # wrong sign and the mirror is effectively random. Per the FRAME PLAN in
    # the module docstring, replace ``winding`` with: flip y so A2 and A3 have
    # y >= 0 (both inside the stage rectangle). Use whichever of A2/A3 is
    # further from the x axis to decide; if they are on OPPOSITE sides by more
    # than a tolerance, A1 wasn't placed on the stage edge (or the survey is
    # bad), so raise / return a reason instead of guessing. The rotation part
    # (MA to origin, A1 onto +x) is already correct and stays as is.
    # TODO(test): untested - an invalid winding raising ValueError here. (Through
    # load_config a bad winding is rejected earlier by validate_config, which
    # tests/test_config.py does test.)
    if winding not in ("ccw", "cw"):
        raise ValueError(f"winding must be 'ccw' or 'cw', got {winding!r}")
    Y = np.asarray(X, dtype=float) - X[0]
    angle = math.atan2(Y[1, 1], Y[1, 0])
    c, s = math.cos(-angle), math.sin(-angle)
    Y = Y @ np.array([[c, s], [-s, c]])           # rotate rows by -angle
    Y[1, 1] = 0.0                                 # exact, not 1e-16
    area = signed_area(Y)
    if (winding == "ccw" and area < 0) or (winding == "cw" and area > 0):
        Y[:, 1] = -Y[:, 1]
    return Y


def refine(
    X0: np.ndarray,
    pairs: list[AnchorCalCleaned],
    anchor_ids: tuple[str, ...],
    sigma_floor_m: float = 0.02,
) -> np.ndarray:
    """Robust least-squares refinement of an aligned layout (step 3b).

    MA stays at (0, 0) and A1 at (x, 0), leaving 2n - 3 unknowns. Each pair's
    error is divided by its spread (floored at ``sigma_floor_m``) so noisy
    pairs count less, and "soft_l1" with f_scale=3 grows only linearly beyond
    ~3 spreads, so one bad pair can't drag the whole layout.
    """
    n = len(anchor_ids)
    index = {a: i for i, a in enumerate(anchor_ids)}
    ij = np.array([(index[p.anchorA], index[p.anchorB]) for p in pairs])
    measured = np.array([p.distance_m for p in pairs])
    sigma = np.array([max(p.stdev_m, sigma_floor_m) for p in pairs])

    def unpack(params: np.ndarray) -> np.ndarray:
        X = np.zeros((n, 2))
        X[1, 0] = params[0]
        X[2:] = params[1:].reshape(n - 2, 2)
        return X

    def residuals(params: np.ndarray) -> np.ndarray:
        X = unpack(params)
        solved = np.linalg.norm(X[ij[:, 0]] - X[ij[:, 1]], axis=1)
        return (solved - measured) / sigma

    p0 = np.concatenate([[X0[1, 0]], X0[2:].ravel()])
    fit = least_squares(residuals, p0, loss="soft_l1", f_scale=3.0)
    return unpack(fit.x)


def solve_layout(
    pairs: list[AnchorCalCleaned], anchor_ids: tuple[str, ...], cfg: CalibrationConfig
) -> tuple[AnchorCoordinates | None, dict[tuple[str, str], float], list[str]]:
    """Steps 3 + 4: from pair distances to anchor positions.

    Returns:
        (layout, residuals, reasons). residuals[(a, b)] = solved - measured
        distance (m). layout is None only if the anchors are too close to a
        line to solve.
    """
    D = distance_matrix(pairs, anchor_ids)
    X, flatness = classical_mds(D)
    if flatness < cfg.min_flatness_ratio:
        return None, {}, [
            f"Anchors are almost in a line (flatness {flatness:.3f} < "
            f"{cfg.min_flatness_ratio}); spread them out and re-run"
        ]
    # TODO(test): untested - full calibration with winding = "cw" (only align() alone
    # is tested with "cw"; every calibrate() test uses the default "ccw")
    # TODO(frame): both align() calls pass cfg.winding; switch them to the
    # show-frame mirror rule (FRAME PLAN, module docstring). After the second
    # align, add a show-frame check that returns reasons (layout=None or kept
    # for inspection) when the formation breaks the show's assumptions:
    #   * A2 or A3 has y < -tol (outside the stage rectangle / A1 not on the
    #     +x edge),
    #   * A1 has x < 0 can't happen after align, but any anchor with
    #     x > W + tol or y > D + tol is outside the show's stage dimensions,
    #   * A2 and A3 both within tol of the x axis (the flatness check below
    #     catches four-in-a-line, but not "A2 sits on the MA-A1 line", which
    #     makes the mirror choice unreliable).
    # refine() itself needs no change: it already pins MA at (0, 0) and A1 at
    # y = 0, which is exactly the show frame's gauge.
    X = align(X, cfg.winding)
    X = refine(X, pairs, anchor_ids, cfg.outlier_sigma_floor_m)
    X = align(X, cfg.winding)

    layout = AnchorCoordinates({a: (float(X[i, 0]), float(X[i, 1])) for i, a in enumerate(anchor_ids)})
    residuals = {
        (p.anchorA, p.anchorB): float(np.linalg.norm(layout.xy(p.anchorA) - layout.xy(p.anchorB)) - p.distance_m)
        for p in pairs
    }
    return layout, residuals, []


# ---------------------------------------------------------------------------
# Step 5 + the full pipeline
# ---------------------------------------------------------------------------


def validate(residuals: dict[tuple[str, str], float], cfg: CalibrationConfig) -> tuple[float, list[str]]:
    """Step 5: does the solved layout reproduce what was measured?

    Returns:
        (rms residual in m, reasons). Fails if the RMS exceeds
        ``max_rms_residual_m`` or any single pair exceeds ``max_pair_residual_m``.
    """
    # TODO(test): partly untested - test_bad_pair_fails_validation only checks that
    # validation fails, not WHICH check fired (RMS limit vs single-pair limit).
    # The "No residuals" branch is also untested.
    if not residuals:
        return math.nan, ["No residuals to validate"]
    r = np.array(list(residuals.values()))
    rms = float(np.sqrt(np.mean(r ** 2)))
    reasons = []
    if rms > cfg.max_rms_residual_m:
        reasons.append(f"Layout fits the measurements poorly: RMS {rms:.3f} m > {cfg.max_rms_residual_m} m")
    for (a, b), res in residuals.items():
        if abs(res) > cfg.max_pair_residual_m:
            reasons.append(f"Pair {a}-{b} is off by {res:+.3f} m (limit {cfg.max_pair_residual_m} m)")
    return rms, reasons


def calibrate(
    survey: Survey,
    config: TractorConfig | None = None,
    anchor_ids: tuple[str, ...] = ANCHOR_IDS,
) -> CalibrationResult:
    """Run the full anchor calibration on one whole survey (steps 0-5 above).

    Never raises for bad data: a failed calibration comes back with
    ``finished=False`` and ``reasons``. ``coords`` is kept when only
    validation failed, so the bad layout can be inspected.
    """
    # TODO(frame): calibrate() needs to know which show it is calibrating for
    # (at least the stage W x D used by the show-frame check in solve_layout),
    # e.g. a ``show`` argument or a ShowConfig next to TractorConfig. Frame
    # failures (anchor outside the rectangle, A2/A3 on opposite sides) should
    # come back as ``reasons`` like every other failure, with a message that
    # tells the crew what to move ("A1 must be on the +x stage edge").
    config = config or TractorConfig()
    cfg = config.calibration

    directed = survey_distances(survey, config.ranging, anchor_ids)
    pairs, warnings, reasons = estimate_pairs(directed, anchor_ids, cfg)

    def failed(why: list[str], residuals=None, rms=math.nan, coords=None) -> CalibrationResult:
        return CalibrationResult(False, coords, pairs, residuals or {}, rms, warnings, why)

    if reasons:
        return failed(reasons)
    reasons = check_pairs(pairs, anchor_ids, cfg)
    if reasons:
        return failed(reasons)

    layout, residuals, reasons = solve_layout(pairs, anchor_ids, cfg)
    if layout is None:
        return failed(reasons)

    rms, reasons = validate(residuals, cfg)
    if reasons:
        # Keep the layout so the user can look at what went wrong.
        return failed(reasons, residuals, rms, layout)
    return CalibrationResult(True, layout, pairs, residuals, rms, warnings, [])


def calibrate_from_source(
    source: DataSource,
    config: TractorConfig | None = None,
    survey_path: str | Path | None = None,
    layout_path: str | Path | None = None,
    anchor_ids: tuple[str, ...] = ANCHOR_IDS,
) -> CalibrationResult:
    """Collect one survey from a DataSource, store it, calibrate, store the layout.

    Args:
        source: Where the survey comes from (a DataSource, e.g. UsbSource).
        config: App config, or None for defaults.
        survey_path: If given, the raw + converted survey is written here
            (JSON, see ``save_survey``), whether or not calibration succeeds,
            so a failed survey can still be inspected.
        layout_path: If given AND calibration succeeds, the anchor positions
            are written here (TOML, see ``save_layout``) for tracking.

    Raises:
        RuntimeError: The survey was stopped before it finished (``run_survey``
            returned None), so there is nothing to calibrate.
    """
    # TODO(frame): ``layout_path`` is one file that each calibration
    # overwrites. Under the show model, a calibration is one SETUP of a show:
    # store it in that show's folder (e.g. shows/<show>/setups/<timestamp>.toml
    # plus the survey JSON), keep earlier setups for comparison, and mark the
    # newest successful one as the show's active layout. The show's frame
    # definition (origin mark, +x edge, W x D) lives with the show, never in a
    # setup file, so a bad setup can't change the show frame.
    config = config or TractorConfig()
    survey = source.run_survey()
    if survey is None:
        raise RuntimeError("Calibration survey was stopped before it finished; nothing to calibrate")
    if survey_path is not None:
        save_survey(survey, survey_path, config, anchor_ids)
    result = calibrate(survey, config, anchor_ids)
    if result.finished and layout_path is not None and result.coords is not None:
        save_layout(result.coords, layout_path)
    return result


# ---------------------------------------------------------------------------
# Storing the layout
# ---------------------------------------------------------------------------

# Anchor positions further than this (m) from the frame convention
# (MA at the origin, A1 on the +x axis) are rejected by load_layout.
_FRAME_TOL_M = 1e-6


def save_layout(layout: AnchorCoordinates, path: str | Path) -> None:
    """Write anchor positions to a TOML file, e.g.::

        [anchors]
        MA = [0.0, 0.0]
        A1 = [10.0, 0.0]
        ...

    Same format as the hand-written ``anchors_measured.toml``, so either
    can be fed to ``load_layout``. Overwrites ``path``.
    """
    # TODO(frame): the file records positions only. For the show model, also
    # write which show and setup it belongs to (show name/id, UTC time, rms
    # residual) so a layout from one show can't be loaded into another, and
    # update the header comment to describe the show frame (MA on the origin
    # mark, A1 on the +x edge, all anchors inside the stage rectangle).
    lines = ["# Anchor positions in meters (MA at origin, A1 on +x).", "[anchors]"]
    for anchor_id, (x, y) in layout.relativePositions.items():
        lines.append(f"{anchor_id} = [{float(x)!r}, {float(y)!r}]")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_layout(path: str | Path, anchor_ids: tuple[str, ...] = ANCHOR_IDS) -> AnchorCoordinates:
    """Read anchor positions written by ``save_layout`` (or tape-measured by hand).

    The result is ordered like ``anchor_ids`` regardless of the order in the
    file, because ``AnchorCoordinates.ids`` follows insertion order.

    Raises:
        FileNotFoundError: ``path`` doesn't exist.
        ValueError: No [anchors] table, a missing / unknown anchor, a position
            that isn't two numbers, or the frame convention broken (MA must be
            at (0, 0) and A1 must have y = 0).
    """
    # Tested in tests/test_config.py (test_bad_layout_rejected): missing / unknown
    # anchors, a position that isn't [x, y], MA not at the origin, A1 off the x axis.
    # TODO(test): untested - a file with no [anchors] table at all.
    with open(path, "rb") as f:
        data = tomllib.load(f)
    table = data.get("anchors")
    if not isinstance(table, dict):
        raise ValueError(f"{path}: missing [anchors] table")

    missing = [a for a in anchor_ids if a not in table]
    unknown = [a for a in table if a not in anchor_ids]
    if missing or unknown:
        raise ValueError(f"{path}: missing anchors {missing}, unknown anchors {unknown}")

    positions: dict[str, tuple[float, float]] = {}
    for anchor_id in anchor_ids:
        v = table[anchor_id]
        if (not isinstance(v, list) or len(v) != 2
                or not all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in v)):
            raise ValueError(f"{path}: {anchor_id} must be [x, y] in meters, got {v!r}")
        positions[anchor_id] = (float(v[0]), float(v[1]))

    # TODO(frame): these checks enforce the origin and the x axis but not the
    # mirror: a file (especially a hand-measured one) with A2/A3 at y < 0
    # loads silently, in a frame mirrored relative to every calibrated setup.
    # Add the same show-frame checks as solve_layout (all y >= -tol, inside
    # the show's W x D), and check the show id written by save_layout matches
    # the show being loaded.
    origin, x_axis = anchor_ids[0], anchor_ids[1]
    if math.hypot(*positions[origin]) > _FRAME_TOL_M:
        raise ValueError(f"{path}: {origin} must be at [0.0, 0.0], got {list(positions[origin])}")
    if abs(positions[x_axis][1]) > _FRAME_TOL_M:
        raise ValueError(f"{path}: {x_axis} must lie on the x axis (y = 0), got {list(positions[x_axis])}")
    return AnchorCoordinates(positions)
