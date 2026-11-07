# Author: Delia Jasper
# Updated: 2026-11-03

"""Calibration steps 3-4: solve the anchor positions and put them in the stage frame.

Step 3 (solve):
    a) Starting guess with classical multidimensional scaling (MDS). Given all
       pairwise distances, MDS finds point positions in closed form (one
       eigen-decomposition, no iteration, no guess needed). It is exact for
       perfect distances and a good starting point for noisy ones.
    b) Refinement with robust nonlinear least squares (scipy). It moves the
       anchors until the distances between them match the measurements as
       closely as possible, trusting low-noise pairs more and limiting how
       much one bad pair can pull the answer ("soft L1" loss).

Step 4 (align):
    Distances alone can't say where the layout sits, which way it faces, or
    whether it's mirrored. We pin that down by convention:
        * MA is the origin (0, 0),
        * A1 lies on the +x axis,
        * the mirror image is chosen so MA -> A1 -> A2 -> A3 runs
          counter-clockwise (or clockwise, per CalibrationConfig.winding).
    Turning this into a "downstage" stage frame is a later step.

Counting unknowns: 4 anchors x 2 coordinates = 8 numbers, minus 3 fixed by the
convention (MA's x and y, A1's y) = 5 unknowns. There are 6 measured
distances, so there is exactly one spare measurement. That spare is what
lets calibrate.validate detect a bad pair at all. With 3 anchors there
would be no spare and any (possible) set of distances would "fit" perfectly.

HARDWARE CHECK: if the real layout ever comes out mirrored (stage left and
right swapped), the anchors were placed in the opposite direction to
CalibrationConfig.winding; change ``winding`` in config.toml, not the code.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from tractor.config import CalibrationConfig
from tractor.types import AnchorLayout, PairDistance

# TODO: Fix after knowing true packet contents

def distance_matrix(pairs: list[PairDistance], anchor_ids: tuple[str, ...]) -> np.ndarray:
    """Build the symmetric n x n matrix of measured distances (m), zero diagonal.

    Row/column i is anchor_ids[i]. D[i, j] = D[j, i] = distance between them.
    A pair missing from ``pairs`` would stay 0 here, which is why
    clean.check_pairs must run first.
    """
    # Anchor name -> row number, e.g. {"MA": 0, "A1": 1, "A2": 2, "A3": 3}.
    index = {a: i for i, a in enumerate(anchor_ids)}
    D = np.zeros((len(anchor_ids), len(anchor_ids)))
    for p in pairs:
        i, j = index[p.a], index[p.b]
        D[i, j] = D[j, i] = p.distance_m
    return D


def classical_mds(D: np.ndarray) -> tuple[np.ndarray, float]:
    """Closed-form 2D positions from a distance matrix.

    Math: with squared distances D2, the "double-centered" matrix
        B = -1/2 * J @ D2 @ J,   J = I - (1/n) * ones
    equals X @ X.T for positions X centered on their mean. The top two
    eigenvectors of B, scaled by sqrt(eigenvalue), are those positions.

    Args:
        D: n x n distance matrix in meters.

    Returns:
        (X, flatness): X is n x 2 positions (centered, arbitrary rotation);
        flatness = second eigenvalue / first eigenvalue. Near 0 means the
        points are almost in a line, so the layout can't be solved reliably.
    """
    n = D.shape[0]
    # Centering matrix: multiplying by J subtracts the mean of each row/column.
    J = np.eye(n) - np.ones((n, n)) / n
    # Gram matrix (dot products between centered positions), from the
    # squared distances alone.
    B = -0.5 * J @ (D ** 2) @ J
    # eigh is for symmetric matrices (B is symmetric).
    eigvals, eigvecs = np.linalg.eigh(B)  # ascending order
    order = np.argsort(eigvals)[::-1]  # largest first
    top = np.clip(eigvals[order[:2]], 0.0, None)  # noise can make tiny ones negative
    # Each eigenvector, scaled by sqrt(its eigenvalue), is one coordinate axis.
    X = eigvecs[:, order[:2]] * np.sqrt(top)
    # Second eigenvalue / first = how "2D" the cloud is (0 = all in a line).
    flatness = float(top[1] / top[0]) if top[0] > 0 else 0.0
    return X, flatness


def signed_area(X: np.ndarray) -> float:
    """Shoelace formula: area of the polygon through the points in order.

    Positive means the points go counter-clockwise, negative clockwise.

    Args:
        X: n x 2 points, in the order they are visited (MA, A1, A2, A3).

    Returns:
        Signed area in m^2. Its magnitude is the polygon's area only if the
        path doesn't cross itself; only the SIGN is used by align().

    Example: (0,0) -> (15,0) -> (15,12) -> (0,12) gives +180 (ccw).
    """
    x, y = X[:, 0], X[:, 1]
    # np.roll(y, -1) is "the next point's y" (wrapping from the last back to the first).
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def align(X: np.ndarray, winding: str = "ccw") -> np.ndarray:
    """Move positions into the convention frame (step 4).

    Row 0 (MA) goes to the origin, row 1 (A1) onto the +x axis, and the
    mirror image is picked to match ``winding``.

    Args:
        X: n x 2 positions in any frame, rows in ANCHOR_IDS order.
        winding: "ccw" or "cw".

    Returns:
        New n x 2 array in the convention frame.

    Raises:
        ValueError: If winding is not "ccw" or "cw".

    This only moves, rotates and (maybe) mirrors the points; distances
    between them are unchanged. It's also used by tests and
    scripts/run_sim_calibration.py to put the TRUE layout in the same frame
    as the solved one so they can be compared.

    Note: if the anchors were placed so the walk MA -> A1 -> A2 -> A3
    crosses itself (e.g. A1 and A2 swapped, going across the diagonal), the
    sign of the area isn't meaningful and the mirror choice may be wrong.
    """
    if winding not in ("ccw", "cw"):
        raise ValueError(f"winding must be 'ccw' or 'cw', not {winding!r}")
    X = X - X[0]  # translate: MA at the origin
    angle = np.arctan2(X[1, 1], X[1, 0])  # current direction of A1
    # Standard 2D rotation by -angle, which swings A1 down onto the +x axis.
    c, s = np.cos(-angle), np.sin(-angle)
    X = X @ np.array([[c, -s], [s, c]]).T  # rotate A1 onto +x
    X[1, 1] = 0.0  # remove round-off
    # Rotation can't change ccw/cw, only a mirror can, so check and mirror if needed.
    is_ccw = signed_area(X) > 0
    if is_ccw != (winding == "ccw"):
        X[:, 1] = -X[:, 1]  # mirror across the x axis (MA and A1 stay put)
    return X


def refine(X0: np.ndarray, pairs: list[PairDistance], anchor_ids: tuple[str, ...]) -> np.ndarray:
    """Robust least-squares refinement of an aligned layout (step 3b).

    Only the free coordinates are solved for: MA stays at (0, 0) and A1 at
    (x, 0), which removes the shift/rotation freedom and leaves 2n - 3
    unknowns (5 for four anchors) against n(n-1)/2 distances (6).

    Each pair's error is divided by its measured spread, so a noisy pair
    counts less. "soft_l1" grows only linearly for errors beyond ~3 spreads,
    so one bad pair can't drag the whole layout.

    Args:
        X0: Aligned starting positions (n x 2), rows in anchor_ids order.
        pairs: Measured pair distances.
        anchor_ids: Row order of X0.

    Returns:
        Refined n x 2 positions in the same frame.
    """
    index = {a: i for i, a in enumerate(anchor_ids)}
    # For each measured pair, the two row numbers in X, e.g. [[0, 1], [0, 2], ...].
    pair_idx = np.array([(index[p.a], index[p.b]) for p in pairs])
    measured = np.array([p.distance_m for p in pairs])
    # Floor of 1 cm so a suspiciously tight pair doesn't get unlimited weight.
    weight = 1.0 / np.maximum([p.spread_m for p in pairs], 0.01)

    def unpack(params: np.ndarray) -> np.ndarray:
        """Turn the solver's flat parameter vector back into an n x 2 layout.

        params = [A1_x, A2_x, A2_y, A3_x, A3_y]  (for 4 anchors)
        MA stays at (0, 0) and A1's y stays 0, because they aren't parameters.
        """
        X = np.zeros_like(X0)
        X[1, 0] = params[0]  # A1's x; its y stays 0
        X[2:] = params[1:].reshape(-1, 2)
        return X

    def residuals(params: np.ndarray) -> np.ndarray:
        """Per pair: (solved distance - measured distance) / spread. The solver minimizes these."""
        X = unpack(params)
        solved = np.linalg.norm(X[pair_idx[:, 0]] - X[pair_idx[:, 1]], axis=1)
        return (solved - measured) * weight

    # Starting point for the solver, taken from the MDS guess (already aligned).
    start = np.concatenate([[X0[1, 0]], X0[2:].ravel()])
    # soft_l1 with f_scale=3: residuals under ~3 (i.e. within ~3 spreads) are
    # treated like normal least squares; bigger ones count less and less.
    result = least_squares(residuals, start, loss="soft_l1", f_scale=3.0)
    return unpack(result.x)


def solve_layout(
    pairs: list[PairDistance], anchor_ids: tuple[str, ...], cfg: CalibrationConfig
) -> tuple[AnchorLayout | None, dict[tuple[str, str], float], list[str]]:
    """Steps 3 + 4: from six pair distances to anchor positions.

    Args:
        pairs: Clean distances for every pair (from clean.estimate_pairs).
        anchor_ids: Anchors in order; the first is the origin, the second sets +x.
        cfg: Flatness limit and winding.

    Returns:
        (layout, residuals, reasons). residuals[(a, b)] = solved distance -
        measured distance (m). layout is None only if the anchors are too
        close to a line to solve.

    Steps:
        1. distances -> matrix -> MDS starting guess (+ flatness check),
        2. align the guess (MA origin, A1 on +x, mirror per winding),
        3. refine with robust least squares,
        4. align again, then compute the residuals for calibrate.validate.
    """
    D = distance_matrix(pairs, anchor_ids)
    X_guess, flatness = classical_mds(D)
    # Reject before solving: in a line, the sideways positions are undefined.
    if flatness < cfg.min_flatness_ratio:
        return None, {}, [
            f"anchors are nearly in a straight line (flatness {flatness:.3f} < {cfg.min_flatness_ratio}); "
            f"spread them out around the stage"
        ]

    X = refine(align(X_guess, cfg.winding), pairs, anchor_ids)
    X = align(X, cfg.winding)  # refinement can't flip, but re-align to be safe

    # Positive residual = the solved layout puts the pair FURTHER apart than measured.
    index = {a: i for i, a in enumerate(anchor_ids)}
    residuals = {}
    for p in pairs:
        solved = float(np.linalg.norm(X[index[p.a]] - X[index[p.b]]))
        residuals[(p.a, p.b)] = solved - p.distance_m

    layout = AnchorLayout({a: (float(X[i, 0]), float(X[i, 1])) for i, a in enumerate(anchor_ids)})
    return layout, residuals, []
