# Author: Delia Jasper
# Updated: 2026-11-03

"""Monte Carlo check of the anchor calibration on simulated surveys.

Runs many simulated startups (anchors placed roughly at the corners of a
15 x 12 m area, with realistic noise) and reports how often calibration
passes and how far the solved anchors are from the truth. Use it to tune
CalibrationConfig thresholds: the pass rate on clean surveys should be ~100 %,
and a blocked pair should be caught.

Run from the repo root:
    .venv/bin/python scripts/run_sim_calibration.py [--runs 200] [--noise 0.03] [--nlos 0.0]
(on Windows: .venv\\Scripts\\python scripts\\run_sim_calibration.py ...)

Output, line by line:
    passed               how many simulated startups calibration accepted
    fit RMS residual     how well solved layouts matched their own measurements
    worst anchor error   per run, the anchor furthest from its TRUE position
                         (only the simulator knows the truth)
    fail reason xN       why runs failed, grouped (numbers blanked out)

Ways to use it:
    * clean surveys (default):  pass rate should be ~100 %
    * --nlos 0.4:               a 40 cm blocked pair should mostly FAIL
    * --noise 0.06:             what happens if the real boards are noisier
If real hardware turns out noisier than 3 cm, run with its measured noise to
see whether max_rms_residual_m / max_pair_residual_m need loosening.
"""

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `tractor` imports without installing

from tractor.calibration import calibrate  # noqa: E402
from tractor.calibration.solve import align  # noqa: E402
from tractor.constants import ANCHOR_IDS  # noqa: E402
from tractor.sim import StageSim, default_stage_anchors  # noqa: E402


def main() -> None:
    """Parse arguments, run --runs simulated calibrations, print a summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=200, help="number of simulated startups")
    parser.add_argument("--noise", type=float, default=0.03, help="ranging noise sigma (m)")
    parser.add_argument("--n", type=int, default=20, help="exchanges per initiator (TRA-CB-05 N)")
    parser.add_argument("--nlos", type=float, default=0.0, help="extra range on the MA<->A2 pair (m)")
    parser.add_argument("--drop", type=float, default=0.05, help="probability a reply is missed")
    args = parser.parse_args()

    passed, rms_values, worst_errors, reasons = 0, [], [], {}
    # Each run uses its own seed, so run k is the same every time the script runs.
    for seed in range(args.runs):
        rng = np.random.default_rng(seed)
        # True anchor positions: the 15 x 12 m corners, each moved up to
        # +/-1.5 m in x and y (the crew never places them exactly).
        truth = {a: (x + rng.uniform(-1.5, 1.5), y + rng.uniform(-1.5, 1.5))
                 for a, (x, y) in default_stage_anchors().items()}
        # Optional blockage on the MA<->A2 diagonal, both directions.
        nlos = {("MA", "A2"): args.nlos, ("A2", "MA"): args.nlos} if args.nlos else {}
        sim = StageSim(truth, range_sigma_m=args.noise, drop_probability=args.drop, nlos_directions=nlos, seed=seed)

        result = calibrate(sim.survey(args.n))
        if result.ok:
            passed += 1
        if result.layout is not None:
            # Put the truth in calibration's frame (MA origin, A1 on +x) to compare.
            X = align(np.array([truth[a] for a in ANCHOR_IDS]))
            worst_errors.append(max(math.dist(result.layout.positions[a], X[i]) for i, a in enumerate(ANCHOR_IDS)))
            rms_values.append(result.rms_residual_m)
        for r in result.reasons:
            # Group similar reasons by blanking out the numbers in them.
            # (but not the digits in anchor names like A1).
            key = re.sub(r"(?<![A-Za-z])[-+]?\d+(\.\d+)?", "#", r)
            reasons[key] = reasons.get(key, 0) + 1

    print(f"runs: {args.runs}   noise: {args.noise * 100:.1f} cm   N: {args.n}   NLOS on MA<->A2: {args.nlos * 100:.0f} cm")
    print(f"passed: {passed}/{args.runs} ({100 * passed / args.runs:.1f} %)")
    if worst_errors:
        print(f"fit RMS residual    median {np.median(rms_values) * 100:.2f} cm   "
              f"99th pct {np.percentile(rms_values, 99) * 100:.2f} cm")
        print(f"worst anchor error  median {np.median(worst_errors) * 100:.2f} cm   "
              f"95th pct {np.percentile(worst_errors, 95) * 100:.2f} cm   max {max(worst_errors) * 100:.2f} cm")
    for reason, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  fail reason x{count}: {reason}")


if __name__ == "__main__":
    main()
