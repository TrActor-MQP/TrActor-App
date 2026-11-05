# Author: Delia Jasper
# Updated: 2026-11-03

"""Compare the adaptive EKF with a plain EKF on simulated actors.

Each scenario runs the same simulated data through both filters and prints
the error statistics against the 10 cm / 95 % target (SR 1.8.3).

Run from the repo root:
    .venv/bin/python scripts/run_sim_tracking.py [--noise 0.03] [--seeds 5]
(on Windows: .venv\\Scripts\\python scripts\\run_sim_tracking.py ...)

Output columns: mean / 95th percentile / max position error in cm, over all
seeds, after the first second of each run. PASS means the 95th percentile is
within the 10 cm target.

All scenarios use the default 15 x 12 m corner layout as the KNOWN anchor
positions (calibration is not run here), so any error is from tracking alone.
To add a scenario, add an entry to SCENARIOS below.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `tractor` imports without installing

from tractor.sim import (  # noqa: E402
    StageSim, circle_path, default_stage_anchors, simulate_tracking, static_path, waypoint_path,
)
from tractor.tracking import NoAdaptation, Tracker  # noqa: E402
from tractor.types import AnchorLayout  # noqa: E402

TARGET_M = 0.10  # SR 1.8.3: 95 % of errors within 10 cm
SETTLE_FRAMES = 10  # skip the first 1 s of each run while the new track converges


def blocked_a2(t, sim):
    """Someone stands in front of A2 from 10 s to 20 s (+60 cm range error)."""
    sim.nlos_anchors = {"A2": 0.6} if 10.0 <= t < 20.0 else {}


def flicker_blockage(t, sim):
    """Actors keep walking in front of different anchors, 3 s at a time."""
    anchor = ("A1", "A2", "A3", "MA")[int(t // 3) % 4]
    sim.nlos_anchors = {anchor: 0.4}


# name -> settings for one scenario:
#   path      true position over time (see tractor/sim.py)
#   duration  seconds to simulate
#   on_frame  optional hook(t, sim) called before each frame (blockages)
#   drop      optional probability that each reply is missed
SCENARIOS = {
    "standing still": dict(path=static_path(6.0, 4.0), duration=20.0),
    "walking a circle": dict(path=circle_path(7.5, 6.0, 3.0, 1.2), duration=30.0),
    "stop and go": dict(path=waypoint_path([(3, 3), (12, 3), (12, 9), (3, 9), (3, 3)], 1.5, 2.0), duration=35.0),
    "A2 blocked 10 s": dict(path=circle_path(7.5, 6.0, 3.0, 1.0), duration=30.0, on_frame=blocked_a2),
    "rotating blockage": dict(path=circle_path(7.5, 6.0, 4.0, 1.0), duration=30.0, on_frame=flicker_blockage),
    "20 % dropouts": dict(path=circle_path(7.5, 6.0, 3.0, 1.0), duration=30.0, drop=0.2),
}


def run(scenario: dict, seed: int, noise: float, adaptive: bool) -> np.ndarray:
    """Run one scenario once and return the per-frame position errors (m).

    Args:
        scenario: One entry of SCENARIOS.
        seed: Random seed for the simulator (same seed = same noise for both filters).
        noise: Line-of-sight ranging noise sigma (m).
        adaptive: True = adaptive EKF (rules from config), False = plain EKF.
    """
    anchors = default_stage_anchors()
    sim = StageSim(anchors, range_sigma_m=noise, drop_probability=scenario.get("drop", 0.0), seed=seed)
    # rules_factory=None -> the default adaptive rules; otherwise a plain EKF.
    tracker = Tracker(AnchorLayout(anchors), rules_factory=None if adaptive else (lambda: [NoAdaptation()]))
    errors = []
    for truth, record in simulate_tracking(sim, scenario["path"], scenario["duration"],
                                           on_frame=scenario.get("on_frame")):
        estimate = tracker.process(record)
        if estimate is not None:
            errors.append(math.dist((estimate.x, estimate.y), truth))
    return np.array(errors[SETTLE_FRAMES:])


def main() -> None:
    """Run every scenario with both filters and print one results line each."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--noise", type=float, default=0.03, help="ranging noise sigma (m)")
    parser.add_argument("--seeds", type=int, default=5, help="repeat each scenario with this many seeds")
    args = parser.parse_args()

    print(f"{'scenario':<20} {'filter':<9} {'mean':>7} {'95th pct':>9} {'max':>7}  target {TARGET_M * 100:.0f} cm")
    for name, scenario in SCENARIOS.items():
        for adaptive in (True, False):
            # Pool the errors from every seed, then summarize.
            errors = np.concatenate([run(scenario, s, args.noise, adaptive) for s in range(args.seeds)])
            p95 = np.percentile(errors, 95)
            verdict = "PASS" if p95 <= TARGET_M else "FAIL"
            print(f"{name:<20} {'adaptive' if adaptive else 'plain':<9} {errors.mean() * 100:6.1f}c "
                  f"{p95 * 100:8.1f}c {errors.max() * 100:6.1f}c  {verdict}")


if __name__ == "__main__":
    main()
