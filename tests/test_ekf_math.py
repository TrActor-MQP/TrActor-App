"""EKF math, checked directly against the textbook equations (no hardware needed).

    predict:  x <- f(x),  P <- F P F^T + Q * dt / T
    update:   y = z - h(x),  S = H P H^T + R,  K = P H^T S^-1,
              x <- x + K y,  P <- (I - K H) P

Noise values here are PLACEHOLDERS (see dummy_cfg): the real Q, R and IMU
biases can't be measured until the boards exist. The tests check that both
process noise (Q) and sensor noise (R) enter the math, and that the filter is
statistically consistent when its Q and R match the noise actually present.
"""

import numpy as np
import pytest

from tractor.config import EKFConfig
from tractor.tracking import ekf as ekf_mod
from tractor.tracking.ekf import EKF, F_fn, H_imu_fn, H_uwb_fn, f_fn, h_imu_fn, h_uwb_fn, wrap
from tractor.types import AnchorCoordinates

ANCHORS = AnchorCoordinates({"MA": (0.0, 0.0), "A1": (10.0, 0.0), "A2": (10.0, 8.0), "A3": (0.0, 8.0)})
IDS = ("MA", "A1", "A2", "A3")
T = 0.1   # superframe period (s)


def dummy_cfg(**overrides) -> EKFConfig:
    """PLACEHOLDER noise: stand-ins until Q / R / biases are measured on hardware."""
    cfg = EKFConfig()
    cfg.q_diag = [1e-6, 1e-6, 1e-4, 1e-3, 1e-3, 1e-2, 1e-2, 1e-3]   # per superframe
    cfg.range_sigma_m = 0.05
    cfg.imu_accel_sigma_mps2 = 0.05
    cfg.imu_gyro_sigma_rps = 0.005
    cfg.superframe_period_s = T
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def dummy_P0() -> np.ndarray:
    """PLACEHOLDER initial covariance [x, y, theta, vx, vy, ax, ay, w]."""
    return np.diag([0.05**2, 0.05**2, 0.1**2, 0.2**2, 0.2**2, 0.3**2, 0.3**2, 0.1**2])


def make_ekf(cfg=None, x0=None, P0=None) -> EKF:
    """A filter that is already running (skips start / trilateration)."""
    x0 = np.array([4.0, 3.0, 0.7, 0.8, -0.3, 0.2, 0.1, 0.3]) if x0 is None else x0
    f = EKF(x0, dummy_P0() if P0 is None else P0, ANCHORS, cfg or dummy_cfg())
    f.started = True
    return f


def true_ranges(state, ids=IDS) -> dict[str, float]:
    return {a: float(np.hypot(state[0] - ANCHORS.xy(a)[0], state[1] - ANCHORS.xy(a)[1])) for a in ids}


def spy_corrections(f: EKF) -> list:
    """Record (z, h, H, R, prior P) of every correction the filter makes."""
    calls = []
    orig = f._correct

    def spy(z, h, H, R):
        calls.append((z.copy(), h.copy(), H.copy(), R.copy(), f.sigma.copy()))
        orig(z, h, H, R)

    f._correct = spy   # type: ignore[method-assign]
    return calls


def num_jacobian(fn, x, eps=1e-6):
    x = np.asarray(x, float)
    cols = []
    for i in range(x.size):
        d = np.zeros_like(x)
        d[i] = eps
        cols.append((fn(x + d) - fn(x - d)) / (2 * eps))
    return np.column_stack(cols)


RNG_STATES = [np.random.default_rng(s).uniform([1, 1, -np.pi, -2, -2, -3, -3, -2],
                                                [9, 7, np.pi, 2, 2, 3, 3, 2]) for s in range(5)]


# ---------------------------------------------------------------- models and Jacobians

@pytest.mark.parametrize("state", RNG_STATES)
@pytest.mark.parametrize("dt", [0.1, 0.3, 0.9])
def test_F_is_jacobian_of_f(state, dt):
    assert np.allclose(F_fn(state, dt), num_jacobian(lambda s: f_fn(s, dt), state), atol=1e-6)


@pytest.mark.parametrize("state", RNG_STATES)
def test_H_uwb_and_H_imu_are_jacobians(state):
    for a in IDS:
        p = ANCHORS.xy(a)
        assert np.allclose(H_uwb_fn(state, p), num_jacobian(lambda s: h_uwb_fn(s, p), state), atol=1e-6)
    assert np.allclose(H_imu_fn(state), num_jacobian(h_imu_fn, state), atol=1e-9)


def test_motion_model_is_constant_acceleration_in_body_frame():
    # heading 90 deg: body "forward" accel pushes the tag along world +y
    s = np.array([1.0, 2.0, np.pi / 2, 0.5, 0.0, 2.0, 0.0, 0.4])
    n = f_fn(s, 0.5)
    assert n[0] == pytest.approx(1.0 + 0.5 * 0.5)                # x: v dt, no x accel
    assert n[1] == pytest.approx(2.0 + 2.0 * 0.5**2 / 2)         # y: a dt^2 / 2
    assert n[3] == pytest.approx(0.5) and n[4] == pytest.approx(1.0)
    assert n[2] == pytest.approx(np.pi / 2 + 0.2)                # theta += w dt
    assert list(n[5:]) == pytest.approx([2.0, 0.0, 0.4])         # accel, yaw rate held


def test_wrap():
    assert wrap(np.pi + 0.1) == pytest.approx(-np.pi + 0.1)
    assert wrap(-np.pi - 0.1) == pytest.approx(np.pi - 0.1)
    assert wrap(0.3) == pytest.approx(0.3)


# ---------------------------------------------------------------- predict (process noise Q)

@pytest.mark.parametrize("dt", [0.1, 0.2, 0.7])
def test_predict_matches_textbook_and_scales_Q_with_dt(dt):
    f = make_ekf()
    x0, P0 = f.x.copy(), f.sigma.copy()
    f.predict(dt)
    F = F_fn(x0, dt)
    Q = np.diag(dummy_cfg().q_diag) * dt / T
    assert np.allclose(f.x, f_fn(x0, dt))
    assert np.allclose(f.sigma, F @ P0 @ F.T + Q)


def test_predict_adds_process_noise_even_with_zero_uncertainty():
    f = make_ekf(P0=np.zeros((8, 8)))
    f.predict(T)
    assert np.allclose(f.sigma, np.diag(dummy_cfg().q_diag))     # only Q is left


def test_uncertainty_grows_without_measurements():
    f = make_ekf()
    traces = []
    for _ in range(20):
        f.predict(T)
        traces.append(np.trace(f.sigma))
    assert all(b > a for a, b in zip(traces, traces[1:]))


# ---------------------------------------------------------------- update (sensor noise R)

def textbook_update(x, P, ranges, imu, cfg):
    """Independent, written-out version of the joint range + IMU correction."""
    z, h, H = [], [], []
    for a, r in ranges.items():
        ax_, ay_ = ANCHORS.xy(a)
        d = np.hypot(x[0] - ax_, x[1] - ay_)
        z.append(r); h.append(d)
        H.append([(x[0] - ax_) / d, (x[1] - ay_) / d, 0, 0, 0, 0, 0, 0])
    bias = [cfg.imu_bias_ax_mps2, cfg.imu_bias_ay_mps2, cfg.imu_bias_w_rps]
    for i, idx in enumerate((5, 6, 7)):
        z.append(imu[i]); h.append(x[idx] + bias[i])
        row = [0.0] * 8; row[idx] = 1.0; H.append(row)
    z, h, H = np.array(z), np.array(h), np.array(H)
    R = np.diag([cfg.range_sigma_m**2] * len(ranges)
                + [cfg.imu_accel_sigma_mps2**2] * 2 + [cfg.imu_gyro_sigma_rps**2])
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    xn = x + K @ (z - h)
    xn[2] = wrap(xn[2])
    return xn, (np.eye(8) - K @ H) @ P


def test_joint_update_matches_textbook():
    cfg = dummy_cfg(imu_bias_ax_mps2=0.02, imu_bias_ay_mps2=-0.01, imu_bias_w_rps=0.003)
    f = make_ekf(cfg)
    x0, P0 = f.x.copy(), f.sigma.copy()
    ranges = {a: r + d for (a, r), d in zip(true_ranges(x0 + [0.04, -0.03, 0, 0, 0, 0, 0, 0]).items(),
                                            (0.01, -0.02, 0.0, 0.015))}
    imu = [0.35, 0.05, 0.28]
    f.update(ranges, imu)
    xe, Pe = textbook_update(x0, P0, ranges, imu, cfg)
    assert np.allclose(f.x, xe) and np.allclose(f.sigma, Pe)


def test_R_is_block_diagonal_range_then_imu_noise():
    cfg = dummy_cfg()
    f = make_ekf(cfg)
    calls = spy_corrections(f)
    f.update(true_ranges(f.x), [0.2, 0.1, 0.3])
    z, h, H, R, _ = calls[0]
    assert H.shape == (7, 8) and z.shape == h.shape == (7,)
    assert np.allclose(R, np.diag([0.05**2] * 4 + [0.05**2, 0.05**2, 0.005**2]))


def test_uwb_only_update_uses_range_noise_only():
    f = make_ekf()
    calls = spy_corrections(f)
    f.update(true_ranges(f.x, ("MA", "A1", "A3")), None)
    assert np.allclose(calls[0][3], np.eye(3) * 0.05**2)


def test_joint_equals_sequential_with_same_linearization():
    """Same packet, two ways: stacked once, or ranges then IMU. Equal for block-diagonal R."""
    a, b = make_ekf(), make_ekf()
    ranges = true_ranges(a.x + [0.03, 0.02, 0, 0, 0, 0, 0, 0])
    imu = [0.4, -0.1, 0.25]
    a.update(ranges, imu)
    b.update(ranges, None)
    b.update({}, imu)
    assert np.allclose(a.x, b.x, atol=1e-10) and np.allclose(a.sigma, b.sigma, atol=1e-12)


def test_imu_bias_is_removed():
    truth_imu = np.array([0.3, -0.2, 0.1])
    bias = np.array([0.05, -0.04, 0.01])
    plain = make_ekf(dummy_cfg())
    biased = make_ekf(dummy_cfg(imu_bias_ax_mps2=bias[0], imu_bias_ay_mps2=bias[1], imu_bias_w_rps=bias[2]))
    plain.update({}, truth_imu)
    biased.update({}, truth_imu + bias)
    assert np.allclose(plain.x, biased.x)


def test_update_never_increases_uncertainty():
    f = make_ekf()
    for imu in (None, [0.2, 0.1, 0.3]):
        before = np.diag(f.sigma).copy()
        f.update(true_ranges(f.x), imu)
        assert np.all(np.diag(f.sigma) <= before + 1e-15)


@pytest.mark.parametrize("which", ["range", "imu"])
def test_larger_sensor_noise_means_smaller_correction(which):
    moves = []
    for sigma in (0.01, 0.05, 0.2, 1.0):
        key = "range_sigma_m" if which == "range" else "imu_accel_sigma_mps2"
        f = make_ekf(dummy_cfg(**{key: sigma}))
        x0 = f.x.copy()
        if which == "range":
            f.update(true_ranges(x0 + [0.1, 0.1, 0, 0, 0, 0, 0, 0]), None)
            moves.append(np.hypot(*(f.x[:2] - x0[:2])))
        else:
            f.update({}, [x0[5] + 0.5, x0[6] + 0.5, x0[7]])
            moves.append(np.hypot(*(f.x[5:7] - x0[5:7])))
    assert all(b < a for a, b in zip(moves, moves[1:]))


def test_larger_process_noise_means_more_trust_in_measurements():
    """Steady-state filter with more Q keeps more uncertainty -> larger gain."""
    gains = []
    for scale in (0.1, 1.0, 10.0):
        cfg = dummy_cfg(q_diag=[q * scale for q in dummy_cfg().q_diag])
        f = make_ekf(cfg, x0=np.array([4.0, 3.0, 0, 0, 0, 0, 0, 0]))
        for _ in range(100):                       # converge on a still tag
            f.predict(T)
            f.update(true_ranges(f.x), [0, 0, 0])
        f.predict(T)
        x0 = f.x.copy()
        f.update(true_ranges(x0 + [0.1, 0, 0, 0, 0, 0, 0, 0]), [0, 0, 0])
        gains.append(f.x[0] - x0[0])
    assert gains[0] < gains[1] < gains[2]


def test_gating_drops_only_the_outlier_rows():
    f = make_ekf()
    calls = spy_corrections(f)
    r = true_ranges(f.x)
    r["A2"] += 2.0                               # NLOS: way past nlos_threshold_m
    f.update(r, [0.2, 0.1, 0.3])
    assert f.rejected == ["A2"]
    assert calls[0][0].shape == (6,)             # 3 ranges + 3 IMU


def test_empty_update_changes_nothing():
    f = make_ekf()
    x0, P0 = f.x.copy(), f.sigma.copy()
    f.update({}, None)
    assert np.array_equal(f.x, x0) and np.array_equal(f.sigma, P0)


# ---------------------------------------------------------------- statistical consistency

def simulate_nis(q_scale_filter=1.0, r_scale_filter=1.0, runs=20, steps=150, seed=0):
    """Truth follows the filter's own model with noise Q; sensors have noise R.

    Returns mean NIS (innovation y^T S^-1 y) per measurement row and mean
    position NEES. A consistent filter gives NIS ~ 1 per row and NEES ~ 2.
    The filter's Q / R can be scaled away from the truth to show both matter.
    """
    rng = np.random.default_rng(seed)
    true_cfg = dummy_cfg(nlos_threshold_m=1e9)
    Q = np.diag(true_cfg.q_diag)
    sig_r, sig_a, sig_g = true_cfg.range_sigma_m, true_cfg.imu_accel_sigma_mps2, true_cfg.imu_gyro_sigma_rps
    filt_cfg = dummy_cfg(nlos_threshold_m=1e9,
                         q_diag=[q * q_scale_filter for q in true_cfg.q_diag],
                         range_sigma_m=sig_r * np.sqrt(r_scale_filter),
                         imu_accel_sigma_mps2=sig_a * np.sqrt(r_scale_filter),
                         imu_gyro_sigma_rps=sig_g * np.sqrt(r_scale_filter))
    nis, rows, nees = 0.0, 0, []
    P0 = dummy_P0()
    for _ in range(runs):
        x0 = np.array([5.0, 4.0, 0.3, 0.5, 0.2, 0.0, 0.0, 0.1])
        truth = x0 + rng.multivariate_normal(np.zeros(8), P0)
        f = make_ekf(filt_cfg, x0=x0, P0=P0)
        calls = spy_corrections(f)
        for _ in range(steps):
            truth = f_fn(truth, T) + rng.multivariate_normal(np.zeros(8), Q)
            ranges = {a: r + rng.normal(0, sig_r) for a, r in true_ranges(truth).items()}
            imu = truth[5:8] + rng.normal(0, [sig_a, sig_a, sig_g])
            f.process(T, ranges, imu)
            e = f.x[:2] - truth[:2]
            nees.append(e @ np.linalg.solve(f.sigma[:2, :2], e))
        for z, h, H, R, P in calls[10:]:          # skip the settling-in frames
            y = z - h
            nis += y @ np.linalg.solve(H @ P @ H.T + R, y)
            rows += len(z)
    return nis / rows, float(np.mean(nees))


def test_filter_is_consistent_when_Q_and_R_match_reality():
    nis, nees = simulate_nis()
    assert 0.85 < nis < 1.15     # chi-square: ~1 per measurement row
    assert 1.5 < nees < 2.6      # chi-square with 2 dof (x, y)


def test_dropping_process_noise_makes_filter_overconfident():
    nis, _ = simulate_nis(q_scale_filter=1e-4)
    assert nis > 1.5


def test_underestimating_sensor_noise_makes_filter_overconfident():
    nis, _ = simulate_nis(r_scale_filter=0.25)
    assert nis > 1.5


def test_overestimating_noise_makes_filter_underconfident():
    nis, _ = simulate_nis(q_scale_filter=10, r_scale_filter=4)
    assert nis < 0.6


def test_covariance_stays_symmetric_positive_definite():
    rng = np.random.default_rng(3)
    f = make_ekf(dummy_cfg(nlos_threshold_m=1e9))
    truth = f.x.copy()
    for k in range(3000):                         # 5 minutes at 10 Hz
        truth = f_fn(truth, T)
        truth[5:8] = 0.95 * truth[5:8] + rng.normal(0, [0.1, 0.1, 0.05])
        truth[3:5] = np.clip(truth[3:5], -1.5, 1.5)
        truth[0:2] = np.clip(truth[0:2], 1, 9)
        ids = IDS if k % 7 else ("MA", "A2")       # sometimes only 2 anchors
        ranges = {a: r + rng.normal(0, 0.05) for a, r in true_ranges(truth, ids).items()}
        f.process(T, ranges, truth[5:8] + rng.normal(0, [0.05, 0.05, 0.005]))
        P = f.sigma
        assert np.all(np.isfinite(f.x)) and np.all(np.isfinite(P))
    assert np.allclose(P, P.T, atol=1e-12)
    assert np.linalg.eigvalsh((P + P.T) / 2).min() > 0


def test_module_uses_config_noise_not_hardcoded_values():
    cfg = dummy_cfg(range_sigma_m=0.07, imu_accel_sigma_mps2=0.3, imu_gyro_sigma_rps=0.02,
                    q_diag=[1, 2, 3, 4, 5, 6, 7, 8])
    f = make_ekf(cfg)
    assert np.allclose(f.Q, np.diag([1, 2, 3, 4, 5, 6, 7, 8]))
    assert np.allclose(f.R_imu, np.diag([0.09, 0.09, 0.0004]))
    assert f.r_uwb == 0.07
    assert ekf_mod.MIN_RANGE_M > 0
