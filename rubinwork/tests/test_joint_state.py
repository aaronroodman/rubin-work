import numpy as np

from rubinwork import joint_state as JS


def _model(n_dof=22, n_rows=60, seed=3):
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.5, 2.0, n_dof)
    V, _ = np.linalg.qr(rng.normal(size=(n_dof, n_dof)))
    A = rng.normal(size=(n_rows, n_dof))
    Q = np.zeros((2, n_dof))
    Q[:, :10] = rng.normal(size=(2, 10))
    C = np.diag(rng.uniform(0.5, 2.0, n_rows)) * 0.05 ** 2
    return A, Q, w, V, C


def test_project_is_identity_on_kept_span():
    A, Q, w, V, C = _model()
    jr = JS.JointRecovery(A, Q, w, V, C, n_modes=14)
    x = (w[:, None] * V[:, :14] @ np.random.default_rng(0).normal(size=(14, 4))).T
    np.testing.assert_allclose(jr.project(x), x, atol=1e-10)


def test_recover_noise_free_gives_minus_state():
    A, Q, w, V, C = _model()
    jr = JS.JointRecovery(A, Q, w, V, C, n_modes=14)
    x = (w[:, None] * V[:, :14] @ np.random.default_rng(1).normal(size=(14, 3))).T
    dev, resid = jr.recover(-x @ A.T, x @ Q.T)
    np.testing.assert_allclose(dev, -x, atol=1e-10)
    np.testing.assert_allclose(resid, 0.0, atol=1e-10)


def test_epoch_cut_removes_epoch_medians():
    dp = np.array([[1.0, 2.0], [1.2, 2.1], [10.0, 20.0], [10.1, 20.3]])
    dp_c, good, zero = JS.epoch_cut(dp, ["a", "a", "b", "b"], cut_nmad=5.0)
    np.testing.assert_allclose(zero["a"], [1.1, 2.05])
    np.testing.assert_allclose(np.median(dp_c[2:], axis=0), 0.0, atol=1e-12)
    assert good.all()


def test_azimuth_terms_take_azimuth_not_el_rot():
    rng = np.random.default_rng(5)
    n = 4000
    el, az, rot = rng.uniform(25, 85, n), rng.uniform(0, 360, n), rng.uniform(-80, 80, n)
    night = rng.integers(0, 20, n)
    A = np.deg2rad(az)
    az_true = 5.0 * np.cos(A) - 3.0 * np.sin(2 * A) * np.sin(np.deg2rad(el))
    elrot = 0.002 * (el - 60) * rot + 0.1 * rot
    offs = rng.normal(0, 2, 20)[night]
    dp = np.column_stack([az_true + elrot + offs + rng.normal(0, 0.3, n), elrot])
    part, coeffs = JS.azimuth_terms(dp, el, az, rot, night)
    np.testing.assert_allclose(part[:, 0], az_true, atol=0.1)
    assert np.abs(part[:, 1]).max() < 0.1
    assert abs(coeffs["xel"]["cosA"][0] - 5.0) < 0.1


ZK = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]


def test_corner_ccs_rotation_matches_frames():
    from rubinwork.common import frames

    c = np.random.default_rng(2).normal(size=48)
    pairs = JS.spin_pairs(ZK)
    for t in (-63.0, 0.0, 47.0):
        got = JS.corner_ccs_rotate(c, [t], ZK)[0]
        for k in range(4):
            v = np.zeros(29)
            for p, (ia, ib, _m) in enumerate(pairs):
                v[ZK[ia]], v[ZK[ib]] = c[(k * 6 + p) * 2], c[(k * 6 + p) * 2 + 1]
            o = frames.ccs_to_ocs_zk(v, t)
            spin = {ZK[i] for ia, ib, _m in pairs for i in (ia, ib)}
            want = [o[j] if j in spin else 0.0 for j in ZK]
            np.testing.assert_allclose(got[k * 15:(k + 1) * 15], want, atol=1e-12)


def test_fit_corner_ccs_recovers_a_planted_term():
    rng = np.random.default_rng(4)
    A, Q, w, V, C = _model(n_dof=10)
    jr = JS.JointRecovery(A, Q, w, V, C, n_modes=10)
    n = 3000
    theta = rng.uniform(-80, 80, n)
    c_true = rng.normal(0, 0.3, 48)
    dev = rng.normal(0, 50, (n, 10))
    z = dev @ A.T + JS.corner_ccs_rotate(c_true, theta, ZK) + rng.normal(0, 0.01, (n, 60))
    dp = -dev @ Q.T + rng.normal(0, 0.1, (n, 2))
    pair_ids = np.column_stack([np.arange(0, n - 1, 2), np.arange(1, n, 2)])
    fit = JS.fit_corner_ccs(jr, z, dp, theta, pair_ids, ZK)
    np.testing.assert_allclose(fit["c"], c_true, atol=0.02)


def test_mode_columns_default_is_leading_modes():
    assert JS.mode_columns(4) == [0, 1, 2, 3]
    assert JS.mode_columns(10, [1, 2, 3, 4, 5, 6, 7, 9, 10]) == [0, 1, 2, 3, 4, 5, 6, 8, 9]


def test_modes_list_equal_to_leading_modes_changes_nothing():
    A, Q, w, V, C = _model(n_dof=10)
    a = JS.JointRecovery(A, Q, w, V, C, n_modes=7)
    b = JS.JointRecovery(A, Q, w, V, C, n_modes=10, modes=range(1, 8))
    np.testing.assert_allclose(a.M, b.M, atol=1e-12)


def test_dropped_mode_is_absent_and_kept_span_recovered():
    A, Q, w, V, C = _model(n_dof=10)
    keep = [1, 2, 3, 4, 5, 6, 7, 9, 10]
    jr = JS.JointRecovery(A, Q, w, V, C, n_modes=10, modes=keep)
    x8 = (w * V[:, 7])[None, :]
    dev, _ = jr.recover(-x8 @ A.T, x8 @ Q.T)
    np.testing.assert_allclose(((dev / w) @ V)[:, 7], 0.0, atol=1e-10)
    cols = JS.mode_columns(10, keep)
    x = (w[:, None] * V[:, cols] @ np.random.default_rng(2).normal(size=(len(cols), 3))).T
    dev, resid = jr.recover(-x @ A.T, x @ Q.T)
    np.testing.assert_allclose(dev, -x, atol=1e-10)
