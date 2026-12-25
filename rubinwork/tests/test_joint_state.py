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
