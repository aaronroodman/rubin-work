import numpy as np

from rubinwork.common.covariance import nearest_psd_cov
from rubinwork.products import ogk_covariance as pc


def test_variants():
    assert pc.variants() == ["d14s-T614", "d13-T614", "d12-T614", "d13ai-T614"]
    assert pc.variant_config("d13ai-T614")["cwfs_variant"] == "d13ai-T614"


def test_nearest_psd_cov_keeps_variances_and_is_positive_definite():
    s = np.array([1.0, 2.0, 0.5])
    R = np.array([[1.0, 0.9, -0.7], [0.9, 1.0, 0.6], [-0.7, 0.6, 1.0]])  # indefinite
    assert np.linalg.eigvalsh(R).min() < 0
    C = R * np.outer(s, s)
    P, _ = nearest_psd_cov(C, eig_floor=0.01)
    assert np.allclose(np.diag(P), s ** 2)
    assert np.linalg.eigvalsh(P / np.outer(s, s)).min() >= 0.01 - 1e-9


def test_nearest_psd_cov_leaves_a_valid_matrix_alone():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6))
    C = A @ A.T + 6 * np.eye(6)
    P, _ = nearest_psd_cov(C, eig_floor=1e-4)
    assert np.allclose(P, C, atol=1e-8)


def test_ogk_cov_is_positive_definite_and_recovers_gaussian():
    from rubinwork.common.covariance import ogk_cov
    rng = np.random.default_rng(2)
    true = np.array([[4.0, 1.2, 0.0], [1.2, 1.0, -0.3], [0.0, -0.3, 0.25]])
    z = rng.multivariate_normal(np.zeros(3), true, size=20000)
    C = ogk_cov(z)
    assert np.linalg.eigvalsh(C).min() > 0
    assert np.allclose(np.diag(C), np.diag(true), rtol=0.05)
    s = np.sqrt(np.diag(C))
    st = np.sqrt(np.diag(true))
    assert np.allclose(C / np.outer(s, s), true / np.outer(st, st), atol=0.03)
