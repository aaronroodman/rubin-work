import numpy as np

from rubinwork.products import fam_covariance as fc
from rubinwork.common.covariance import robust_cov
from rubinwork.products.fam_covariance.builders.build_fam_covariance import long_tables


def test_variants():
    assert fc.variants() == ["d14s-T614", "d12-T614", "d13-T614"]
    cfg = fc.variant_config("d14s-T614")
    assert cfg["fam_variant"] == "d14-sparse" and cfg["k_max"] == 6


def test_robust_cov_recovers_a_gaussian_covariance():
    rng = np.random.default_rng(0)
    true = np.array([[1.0, 0.6, 0.0], [0.6, 2.0, -0.5], [0.0, -0.5, 0.5]])
    z = rng.multivariate_normal(np.zeros(3), true, size=20000)
    assert np.allclose(robust_cov(z), true, atol=0.06)


def test_long_tables_round_trip():
    labels = [(1, 4), (1, 5), (2, 4)]
    C = np.array([[4.0, 1.0, 0.0], [1.0, 1.0, 0.2], [0.0, 0.2, 9.0]])
    terms, cov = long_tables("ie", "OCS", labels, C, 10, np.zeros(3))
    assert list(terms.sigma_um) == [2.0, 1.0, 3.0]
    assert len(cov) == 6
    row = cov[(cov.k_a == 1) & (cov.j_a == 4) & (cov.k_b == 1) & (cov.j_b == 5)]
    assert np.isclose(row["corr"].iloc[0], 0.5)
