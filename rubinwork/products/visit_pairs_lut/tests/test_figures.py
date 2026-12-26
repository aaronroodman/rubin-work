"""Tests for the visit_pairs_lut figures: the call signature studies rely on, and the
head-to-tail chaining of per-bin slopes."""

import inspect

import numpy as np
import pandas as pd

from rubinwork.products.visit_pairs_lut import figures


def test_every_figure_takes_variant_and_out_dir_as_keywords():
    figs = [f for n, f in vars(figures).items() if n.startswith("fig_") and callable(f)]
    assert len(figs) == 13
    for f in figs:
        params = inspect.signature(f).parameters
        assert list(params) == ["variant", "out_dir"], f.__name__
        assert all(p.kind is p.KEYWORD_ONLY for p in params.values()), f.__name__


def test_chain_curve_integrates_slopes_from_the_anchor():
    """Two 10 deg bins, slopes 1 and 2 per deg, errors 0.1 and 0.2 per deg."""
    slopes = pd.DataFrame({"quantity": ["q", "q"], "lo": [30, 40], "hi": [40, 50],
                           "slope": [1.0, 2.0], "err": [0.1, 0.2]})
    val, err = figures.chain_curve(slopes, "q", np.array([30.0, 45.0, 50.0]), 50.0)
    np.testing.assert_allclose(val, [-30.0, -10.0, 0.0])
    np.testing.assert_allclose(err, [np.hypot(1.0, 2.0), 1.0, 0.0])
