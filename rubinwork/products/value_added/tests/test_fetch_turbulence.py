"""`build_efd_db.fetch_turbulence` raises on a failed EFD query instead of storing NaN."""
import pandas as pd
import pytest

from rubinwork.products.value_added.builders import build_efd_db as B


class _FailingClient:
    async def select_time_series(self, *a, **k):
        raise ConnectionError('EFD down')


def test_failed_query_raises(monkeypatch):
    monkeypatch.setattr(B, 'make_efd_client', lambda: _FailingClient())
    spine = pd.DataFrame({'visit_id': [1], 'day_obs': [20251116], 'seq_num': [1],
                          'obs_start': ['2025-11-17T01:00:00'], 'mjd': [61000.04]})
    with pytest.raises(ConnectionError):
        B.fetch_turbulence(spine, {})
