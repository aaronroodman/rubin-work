"""The m1m3_support group: raise bookkeeping and the column specification."""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "builders"))
import build_efd_db  # noqa: E402
from rubinwork.products.value_added import reader  # noqa: E402


def _states(pairs):
    t = pd.to_datetime([p[0] for p in pairs], utc=True)
    return pd.Series([p[1] for p in pairs], index=t)


def test_raise_carries_through_active_engineering_and_ends_at_lowering():
    s = _states([("2025-01-01T00:00", 5), ("2025-01-01T00:01", 6), ("2025-01-01T00:05", 7),
                 ("2025-01-01T01:00", 11), ("2025-01-01T02:00", 7), ("2025-01-01T03:00", 8),
                 ("2025-01-01T03:05", 5)])
    r = build_efd_db.m1m3_raise_table(s)
    raised = pd.Timestamp("2025-01-01T00:05", tz="UTC")
    assert r.isna().tolist() == [True, True, False, False, False, True, True]
    assert (r.dropna() == raised).all()


def test_active_without_its_raise_in_the_window_has_no_raise_time():
    s = _states([("2025-01-01T00:00", 7), ("2025-01-01T01:00", 11)])
    assert build_efd_db.m1m3_raise_table(s).isna().all()


def test_engineering_raise_opens_a_session():
    s = _states([("2025-01-01T00:00", 9), ("2025-01-01T00:01", 10), ("2025-01-01T00:04", 11)])
    r = build_efd_db.m1m3_raise_table(s)
    assert r.iloc[-1] == pd.Timestamp("2025-01-01T00:04", tz="UTC")


def test_every_field_has_a_mean_and_an_rms_column():
    names = {c[0] for c in reader.group_columns("m1m3_support")}
    for _topic, (short, _src, fields) in reader.M1M3_SUPPORT_FIELDS.items():
        assert f"m1m3_{short}_n_samp" in names
        for _f, stem, _s, _u in fields:
            assert stem in names and f"{stem}_rms" in names
    assert "m1m3_support" in reader.GROUP_ORDER
    assert "m1m3_support" in build_efd_db.FETCHERS
