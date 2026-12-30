"""`build_efd_db.build_night` refetches a done base group that a derived group needs."""
import pandas as pd

from rubinwork.products.value_added.builders import build_efd_db as B


def _run(monkeypatch, groups, done):
    calls = []

    def fetcher(name):
        def fn(spine, ctx):
            for need in B.DERIVED_INPUTS.get(name, ()):
                assert need in ctx, f'{name} ran without {need}'
            ctx[name] = True
            calls.append(name)
            return None
        return fn

    spine = pd.DataFrame({'visit_id': [1], 'day_obs': [20251116], 'seq_num': [1]})
    monkeypatch.setattr(B, 'visit_spine', lambda cdb, d: spine)
    monkeypatch.setattr(B, 'FETCHERS', {g: (fetcher(g), False) for g in groups})
    monkeypatch.setattr(B.efd_db, 'upsert_visits', lambda con, df, g=None: 0)
    monkeypatch.setattr(B.efd_db, 'log_fetch', lambda *a, **k: None)
    B.build_night(None, None, None, 20251116, groups,
                  done={(20251116, g) for g in done}, verbose=False)
    return calls


def test_resume_refetches_base_groups_of_a_pending_derived_group(monkeypatch):
    calls = _run(monkeypatch, ['trim', 'lut', 'camera', 'tweak', 'hexhist'],
                 done=['trim', 'lut', 'camera'])
    assert calls == ['trim', 'lut', 'tweak', 'hexhist']


def test_resume_skips_base_groups_when_derived_groups_are_done(monkeypatch):
    calls = _run(monkeypatch, ['trim', 'lut', 'tweak', 'hexhist'],
                 done=['trim', 'lut', 'tweak', 'hexhist'])
    assert calls == []
    calls = _run(monkeypatch, ['trim', 'lut', 'tweak', 'hexhist'],
                 done=['trim', 'lut', 'hexhist'])
    assert calls == ['trim', 'tweak']
