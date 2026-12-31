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


def test_hexhist_takes_trim_from_the_inputs_db(tmp_path, monkeypatch):
    from rubinwork.products.value_added import reader as efd_db

    con = efd_db.open_db(str(tmp_path / 'main.duckdb'), readonly=False, create=True)
    efd_db.create_schema(con)
    efd_db.upsert_visits(con, pd.DataFrame({
        'visit_id': [2, 1], 'day_obs': [20251116] * 2, 'seq_num': [2, 1],
        'obs_start': ['2025-11-17T01:01:00', '2025-11-17T01:00:00'],
        'dof5': [20.0, 10.0]}), 'trim')
    seen = {}

    def hexhist(spine, ctx):
        seen['dz'] = ctx['trim'][:, 5].tolist()
        assert 'lut' in ctx
        return None

    spine = pd.DataFrame({'visit_id': [1, 2], 'day_obs': [20251116] * 2, 'seq_num': [1, 2]})
    monkeypatch.setattr(B, 'visit_spine', lambda cdb, d: spine)
    monkeypatch.setattr(B, 'FETCHERS', {'lut': (lambda s, c: c.update(lut=1) or None, False),
                                        'hexhist': (hexhist, False)})
    monkeypatch.setattr(B.efd_db, 'upsert_visits', lambda con, df, g=None: 0)
    monkeypatch.setattr(B.efd_db, 'log_fetch', lambda *a, **k: None)
    B.build_night(None, None, None, 20251116, ['lut', 'hexhist'], verbose=False,
                  inputs_con=con)
    con.close()
    assert seen['dz'] == [10.0, 20.0]
