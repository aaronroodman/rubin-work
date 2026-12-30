"""`build_m1m3_thermal_r2` reads its exposure list from ``--telemetry-db`` in a shard."""
import pandas as pd
import pytest

from rubinwork.products.value_added import reader as efd_db
from rubinwork.products.value_added.builders import build_m1m3_thermal_r2 as B


def _db(path, n_visits):
    con = efd_db.open_db(str(path), readonly=False, create=True)
    efd_db.create_schema(con)
    if n_visits:
        efd_db.upsert_visits(con, pd.DataFrame({
            'visit_id': [2025111600001 + i for i in range(n_visits)],
            'day_obs': [20251116] * n_visits,
            'seq_num': [1 + i for i in range(n_visits)],
            'obs_start': [f'2025-11-17T01:0{i}:00' for i in range(n_visits)]}))
    con.close()
    return str(path)


@pytest.fixture
def no_efd(monkeypatch):
    async def no_terms(client, start, end, time_bin=30):
        return None
    monkeypatch.setattr(B.r2lib, 'ThermocoupleAnalysis', object())
    monkeypatch.setattr(B.r2lib, 'r2_terms_for_span', no_terms)
    monkeypatch.setattr(B, 'make_efd_client', lambda: None)


def test_shard_reads_exposures_from_telemetry_db(tmp_path, no_efd):
    main = _db(tmp_path / 'main.duckdb', 3)
    shard = _db(tmp_path / 'shard.duckdb', 0)
    B.main(['--day-obs', '20251116', '--db', shard, '--telemetry-db', main, '--quiet'])
    con = efd_db.open_db(shard, readonly=True)
    assert con.execute('SELECT count(*) FROM m1m3_thermal_r2').fetchone()[0] == 3
    con.close()


def test_empty_exposure_source_is_refused(tmp_path, no_efd):
    shard = _db(tmp_path / 'shard.duckdb', 0)
    with pytest.raises(SystemExit):
        B.main(['--day-obs', '20251116', '--db', shard, '--quiet'])
