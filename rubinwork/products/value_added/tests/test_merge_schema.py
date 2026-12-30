"""`merge_db_shards` upgrades the main schema before merging and warns on shard-only columns."""
import duckdb
import pandas as pd

from rubinwork.products.value_added import reader as efd_db
from rubinwork.products.value_added.builders import merge_db_shards as M

ROW = {'visit_id': [2025111600001], 'day_obs': [20251116], 'seq_num': [1],
       'obs_start': ['2025-11-17T01:00:00'], 'cum_hex_dz_um': [12.5]}


def _db(path):
    con = efd_db.open_db(str(path), readonly=False, create=True)
    efd_db.create_schema(con)
    return con


def test_column_missing_from_main_is_added_and_merged(tmp_path):
    main, shard = tmp_path / 'main.duckdb', tmp_path / 'shard.duckdb'
    # A main database from before the hexhist group existed.
    con = duckdb.connect(str(main))
    con.execute('CREATE TABLE visit_telemetry (visit_id BIGINT PRIMARY KEY, '
                'day_obs INTEGER, seq_num INTEGER, obs_start VARCHAR)')
    con.close()
    con = _db(shard)
    efd_db.upsert_visits(con, pd.DataFrame(ROW), 'hexhist')
    con.close()
    M.main(['--shards', str(shard), '--db', str(main)])
    con = efd_db.open_db(str(main), readonly=True)
    assert con.execute('SELECT cum_hex_dz_um FROM visit_telemetry').fetchone()[0] == 12.5
    con.close()


def test_shard_only_column_is_reported(tmp_path, capsys):
    main, shard = tmp_path / 'main.duckdb', tmp_path / 'shard.duckdb'
    _db(main).close()
    con = _db(shard)
    efd_db.upsert_visits(con, pd.DataFrame(ROW), 'hexhist')
    con.execute('ALTER TABLE visit_telemetry ADD COLUMN not_in_schema DOUBLE')
    con.close()
    M.main(['--shards', str(shard), '--db', str(main)])
    assert 'WARNING visit_telemetry: shard has 1 column(s)' in capsys.readouterr().out
