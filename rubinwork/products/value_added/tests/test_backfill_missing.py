"""`backfill_commanded_vmodes` counts a row missing only its Trim v-modes as missing."""
import pandas as pd

from rubinwork.products.value_added import reader as efd_db
from rubinwork.products.value_added.builders import backfill_commanded_vmodes as B


def test_row_with_lut_but_no_trim_is_missing(tmp_path):
    con = efd_db.open_db(str(tmp_path / 'db.duckdb'), readonly=False, create=True)
    efd_db.create_schema(con)
    con.execute("INSERT INTO state_variant (variant_id, scheme, ofc_config_version) "
                "VALUES ('v', '50_34', 'v13')")
    con.execute("INSERT INTO optical_state (visit_id, variant_id, v_modes_lut, v_modes_trim) "
                "VALUES (1, 'v', [0.1, 0.2], NULL), (2, 'v', [0.1, 0.2], [0.3, 0.4]), "
                "(3, 'v', [0.1, 0.2], ['nan'::DOUBLE, 0.0])")
    efd_db.upsert_visits(con, pd.DataFrame({
        'visit_id': [1, 2, 3], 'day_obs': [20251116] * 3, 'seq_num': [1, 2, 3],
        'obs_start': ['2025-11-17T01:00:00'] * 3, 'lut_dof0': [1.0] * 3}), 'lut')
    rows = B.missing_counts(con)
    con.close()
    assert [(r[0], r[3], r[4]) for r in rows] == [('v', 2, 2)]
