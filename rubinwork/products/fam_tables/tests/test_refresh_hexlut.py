import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rubinwork.products.fam_tables.builders.refresh_hexlut import replace_columns


def test_replace_columns_in_place(tmp_path):
    src = tmp_path / "src.parquet"
    dst = tmp_path / "dst.parquet"
    frame = pd.DataFrame({"day_obs": [20250101, 20250101, 20250102],
                          "seq_num": [5, 3, 1],
                          "lut_dof5": [1.0, 2.0, 3.0],
                          "other": ["a", "b", "c"]})
    table = pa.Table.from_pandas(frame, preserve_index=False)
    table = table.replace_schema_metadata({**table.schema.metadata, b"note": b"kept"})
    pq.write_table(table, str(src))
    new = pd.DataFrame({"day_obs": [20250101, 20250101],
                        "seq_num": [3, 5],
                        "lut_dof5": [20.0, 50.0]})

    assert replace_columns(src, dst, new) == 3
    out = pq.read_table(str(dst))
    assert out.column_names == ["day_obs", "seq_num", "lut_dof5", "other"]
    assert out.schema.metadata[b"note"] == b"kept"
    got = out.column("lut_dof5").to_numpy()
    np.testing.assert_array_equal(got[:2], [50.0, 20.0])
    assert np.isnan(got[2])
    assert out.column("other").to_pylist() == ["a", "b", "c"]
