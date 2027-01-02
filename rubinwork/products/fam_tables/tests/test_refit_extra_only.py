import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rubinwork.products.fam_tables.builders.refit_build import EXTRA_ONLY_COLUMNS, stack_lists, write_extra_only

NOLL = [4, 5, 6, 11, 14]


def _table(seq, n, rng):
    cols = {"day_obs": pa.array([20260315] * n), "seq_num": pa.array([seq] * n)}
    for c in EXTRA_ONLY_COLUMNS:
        intra, extra = rng.normal(size=(n, len(NOLL))), rng.normal(size=(n, len(NOLL)))
        cols[c] = pa.array(list(0.5 * (intra + extra)), pa.list_(pa.float64()))
        cols[f"{c}_intra"] = pa.array(list(intra), pa.list_(pa.float64()))
        cols[f"{c}_extra"] = pa.array(list(extra), pa.list_(pa.float64()))
    return pa.table(cols)


def test_listed_terms_come_from_extra_and_the_rest_is_unchanged(tmp_path):
    rng = np.random.default_rng(0)
    src, out = tmp_path / "src.parquet", tmp_path / "out.parquet"
    with pq.ParquetWriter(src, _table(1, 5, rng).schema) as w:
        for seq in (1, 2):
            w.write_table(_table(seq, 5, rng))
    write_extra_only(src, out, NOLL, [11])
    a, b = pq.ParquetFile(src), pq.ParquetFile(out)
    assert b.num_row_groups == a.num_row_groups
    k = NOLL.index(11)
    for g in range(a.num_row_groups):
        s, o = a.read_row_group(g), b.read_row_group(g)
        for c in EXTRA_ONLY_COLUMNS:
            new, old, ext = stack_lists(o[c]), stack_lists(s[c]), stack_lists(s[f"{c}_extra"])
            np.testing.assert_array_equal(new[:, k], ext[:, k])
            keep = [i for i in range(len(NOLL)) if i != k]
            np.testing.assert_array_equal(new[:, keep], old[:, keep])
            np.testing.assert_array_equal(stack_lists(o[f"{c}_intra"]), stack_lists(s[f"{c}_intra"]))


def test_unknown_noll_is_refused(tmp_path):
    src = tmp_path / "src.parquet"
    pq.write_table(_table(1, 3, np.random.default_rng(1)), src)
    with pytest.raises(ValueError):
        write_extra_only(src, tmp_path / "out.parquet", NOLL, [22])
