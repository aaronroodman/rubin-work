"""A new ``fam_tables`` build that reuses another build and refetches the hexapod LUT.

For a change in how the hexapod LUT (``lut_dof0..9``) is filled, and nothing else. The
build:

1. hard-links ``donuts.parquet`` from the source build and copies ``provenance.yaml``;
2. refetches the LUT with `rubinwork.common.dof_telemetry.fetch_hexapod_lut_for_visits`
   (EFD and ConsDB, so an interactive node, not a batch node);
3. copies ``visits.parquet`` and ``fits.parquet`` with ``lut_dof0..9`` replaced in place,
   joined on (``day_obs``, ``seq_num``); every other column is copied unchanged;
4. writes the manifest, recording the source build as an input.

Run from the repo root::

    python -m rubinwork.products.fam_tables.builders.refresh_hexlut \\
        --variant danish_1_2 --source 20261025b --build 20270101
"""

import argparse
import os
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rubinwork.products import catalog
from rubinwork.products.fam_tables import reader
from rubinwork.products.fam_tables.builders.run_attach_telemetry import (
    HEXLUT_COLS, _close_efd, _visit_keys)
from rubinwork.products.fam_tables.write_manifest import write as write_manifest

KEYS = ["day_obs", "seq_num"]


def replace_columns(src, dst, new):
    """Copy a per-visit parquet, replacing the columns of `new` in place.

    Parameters
    ----------
    src, dst : `pathlib.Path`
        Source and output parquet files.
    new : `pandas.DataFrame`
        ``day_obs``, ``seq_num`` and the replacement columns, one row per visit. A visit
        of `src` missing from `new` gets NaN.

    Returns
    -------
    n_rows : `int`
        Rows written.
    """
    table = pq.read_table(str(src))
    if table.num_rows == 0:
        pq.write_table(table, str(dst))
        return 0
    cols = [c for c in new.columns if c not in KEYS]
    keys = table.select(KEYS).to_pandas()
    vals = keys.merge(new, on=KEYS, how="left", validate="many_to_one")
    for c in cols:
        arr = pa.array(vals[c].to_numpy(dtype=float))
        i = table.schema.get_field_index(c)
        if i < 0:
            raise ValueError(f"{src}: no column {c!r} to replace")
        table = table.set_column(i, pa.field(c, pa.float64()), arr)
    pq.write_table(table, str(dst))
    return table.num_rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variant", required=True)
    p.add_argument("--source", required=True, help="build to copy")
    p.add_argument("--build", required=True, help="name of the new build")
    p.add_argument("--efd", default="usdf_efd")
    p.add_argument("--consdb-url", default="auto")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    from astropy.table import QTable
    from rubinwork.common.dof_telemetry import fetch_hexapod_lut_for_visits
    from rubinwork.common.telemetry_clients import make_consdb_client, make_efd_client

    src = reader.build_dir(args.variant, args.source)
    out = reader.build_dir(args.variant, args.build)
    if not catalog.is_complete(src):
        raise SystemExit(f"{src} is not a complete build")
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite")
    (out / "_work" / "logs").mkdir(parents=True, exist_ok=True)

    keys = _visit_keys(src / "visits.parquet")
    if keys.duplicated(KEYS).any():
        raise SystemExit(f"{src / 'visits.parquet'}: duplicate (day_obs, seq_num)")
    cdb = make_consdb_client(args.consdb_url)
    efd = make_efd_client(args.efd)
    try:
        lut, info = fetch_hexapod_lut_for_visits(
            QTable.from_pandas(keys), efd_client=efd, consdb_client=cdb,
            consdb_url=args.consdb_url)
    finally:
        _close_efd(efd)
    new = keys[KEYS].copy()
    for k, c in enumerate(HEXLUT_COLS):
        new[c] = np.asarray(lut[:, k], dtype=float)
    print(f"hexlut: {info.get('n_lut')} of {len(keys)} visits with all 10 axes")
    for hexapod, src in (info.get("source") or {}).items():
        kinds, counts = np.unique(np.asarray(src, dtype=str), return_counts=True)
        print(f"  {hexapod} source (visits): "
              + ", ".join(f"{k} {n}" for k, n in zip(kinds, counts)))

    donuts = out / "donuts.parquet"
    if donuts.exists():
        donuts.unlink()
    os.link(src / "donuts.parquet", donuts)
    if (src / "provenance.yaml").exists():
        shutil.copy2(src / "provenance.yaml", out / "provenance.yaml")
    for name in ("visits.parquet", "fits.parquet"):
        n = replace_columns(src / name, out / name, new)
        print(f"{name}: {n} rows, {len(HEXLUT_COLS)} columns replaced")

    src_manifest = catalog.manifest(reader.PRODUCT, args.variant, args.source)
    options = dict((src_manifest.get("config") or {}).get("build_options") or {})
    options.update({"builder": "refresh_hexlut", "hexlut_from": args.source,
                    "hexlut_fill": "compensatedPosition - uncompensatedPosition as of "
                                   "obs_start; 0 while compensation is off"})
    path = write_manifest(args.variant, build=args.build, build_options=options,
                          inputs={"fam_tables": f"{args.variant}@{args.source}"})
    print(f"manifest: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
