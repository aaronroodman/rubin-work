"""Build one ``cwfs_visit_blur`` variant from its pinned ``cwfs_science`` build.

Reads ``ccd_visits`` (one row per visit per corner CCD) and writes ``visit_blur.parquet``,
one row per visit; the columns are described in `rubinwork.products.cwfs_visit_blur.reader`.
The manifest records the ``cwfs_science`` build as the input. A build does not move the
variant's ``current``; `rubinwork.products.catalog.set_current` does, by hand.

Command line::

    python -m rubinwork.products.cwfs_visit_blur.builders.build --variant d13-blitz_rso1071
"""
import argparse
import datetime
import sys

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.table import Table

from rubinwork.products import cwfs_science, manifest

from .. import reader

__all__ = ["SIDES", "visit_table", "build", "main"]

SIDES = {-1: "blur_intra", 0: "blur_extra"}
"""``wfs_offset`` of each side: -1 is intra-focal (SW1), 0 extra-focal (SW0)."""

INFO = ["day_obs", "seq_num", "band", "mjd", "alt", "az", "science_program",
        "observation_reason"]
ZERNIKES = (4, 11, 22)

DESCRIPTIONS = {
    "visit": ("", "Visit id"),
    "day_obs": ("", "Observing night, YYYYMMDD (UTC date of time minus 12 h)"),
    "seq_num": ("", "Exposure sequence number within the night"),
    "band": ("", "Filter band"),
    "mjd": ("d", "Visit time, MJD (TAI)"),
    "alt": ("deg", "Telescope altitude"),
    "az": ("deg", "Telescope azimuth"),
    "science_program": ("", "Science program"),
    "observation_reason": ("", "Observation reason"),
    "blur_intra": ("arcsec", "Median over the intra-focal corner CCDs (SW1) of each CCD's "
                             "median Danish donut blur (FWHM)"),
    "blur_extra": ("arcsec", "Median over the extra-focal corner CCDs (SW0) of each CCD's "
                             "median Danish donut blur (FWHM)"),
    "blur_diff": ("arcsec", "Median over corner rafts of the SW1 - SW0 blur, rafts with "
                            "min_donuts on both CCDs"),
    "blur_mean": ("arcsec", "Median over the same rafts of the SW1, SW0 mean blur"),
    "n_rafts": ("", "Corner rafts in blur_diff"),
    "z4_mean": ("um", "Mean over the same rafts' CCDs of measured minus intrinsic Z4, OCS"),
    "z11_mean": ("um", "Mean over the same rafts' CCDs of measured minus intrinsic Z11, OCS"),
    "z22_mean": ("um", "Mean over the same rafts' CCDs of measured minus intrinsic Z22, OCS"),
}


def visit_table(ccd, min_donuts):
    """Per-visit blur from a ``cwfs_science`` ``ccd_visits`` table.

    Parameters
    ----------
    ccd : `pandas.DataFrame`
        ``ccd_visits``: one row per visit per corner CCD, with ``raft``, ``wfs_offset``,
        ``n_quality``, ``blur_median`` (arcsec) and the OCS Zernike medians (um).
    min_donuts : `int`
        Quality-cut donuts both CCDs of a raft need for the raft to enter ``blur_diff``.

    Returns
    -------
    table : `pandas.DataFrame`
        One row per visit, sorted by ``visit``; columns in the reader's docstring.
    """
    info = ccd.groupby("visit")[INFO].first()
    sides = (ccd.groupby(["visit", "wfs_offset"])["blur_median"].median()
             .unstack("wfs_offset").rename(columns=SIDES)
             .reindex(columns=list(SIDES.values())))

    good = ccd[ccd["n_quality"] >= min_donuts].copy()
    for j in ZERNIKES:
        good[f"dev_z{j}"] = good[f"zk_OCS_median_z{j}"] - good[f"zk_intrinsic_OCS_median_z{j}"]
    p = (good.pivot_table(index=["visit", "raft"], columns="wfs_offset", values="blur_median")
         .reindex(columns=list(SIDES)).dropna())
    raft = pd.DataFrame({"diff": p[-1] - p[0], "mean": 0.5 * (p[-1] + p[0])}).reset_index()
    g = raft.groupby("visit")
    paired = pd.DataFrame({"blur_diff": g["diff"].median(), "blur_mean": g["mean"].median(),
                           "n_rafts": g.size()})
    # The Zernike means use the same rafts as the blur difference.
    keep = good.merge(raft[["visit", "raft"]], on=["visit", "raft"])
    zk = keep.groupby("visit")[[f"dev_z{j}" for j in ZERNIKES]].mean()
    zk.columns = [f"z{j}_mean" for j in ZERNIKES]

    v = info.join(sides).join(paired).join(zk)
    v["n_rafts"] = v["n_rafts"].fillna(0).astype("int64")
    return v.reset_index().sort_values("visit").reset_index(drop=True)


def _as_table(v, variant, source):
    t = Table.from_pandas(v)
    # NaN, not a mask: a masked column is written as a value and a ``.mask`` column,
    # which pandas reads as two columns.
    for col in t.colnames:
        if hasattr(t[col], "mask") and t[col].dtype.kind == "f":
            t[col] = t[col].filled(np.nan)
    for col, (unit, text) in DESCRIPTIONS.items():
        if unit:
            t[col].unit = u.Unit(unit)
        t[col].description = text
    t.meta.update({"product": reader.PRODUCT, "variant": variant, "source": source})
    return t


def build(variant, build_name=None, overwrite=False):
    """Write one build; returns its directory.

    Raises
    ------
    `FileExistsError`
        If the build directory already exists and `overwrite` is false.
    """
    cfg = reader.variant_config(variant)
    src_variant, src_build = cfg["cwfs_science"].split("@")
    build_name = build_name or datetime.date.today().strftime("%Y%m%d")
    out = reader.build_dir(variant, build_name)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists; pass another --build or --overwrite")
    out.mkdir(parents=True, exist_ok=True)

    ccd = cwfs_science.load_table("ccd_visits", src_variant, build=src_build)
    v = visit_table(ccd, int(cfg["min_donuts"]))
    source = f"rubin-work cwfs_science product, variant {src_variant}, build {src_build}"
    _as_table(v, variant, source).write(out / reader.TABLE_FILE, overwrite=True)
    manifest.write(out, product=reader.PRODUCT, variant=variant, build=build_name,
                   config={**cfg, "variant": variant},
                   inputs={cwfs_science.PRODUCT: cfg["cwfs_science"]},
                   files=[reader.TABLE_FILE])
    return out


def main(argv=None):
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, action="append",
                   help="repeat for several variants")
    p.add_argument("--build", default=None, help="build name; default today's date")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    for variant in a.variant:
        print(f"wrote {build(variant, a.build, a.overwrite)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
