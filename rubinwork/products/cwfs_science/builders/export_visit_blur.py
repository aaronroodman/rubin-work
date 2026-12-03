"""Export per-visit intra- and extra-focal corner wavefront sensor (CWFS) blur as an
astropy Table in Parquet, for sharing outside rubin-work.

One row per visit: ``day_obs``, ``seq_num``, ``blur_intra`` and ``blur_extra`` (arcsec).
Each blur is the median, over the corner CCDs of that side (SW1 intra-focal, SW0
extra-focal; up to 4), of the CCD's ``blur_median``: the median Danish blur of its donuts
passing the ``cwfs_science`` quality cut. Masked when no CCD on that side has a value;
visits with neither side are left out.

Command line::

    python -m rubinwork.products.cwfs_science.builders.export_visit_blur \\
        --variant d13-blitz_rso1071 --out wfs/output/cwfs_blur/d13_blitz_visit_blur.parquet

Read it with ``astropy.table.Table.read(path)``; the units and descriptions come back.
"""

import argparse
import pathlib

import astropy.units as u
from astropy.table import Table

from rubinwork.products import catalog, cwfs_science

__all__ = ["visit_blur", "main"]

SIDES = {-1: "blur_intra", 0: "blur_extra"}


def visit_blur(variant, build=catalog.CURRENT):
    """Per-visit median corner blur, intra- and extra-focal.

    Parameters
    ----------
    variant : `str`
        ``cwfs_science`` variant, e.g. ``d13-blitz_rso1071``.
    build : `str`, optional
        Build name; the current build by default.

    Returns
    -------
    table : `astropy.table.Table`
        Columns ``day_obs``, ``seq_num``, ``blur_intra`` and ``blur_extra`` (arcsec),
        sorted by ``day_obs`` and ``seq_num``.
    """
    build = catalog.path(cwfs_science.PRODUCT, variant, build).name
    ccd = cwfs_science.load_table("ccd_visits", variant, build=build)
    wide = (ccd.groupby(["day_obs", "seq_num", "wfs_offset"])["blur_median"].median()
            .unstack("wfs_offset").rename(columns=SIDES)
            .reindex(columns=list(SIDES.values())).reset_index())
    wide = wide.dropna(subset=list(SIDES.values()), how="all")
    wide = wide.sort_values(["day_obs", "seq_num"]).reset_index(drop=True)

    t = Table.from_pandas(wide)
    t["day_obs"] = t["day_obs"].astype("int32")
    t["seq_num"] = t["seq_num"].astype("int32")
    t["day_obs"].description = "Observing night, YYYYMMDD (UTC date of time minus 12 h)"
    t["seq_num"].description = "Exposure sequence number within the night"
    for col, side, half in (("blur_intra", "intra", "SW1"), ("blur_extra", "extra", "SW0")):
        t[col].unit = u.arcsec
        t[col].description = (f"Median over the {side}-focal corner CCDs ({half}) of each "
                              "CCD's median Danish donut blur (FWHM)")
    t.meta.update({
        "source": f"rubin-work cwfs_science product, variant {variant}, build {build}",
        "processing": "Danish 1.3 blitz unpaired corner wavefront, v3.14 pupil model "
                      "(RSO-1071 science reprocessing)",
    })
    return t


def main(argv=None):
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variant", default="d13-blitz_rso1071")
    p.add_argument("--build", default=catalog.CURRENT)
    p.add_argument("--out", type=pathlib.Path, required=True)
    a = p.parse_args(argv)
    t = visit_blur(a.variant, a.build)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.write(a.out, format="parquet", overwrite=True)
    print(f"{a.out}: {len(t)} visits, day_obs {t['day_obs'].min()}-{t['day_obs'].max()}")


if __name__ == "__main__":
    main()
