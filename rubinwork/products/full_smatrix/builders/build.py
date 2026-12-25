"""Build one ``full_smatrix`` variant: the mode directory, then the sensitivity matrix.

    python -m rubinwork.products.full_smatrix.builders.build --variant bend_zemax --stage modes
    python -m rubinwork.products.full_smatrix.builders.build --variant bend_zemax \\
        --stage smatrix --jobs 32

The modes stage takes about 2 min and runs on an interactive node. The sensitivity stage
traces 1 + ndof telescopes, 64 to 160 s each on one core, so it runs as a batch job
(``run_build.sbatch``). The manifest is written with the sensitivity matrix, so a build
enters the catalog complete or not at all. A build does not move the variant's
``current``; `rubinwork.products.catalog.set_current` does, by hand.
"""
import argparse
import datetime
import os
import pathlib
import subprocess
import sys

import numpy as np

from rubinwork.products import manifest
from rubinwork.smatrix import compute_smatrix

from .. import reader
from . import modes_im, modes_zemax

__all__ = ["data_dir", "build_modes", "build_smatrix", "main"]


def data_dir():
    """``$BATOID_RUBIN_DATA_DIR``: ``fea_legacy/``, which the telescope builder reads."""
    return pathlib.Path(os.environ.get("BATOID_RUBIN_DATA_DIR",
                                       compute_smatrix.DEFAULT_DATA_DIR))


def _git_commit(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_modes(variant, build, overwrite=False, workdir=None):
    """Write the build's ``bend/`` mode directory; returns it."""
    cfg = reader.variant_config(variant)
    bend = reader.build_dir(variant, build) / reader.BEND_SUBDIR
    if (bend / "bend.yaml").exists() and not overwrite:
        raise FileExistsError(f"{bend} exists; pass --overwrite")
    if cfg["modes"] == "im":
        counts = modes_im.build_modes(bend, data_dir())
    elif cfg["modes"] == "zemax":
        counts = modes_zemax.build_modes(bend, cfg, workdir)
    else:
        raise ValueError(f"unknown modes {cfg['modes']!r} for {variant}")
    print(f"wrote {bend}: {counts[0]} M1M3 + {counts[1]} M2 modes (count)")
    return bend


def build_smatrix(variant, build, jobs=1, overwrite=False):
    """Compute the sensitivity matrix of the build's modes and write the manifest."""
    cfg = reader.variant_config(variant)
    out = reader.build_dir(variant, build)
    bend = out / reader.BEND_SUBDIR
    if not (bend / "bend.yaml").exists():
        raise FileNotFoundError(f"{bend} has no bend.yaml; run --stage modes first")
    if (out / manifest.MANIFEST_NAME).exists() and not overwrite:
        raise FileExistsError(f"{out} is complete; pass --overwrite")
    band = cfg["band"]
    sens, (n_m1m3, n_m2) = compute_smatrix.compute(band, data_dir(), bend_dir=str(bend),
                                                   jobs=jobs)
    stem = reader.smatrix_name(sens.shape[2], band)
    np.save(out / f"{stem}.npy", sens)
    compute_smatrix.write_fits(out / f"{stem}.fits", sens, n_m1m3, n_m2, band)

    sources = {"fea_legacy": "Zenodo 8384326, in $BATOID_RUBIN_DATA_DIR",
               "batoid_rubin_data": str(data_dir())}
    if cfg["modes"] == "zemax":
        femap = os.environ.get("ZEMAX_FEMAP_DIR", cfg["zemax_femap"])
        sources["zemax_femap"] = {"path": femap, "git_commit": _git_commit(femap)}
    files = [f"{reader.BEND_SUBDIR}/{p.name}" for p in sorted(bend.iterdir()) if p.is_file()]
    conventions = {"coord_sys": compute_smatrix.BUILDER_KWARGS["dof_coord_system"],
                   "flip_m1m3_bending_modes": True, "flip_m2_bending_modes": True,
                   "dof_angle_units": "degree",
                   "ofc_y_sign_flip": list(compute_smatrix.OFC_Y_SIGN_FLIP),
                   "field_radius_deg": compute_smatrix.FIELD_RADIUS_DEG,
                   "rings": compute_smatrix.RINGS, "spokes": compute_smatrix.SPOKES,
                   "jmax": compute_smatrix.JMAX, "kmax": compute_smatrix.KMAX}
    manifest.write(out, product=reader.PRODUCT, variant=variant, build=build,
                   config={**cfg, "variant": variant, "smatrix": conventions},
                   files=files + [f"{stem}.npy", f"{stem}.fits"],
                   extra={"sources": sources,
                          "modes": {"n_m1m3": n_m1m3, "n_m2": n_m2,
                                    "ndof": int(sens.shape[2])}})
    print(f"wrote {out / stem}.npy, shape {sens.shape}")
    return out


def main(argv=None):
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, choices=reader.variants())
    p.add_argument("--build", default=None, help="build name; default today's date")
    p.add_argument("--stage", choices=("modes", "smatrix", "all"), default="all")
    p.add_argument("--jobs", type=int, default=1, help="processes for the sensitivity stage")
    p.add_argument("--workdir", default=None,
                   help="keep the ZEMAX intermediates here (bend_zemax); default temporary")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    build = a.build or datetime.date.today().strftime("%Y%m%d")
    if a.stage in ("modes", "all"):
        build_modes(a.variant, build, a.overwrite, a.workdir)
    if a.stage in ("smatrix", "all"):
        build_smatrix(a.variant, build, a.jobs, a.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
