"""The ``bend_zemax`` mode set: Josh Meyers' ZEMAX pipeline, run with the variant's flags.

Per mirror, three of the scripts in ``zemax/`` (see its README): ``*_match_forces.py``
fits the FEA unit-load cases to the ZEMAX bending-mode forces, ``*_decompose_sag.py``
splits each mode's sag into Zernikes plus a grid, and ``*_format_for_batoid.py`` writes
the ``bend`` directory files and the forces. The intermediates (about 500 MB) go to a
work directory, a temporary one unless one is given.
"""
import os
import pathlib
import subprocess
import sys
import tempfile

import asdf

from .bendset import pad_modes, write_bend_yaml

__all__ = ["SCRIPTS", "commands", "build_modes"]

SCRIPTS = pathlib.Path(__file__).with_name("zemax")


def commands(cfg, outdir):
    """The six script calls, in order, as argument lists run in the work directory."""
    femap = os.environ.get("ZEMAX_FEMAP_DIR", cfg["zemax_femap"])
    py = sys.executable

    def call(script, *args):
        return [py, str(SCRIPTS / script), *map(str, args)]

    grid = ("--jmax", cfg["jmax"], "--ngrid", cfg["ngrid"])
    return [
        call("M1M3_match_forces.py", "--indir", femap, "--M1ptt", cfg["M1ptt"],
             "--M3ptt", cfg["M3ptt"], "M1M3_NASTRAN.asdf"),
        call("M1M3_decompose_sag.py", "--input", "M1M3_NASTRAN.asdf", *grid,
             "M1M3_decomposition.asdf"),
        call("M1M3_format_for_batoid.py", "--input", "M1M3_decomposition.asdf",
             "--outdir", outdir, "--nkeep", cfg["nkeep_m1m3"], "--swap", cfg["swap_m1m3"],
             "--do_forces"),
        call("M2_match_forces.py", "--indir", femap, "--M2ptt", cfg["M2ptt"], "M2_sag.asdf"),
        call("M2_decompose_sag.py", "--input", "M2_sag.asdf", *grid, "M2_decomposition.asdf"),
        call("M2_format_for_batoid.py", "--input", "M2_decomposition.asdf",
             "--outdir", outdir, "--nkeep", cfg["nkeep_m2"], "--swap", cfg["swap_m2"],
             "--do_forces"),
    ]


def _radii(workdir):
    """Each mirror's Zernike (R_inner, R_outer), m, as the decomposition fit them."""
    radii = {}
    for name, mirrors in (("M1M3_decomposition.asdf", ("M1", "M3")),
                          ("M2_decomposition.asdf", ("M2",))):
        with asdf.open(pathlib.Path(workdir) / name) as af:
            for m in mirrors:
                radii[m] = (float(af[m]["zk"]["R_inner"]), float(af[m]["zk"]["R_outer"]))
    return radii


def build_modes(outdir, cfg, workdir=None):
    """Write the ``bend_zemax`` mode directory.

    Parameters
    ----------
    outdir : `str` or `pathlib.Path`
        The mode directory to write.
    cfg : `dict`
        The variant's ``variants.yaml`` entry.
    workdir : `str` or `pathlib.Path`, optional
        Where to keep the intermediates; a temporary directory by default.

    Returns
    -------
    n_m1m3, n_m2 : `int`
        Mode counts.
    """
    outdir = pathlib.Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        work = pathlib.Path(workdir or tmp)
        work.mkdir(parents=True, exist_ok=True)
        for cmd in commands(cfg, outdir):
            print("+", " ".join(cmd[1:]), flush=True)
            subprocess.run(cmd, cwd=work, check=True)
        radii = _radii(work)
    n_m1m3, n_m2 = int(cfg["nkeep_m1m3"]), int(cfg["nkeep_m2"])
    pad_modes(outdir, "M2", n_m1m3)
    write_bend_yaml(outdir, radii, n_m1m3, n_m2)
    return n_m1m3, n_m2
