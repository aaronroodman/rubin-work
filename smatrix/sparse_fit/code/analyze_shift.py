"""Which image position Danish's fitted shift follows, per DOF and fit set.

Reads the ``shift_dof_NN.npz`` files of a ``refit_shift.py`` run. Per configuration and
DOF, the change per step (k = +1 less k = −1, over 2) of the Danish position (chief +
50 µm per arcsec × fitted shift) against the traced chief ray, G-tilt, Z-tilt and template
centre, µm of image. Writes ``shift_summary.npz`` and ``danish_shift.pdf`` into run
``<date>_shift_analysis``.

Run from ``smatrix/sparse_fit/code``::

    python analyze_shift.py --run 20261222_refit_shift --date 20261222
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from refit_images import OUT_ROOT
from rubinwork.common import study_run

DOF_NAMES = (["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry",
              "Cam dz", "Cam dx", "Cam dy", "Cam rx", "Cam ry"]
             + [f"M1M3 B{i}" for i in range(1, 21)] + [f"M2 B{i}" for i in range(1, 21)])
GROUPS = {"hexapods": slice(0, 10), "M1M3 bending": slice(10, 30), "M2 bending": slice(30, 50)}


def rms(v, axis=0):
    """RMS of the vector length over `axis`."""
    return np.sqrt(np.nanmean(np.sum(v ** 2, -1), axis))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="20261222_refit_shift")
    ap.add_argument("--date", default=None)
    a = ap.parse_args(argv)
    src = Path(OUT_ROOT) / a.run
    d0 = np.load(src / "shift_dof_00.npz")
    fsets = list(d0["fit_sets"])
    measures = list(d0["measures"])
    names = d0["name"]
    kind = np.array(["fam" if n.startswith("fam_") else ("cwfs" if "_x" in n else "check")
                     for n in names])
    n, nf, nm = len(names), len(fsets), len(measures)
    dan = np.full((50, n, nf, 2), np.nan)      # Danish position change per step, µm
    tr = np.full((50, n, nm, 2), np.nan)       # traced positions change per step, µm
    nominal = np.full((50, n, nf, 2), np.nan)  # Danish − chief at k = 0, µm
    roll = []
    for dof in range(50):
        d = np.load(src / f"shift_dof_{dof:02d}.npz")
        assert list(d["name"]) == list(names)
        pos, sh, u = d["pos"], d["shift"], float(d["um_per_arcsec"])
        dpos = pos[:, None, :, 0] + u * sh                       # chief + shift: (n, nf, 3, 2)
        dan[dof] = (dpos[:, :, 2] - dpos[:, :, 0]) / 2
        tr[dof] = (pos[:, 2] - pos[:, 0]) / 2
        nominal[dof] = u * sh[:, :, 1]
        roll.append(d["roll_shift"])
    roll = np.array(roll)                                        # (50, 2 nf, 2) arcsec

    ref = tr[:, :, measures.index("centroid")]
    diff = {(fs, m): rms(dan[:, :, f] - tr[:, :, i], 1)
            for f, fs in enumerate(fsets) for i, m in enumerate(measures)}
    size = rms(ref, 1)
    fsdiff = {fs: rms(dan[:, :, f] - dan[:, :, fsets.index("dense21")], 1)
              for f, fs in enumerate(fsets) if fs != "dense21"}
    bykind = {(fs, k): rms(dan[:, kind == k, f] - tr[:, kind == k, measures.index("ztilt")], 1)
              for f, fs in enumerate(fsets) for k in ("fam", "cwfs", "check")}

    run = study_run("smatrix/sparse_fit", "shift_analysis", date=a.date)
    np.savez(run.path / "shift_summary.npz", name=names, kind=kind, fit_sets=fsets,
             measures=measures, danish_per_step=dan, traced_per_step=tr,
             nominal_offset=nominal, roll_shift=roll, gtilt_rms=size,
             **{f"diff_{fs}_{m}": v for (fs, m), v in diff.items()},
             **{f"fsdiff_{fs}": v for fs, v in fsdiff.items()})

    with PdfPages(run.path / "danish_shift.pdf") as pdf:
        L = ["Danish fitted shift against traced image positions, scan donuts (r band)",
             f"run {a.run}: {n} configurations (FAM every 6th point both sides, CWFS every "
             "2nd, 26 check), 50 DOF, k = ±1 scan step", "",
             "rms over configurations of |Danish − measure| change per step, µm of image; "
             "max over the DOF group",
             f"{'fit set':10s}{'measure':10s}" + "".join(f"{g:>16s}" for g in GROUPS)]
        for fs in fsets:
            for m in measures:
                L.append(f"{fs:10s}{m:10s}" + "".join(
                    f"{np.nanmax(diff[(fs, m)][s]):16.3f}" for s in GROUPS.values()))
        L.append(f"{'':10s}{'|G-tilt|':10s}" + "".join(
            f"{np.nanmax(size[s]):16.3f}" for s in GROUPS.values()))
        L += ["", "fit set against dense21, rms |Danish change per step|, µm; max over group"]
        for fs, v in fsdiff.items():
            L.append(f"{fs:20s}" + "".join(f"{np.nanmax(v[s]):16.3f}" for s in GROUPS.values()))
        L += ["", "Danish − Z-tilt by configuration kind, µm per step; max over group"]
        for (fs, k), v in bykind.items():
            L.append(f"{fs + ' ' + k:20s}" + "".join(f"{np.nanmax(v[s]):16.3f}"
                                                     for s in GROUPS.values()))
        r = roll.reshape(50, nf, 2, 2)
        L += ["", "stamp rolled +1 binned pixel (0.4 arcsec): fitted shift change, arcsec, "
              "median over the 50 first configurations",
              *[f"{fs:10s} +column: dx {np.median(r[:, f, 0, 0]):+.3f} dy "
                f"{np.median(r[:, f, 0, 1]):+.3f};  +row: dx {np.median(r[:, f, 1, 0]):+.3f} "
                f"dy {np.median(r[:, f, 1, 1]):+.3f}" for f, fs in enumerate(fsets)],
              "", "Danish − chief ray at k = 0, µm, median over configurations: " +
              ", ".join(f"{fs} ({np.nanmedian(nominal[:, :, f, 0]):+.2f}, "
                        f"{np.nanmedian(nominal[:, :, f, 1]):+.2f})"
                        for f, fs in enumerate(fsets))]
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.03, 0.97, "\n".join(L), va="top", family="monospace", fontsize=7.5)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(nf, 1, figsize=(11, 3.2 * nf), sharex=True, sharey=True)
        for ax, fs in zip(axs, fsets):
            for m in measures:
                ax.semilogy(np.arange(50), diff[(fs, m)], "o-", ms=3, label=f"Danish − {m}")
            ax.semilogy(np.arange(50), size, "k--", label="|G-tilt| shift")
            ax.set_title(f"Danish fitted position against traced positions, fit set {fs}",
                         fontsize=9)
            ax.set_ylabel("rms per step (µm)")
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=7, ncol=5)
        axs[-1].set_xticks(np.arange(50))
        axs[-1].set_xticklabels(DOF_NAMES, rotation=90, fontsize=6)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print(run.path)


if __name__ == "__main__":
    main()
