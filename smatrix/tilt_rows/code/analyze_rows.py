"""Z2/Z3 rows from the position trace: slopes, linearity, measure and donut/star checks.

Reads the ``dof_NN.npz`` files of a ``trace_rows.py`` run and writes, into a new run
``<date>_rows``:

- ``rows.npz``: per configuration and DOF the image-position slopes (µm of image per DOF
  unit: µm, or deg for tilts) for the donut measures (chief, centroid, Z-tilt, template)
  and the in-focus star (chief, centroid, Z-tilt); and the field fit (kmax 30) of the
  side-averaged FAM slopes as matrix rows j = 2, 3 in the stored-S convention (µm of
  wavefront per DOF unit, ΔZ = S·d with d the ts_ofc DOF), shape (31, 2, 50) per measure.
- ``tilt_rows.pdf``: summary, checks and field maps.

Run from the repository root::

    python smatrix/tilt_rows/code/analyze_rows.py --trace 20261222_trace --date 20261222
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork.common import study_run
from rubinwork.common.utils import repo_root
from rubinwork.products.lut_astrometry import load_table
from rubinwork.smatrix.field_fit import N_DOF, N_FIELD, field_basis

ARCSEC_PER_UM = 0.02
DOF_NAMES = (["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry",
              "Cam dz", "Cam dx", "Cam dy", "Cam rx", "Cam ry"]
             + [f"M1M3 B{i}" for i in range(1, 21)] + [f"M2 B{i}" for i in range(1, 21)])
DOF_UNIT = ["µm" if i not in (3, 4, 8, 9) else "deg" for i in range(N_DOF)]


def load_trace(path):
    """Stack the per-DOF trace files: slopes (n, 50, measure, 2) for donut and star."""
    d0 = np.load(path / "dof_00.npz")
    n = len(d0["index"])
    donut = np.full((n, N_DOF, 4, 2), np.nan)
    star = np.full((n, N_DOF, 3, 2), np.nan)
    check = {"donut": np.full((n, N_DOF, 5, 4, 2), np.nan), "step": np.zeros(N_DOF)}
    for dof in range(N_DOF):
        d = np.load(path / f"dof_{dof:02d}.npz")
        s = float(d["step"])
        donut[:, dof] = (d["donut"][:, 3] - d["donut"][:, 1]) / (2 * s)
        star[:, dof] = (d["focus"][:, 3] - d["focus"][:, 1]) / (2 * s)
        check["donut"][:, dof] = d["donut"]
        check["step"][dof] = s
    meta = {k: d0[k] for k in ("name", "thx", "thy", "side", "kind", "instrument")}
    cal = d0["z2_calibration"]
    if cal[0, 0] > 0:
        # Trace written with the OPD-screen sign: Z-tilt = chief − |cal|·zrel, not +.
        cal = -cal
        for a in (donut, star):
            a[:, :, 2] = 2 * a[:, :, 0] - a[:, :, 2]
        check["donut"][..., 2, :] = 2 * check["donut"][..., 0, :] - check["donut"][..., 2, :]
    return donut, star, check, meta, cal


def rel_rms(a, ref, axis=0):
    """RMS over field of |a − ref| over RMS of |ref|, per DOF; dimensionless."""
    num = np.sqrt(np.nanmean(np.sum((a - ref) ** 2, -1), axis))
    den = np.sqrt(np.nanmean(np.sum(ref ** 2, -1), axis))
    return num / den


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", default="20261222_trace")
    ap.add_argument("--date", default=None)
    a = ap.parse_args(argv)

    tpath = repo_root() / "smatrix/tilt_rows/output" / a.trace
    donut, star, check, m, cal = load_trace(tpath)
    run = study_run("smatrix/tilt_rows", "rows", date=a.date)
    kind, side = m["kind"], m["side"]
    fi = (kind == "fam") & (side == "intra")
    fe = (kind == "fam") & (side == "extra")
    assert np.allclose(m["thx"][fi], m["thx"][fe]) and np.allclose(m["thy"][fi], m["thy"][fe])
    thx, thy = m["thx"][fi], m["thy"][fi]

    # FAM: side-averaged donut slopes and the star (star is side-independent).
    fam_avg = (donut[fi] + donut[fe]) / 2                   # (385, 50, 4, 2)
    fam_star = star[fi]                                      # (385, 50, 3, 2)
    cw = (kind == "cwfs")                                   # SW0, SW1: different points
    MI = {"chief": 0, "centroid": 1, "ztilt": 2, "template": 3}

    # Field fit of image slopes, kmax 30 (as fam_smatrix), then rows in µm of wavefront.
    calinv = np.linalg.inv(cal)                              # image µm -> Noll 2, 3 µm
    B = field_basis(30, thx, thy)
    Bc = field_basis(30, m["thx"][cw], m["thy"][cw])
    rows = {}
    fit_resid = {}
    cw_pred_err = {}
    for name, src in [("donut_" + q, fam_avg[:, :, i]) for q, i in MI.items()] + \
                     [("star_" + q, fam_star[:, :, i]) for q, i in list(MI.items())[:3]]:
        z = src @ calinv.T                                   # (385, 50, 2) Noll 2, 3 µm
        c, *_ = np.linalg.lstsq(B, z.reshape(len(thx), -1), rcond=None)
        c = c.reshape(30, N_DOF, 2)
        out = np.zeros((N_FIELD, 2, N_DOF))
        out[1:] = c.transpose(0, 2, 1)
        rows[name] = out
        fit_resid[name] = rel_rms(np.einsum("pk,kdj->pdj", B, c), z)
        cwsrc = (donut if name.startswith("donut") else star)[cw][:, :, MI[name.split("_")[1]]]
        cw_pred_err[name] = rel_rms(np.einsum("pk,kdj->pdj", Bc, c), cwsrc @ calinv.T)

    # Linearity at the 26 check points: max |position − line through k = ±1| at k = ±2,
    # µm of image, donut centroid.
    ck = kind == "check"
    pos = check["donut"][ck][:, :, :, MI["centroid"]]       # (26, 50, 5, 2)
    p0 = pos[:, :, 2]
    sl = (pos[:, :, 3] - pos[:, :, 1]) / 2                   # per step
    lin_err = np.full(N_DOF, np.nan)
    for k, ik in ((-2, 0), (2, 4)):
        e = np.linalg.norm(pos[:, :, ik] - (p0 + k * sl), axis=-1)
        lin_err = np.fmax(lin_err, np.nanmax(e, axis=0))

    # Comparisons over the FAM field, dimensionless rms ratios per DOF.
    ref = fam_avg[:, :, MI["centroid"]]
    comp = {
        "Z-tilt − G-tilt (donut)": rel_rms(fam_avg[:, :, MI["ztilt"]], ref),
        "template − G-tilt (donut)": rel_rms(fam_avg[:, :, MI["template"]], ref),
        "chief − G-tilt (donut)": rel_rms(fam_avg[:, :, MI["chief"]], ref),
        "donut side-avg − star (G-tilt)": rel_rms(ref, fam_star[:, :, 1]),
        "donut intra − star (G-tilt)": rel_rms(donut[fi][:, :, 1], fam_star[:, :, 1]),
        "donut extra − star (G-tilt)": rel_rms(donut[fe][:, :, 1], fam_star[:, :, 1]),
        "template side-avg − star G-tilt": rel_rms(fam_avg[:, :, MI["template"]], fam_star[:, :, 1]),
        "CWFS donut − star (G-tilt)": rel_rms(donut[cw][:, :, 1], star[cw][:, :, 1]),
        "CWFS template − star G-tilt": rel_rms(donut[cw][:, :, MI["template"]], star[cw][:, :, 1]),
        "star Z-tilt − star G-tilt": rel_rms(fam_star[:, :, 2], fam_star[:, :, 1]),
    }

    # Field-centre check against lut_astrometry (hardware DOF h = −d) and the MTAOS matrix.
    sens = load_table("sensitivity", "v24-cells-extrap140")
    c0 = sens[(sens.fx == 0) & (sens.fy == 0)].sort_values("dof")
    i0 =np.argmin(thx ** 2 + thy ** 2)
    star_c = fam_star[i0, :10, 1]                            # nearest FAM point to centre
    lut_c = -c0[["dx", "dy"]].to_numpy()                     # per d
    mtaos_c = -c0[["mtaos_dx", "mtaos_dy"]].to_numpy()

    np.savez(run.path / "rows.npz", name=m["name"], thx=m["thx"], thy=m["thy"],
             side=side, kind=kind, instrument=m["instrument"],
             donut_slope=donut, star_slope=star,
             donut_measures=np.array(list(MI)), star_measures=np.array(list(MI)[:3]),
             z2_calibration=cal, step=check["step"], lin_err=lin_err,
             **{f"rows_{k}": v for k, v in rows.items()},
             **{f"fitresid_{k}": v for k, v in fit_resid.items()},
             **{f"cwpred_{k}": v for k, v in cw_pred_err.items()},
             **{"comp_" + str(i): v for i, v in enumerate(comp.values())},
             comp_labels=np.array(list(comp)))

    # ---- report ----
    with PdfPages(run.path / "tilt_rows.pdf") as pdf:
        lines = ["Z2/Z3 (image-position) rows from the sparse_fit scan optics, r band",
                 f"trace {a.trace}; 940 configurations × 50 DOF, central difference at ±1 "
                 "median scan step", ""]
        g = {"hexapods (0-9)": slice(0, 10), "M1M3 bending (10-29)": slice(10, 30),
             "M2 bending (30-49)": slice(30, 50)}
        lines.append("median over DOF group of the rms ratio (dimensionless; rms over the "
                     "FAM field of |difference| / rms of |reference|)")
        lines.append(f"{'comparison':40s}" + "".join(f"{k:>22s}" for k in g))
        for lab, v in comp.items():
            lines.append(f"{lab:40s}" + "".join(f"{np.nanmedian(v[s]):22.4f}" for s in g.values()))
        lines.append(f"{'nonlinearity: max dev at ±2 steps, µm':40s}"
                     + "".join(f"{np.nanmax(lin_err[s]):22.3f}" for s in g.values()))
        for lab, dct in (("field-fit kmax 30 resid, FAM", fit_resid),
                         ("field fit -> CWFS points, error", cw_pred_err)):
            v = dct["donut_centroid"]
            lines.append(f"{lab:40s}" + "".join(f"{np.nanmedian(v[s]):22.4f}" for s in g.values()))
        lines += ["", "field centre, image shift per ts_ofc DOF unit (µm/µm or µm/deg), x and y:",
                  f"{'DOF':8s}{'this trace (star)':>26s}{'lut_astrometry':>26s}{'MTAOS matrix':>26s}"]
        for i in range(10):
            lines.append(f"{DOF_NAMES[i]:8s}" + "".join(
                f"{v[0]:13.4g}{v[1]:13.4g}" for v in (star_c[i], lut_c[i], mtaos_c[i])))
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.03, 0.97, "\n".join(lines), va="top", family="monospace", fontsize=7.5)
        pdf.savefig(fig)
        plt.close(fig)

        # Comparison ratios per DOF.
        fig, ax = plt.subplots(figsize=(11, 6))
        for lab, v in comp.items():
            ax.semilogy(np.arange(N_DOF), np.maximum(v, 1e-6), "o-", ms=3, label=lab)
        ax.set_xticks(np.arange(N_DOF))
        ax.set_xticklabels(DOF_NAMES, rotation=90, fontsize=6)
        ax.set_ylabel("rms |difference| / rms |reference| (dimensionless)")
        ax.set_title("Image-shift rows: measure, donut-vs-star and linearity differences per DOF")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Field maps of the G-tilt star rows for the hexapods and the first bending modes.
        for block in (range(0, 10), range(10, 30), range(30, 50)):
            nb = len(block)
            nc = 5
            nr = int(np.ceil(nb / nc))
            fig, axs = plt.subplots(nr, nc, figsize=(11, 2.3 * nr + 0.6))
            for ax, dof in zip(axs.flat, block):
                v = fam_star[:, dof, 1] * check["step"][dof]
                vm = v - v.mean(0)
                q = ax.quiver(thx, thy, vm[:, 0], vm[:, 1], angles="xy")
                ax.set_aspect("equal")
                ax.set_title(f"{DOF_NAMES[dof]}: mean ({v[:, 0].mean():.1f}, "
                             f"{v[:, 1].mean():.1f}) µm\nrms about mean "
                             f"{np.sqrt((vm ** 2).sum(1).mean()):.2f} µm", fontsize=7)
                ax.tick_params(labelsize=6)
            for ax in axs.flat[nb:]:
                ax.axis("off")
            fig.suptitle("In-focus star image shift per median scan step, minus its field "
                         "mean (quiver), field in deg (OCS at rotator 0)", fontsize=9)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(run.path)


if __name__ == "__main__":
    main()
