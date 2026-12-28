"""Plan 3e, Plan 1: does a camera-fixed corner term fix the 10/10 + pointing LUT?

Compares ``visit_pairs_lut`` builds of ``v23post-cells-10_10pt-az`` and its three ``-ccs``
variants (camera-fixed corner term c fitted with pointing, fitted without, and the median
CCS offset), with the wavefront-only 10/10 diagnostic ``v23post-cells-10_10-wfonly`` and v24
for reference:

1. c per corner, as the amplitude of each spin pair [µm, CCS], and the fit diagnostics;
2. the corner pattern left: the ``pattern_frame`` rotator curves (run
   ``20261226_pattern_frame``) less the curves R(θ)c − R(0)c, as the fraction of their chi2
   left (dimensionless);
3. the dz trade: the even rotator term (RotAng 0 to ±70 deg) of the M2 dz and Cam dz change
   in the pairs, as `dz_trade.py` fits it [µm];
4. the deck slide-36 M2 split: the M2 dx and M2 ry change from El 70 to El 40 deg in each
   rotator band of the elevation cells [µm, deg];
5. the cell floors and chi2/dof per hexapod axis from ``fit_summary``.

Prints a table and writes ``lut_ccs.pdf``. Run from the repository root::

    python aos/astro_state/code/lut_ccs.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pattern_frame as PF  # noqa: E402

from rubinwork import joint_state as JS  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import catalog, visit_pairs_lut as vpl  # noqa: E402
from rubinwork.visit_pairs import RAFTS  # noqa: E402

BASE = "v23post-cells-10_10pt-az"
VARIANTS = [BASE, BASE + "-ccs", BASE + "-ccs-nopt", BASE + "-ccs-med"]
V24 = "v23post-cells-extrap140"
WF = "v23post-cells-10_10-wfonly"
SHORT = {WF: "10/10 wavefront only", BASE: "10/10pt-az", BASE + "-ccs": "ccs fit", BASE + "-ccs-nopt": "ccs fit, no pointing",
         BASE + "-ccs-med": "ccs median", V24: "v24"}
CURVES = "20261226_pattern_frame"


def manifest_config(variant):
    return json.load(open(catalog.path("visit_pairs_lut", variant) / "manifest.json"))["config"]


def c_vector(info, zk):
    """The c parameter vector (corner, spin pair, a/b) from a build's corner_ccs_result."""
    out = []
    for r in RAFTS:
        for ia, ib, _m in JS.spin_pairs(zk):
            out += [info["c_um"][r][f"z{zk[ia]}"][0], info["c_um"][r][f"z{zk[ib]}"][0]]
    return np.asarray(out)


def even_term(pairs, kind, col):
    """Even rotator term, RotAng 0 to ±70 deg, of a pair change column [its unit]."""
    q = pairs[pairs.kind == kind]
    r1, r2 = q.rot_1_deg.to_numpy(), q.rot_2_deg.to_numpy()
    X = np.column_stack([np.ones(len(q)), r2 - r1, (r2 ** 2 - r1 ** 2) / 100.0, q.d_el_deg])
    y = q[col].to_numpy()
    ok = np.isfinite(y)
    if ok.sum() < 100:
        return np.nan, np.nan
    m = sm.RLM(y[ok], X[ok], M=sm.robust.norms.HuberT()).fit()
    return m.params[2] * 49, m.bse[2] * 49


def m2_split(cells, dof):
    """Change from El 70 to El 40 deg per rotator band of the elevation cells, (bands, values)."""
    c = cells[(cells.kind == "elevation") & (cells.dof == dof)]
    out = {}
    for (r0, r1), g in c.groupby(["rot_lo", "rot_hi"]):
        lo, hi = np.maximum(g.el_lo, 40.0), np.minimum(g.el_hi, 70.0)
        span = np.clip(hi - lo, 0, None)
        out[(r0, r1)] = -float(np.sum(g.slope * span)) if span.sum() >= 29.9 else np.nan
    return out


def main():
    zk = None
    rows, splits, c_of = {}, {}, {}
    curves = np.load(Path(__file__).resolve().parents[1] / "output" / CURVES / "curves.npz")
    FO, EO = curves["F_OCS"], curves["E_OCS"]
    cols = [str(c) for c in curves["cols"]]
    y2 = np.sum((FO[:, PF.FREE] / EO[:, PF.FREE]) ** 2)
    for v in VARIANTS + [WF, V24]:
        cfg = manifest_config(v)
        zk = list(cfg["zk_noll"])
        pairs = vpl.load_table("pairs", v)
        cells = vpl.load_table("cells", v)
        fs = vpl.load_table("fit_summary", v).set_index(["hexapod", "axis"])
        row = {"n_pairs": len(pairs)}
        for kind in ("rotator", "elevation"):
            for d, name in ((0, "M2 dz"), (5, "Cam dz")):
                col = f"d_need_dof{d}"
                row[f"{kind} {name}"] = even_term(pairs, kind, col) if col in pairs else (np.nan, np.nan)
        info = cfg.get("corner_ccs_result")
        if info is not None:
            c = c_vector(info, zk)
            c_of[v] = c
            Fc = JS.corner_ccs_rotate(c, PF.KNOTS, zk) - JS.corner_ccs_rotate(c, [0.0], zk)
            row["pattern chi2 left"] = np.sum(((FO - Fc.T)[:, PF.FREE] / EO[:, PF.FREE]) ** 2) / y2
            row["ccs"] = info
        else:
            row["pattern chi2 left"] = 1.0
        for hexa, axis in (("camera", "x"), ("camera", "y"), ("camera", "z"), ("m2", "x"), ("m2", "y"), ("m2", "z")):
            if (hexa, axis) in fs.index:
                f = fs.loc[(hexa, axis)]
                row[f"floor {hexa} {axis}"] = (f.floor_elevation, f.floor_rotator)
        rows[v] = row
        splits[v] = {"M2 dx": m2_split(cells, 1), "M2 ry": m2_split(cells, 4)}

    def pm(t, f="{:+.0f}"):
        return (f + " ± " + f.replace("+", "")).format(*t) if np.all(np.isfinite(t)) else "n/a"

    L = ["Plan 3e, Plan 1: camera-fixed corner term in the 10/10 + pointing LUT", ""]
    L.append("dz trade, even rotator term RotAng 0 -> ±70 deg of the pair change in need [µm]:")
    L.append(f"{'variant':<24}{'rot M2 dz':>16}{'rot Cam dz':>16}{'el M2 dz':>16}{'el Cam dz':>16}{'pattern chi2 left':>19}")
    for v in VARIANTS + [WF, V24]:
        r = rows[v]
        L.append(f"{SHORT[v]:<24}{pm(r['rotator M2 dz']):>16}{pm(r['rotator Cam dz']):>16}"
                 f"{pm(r['elevation M2 dz']):>16}{pm(r['elevation Cam dz']):>16}{r['pattern chi2 left']:>19.3f}")
    L += ["(pattern chi2 left: pattern_frame rotator-curve chi2 after subtracting R(θ)c − R(0)c, over its chi2 "
          "before, dimensionless)", "",
          "slide-36 M2 split: change from El 70 to El 40 deg per rotator band of the elevation cells, "
          "M2 dx [µm] | M2 ry [deg]"]
    for v in VARIANTS + [WF, V24]:
        dx, ry = splits[v]["M2 dx"], splits[v]["M2 ry"]
        vals = [x for x in dx.values() if np.isfinite(x)]
        L.append(f"  {SHORT[v]:<22} M2 dx range {min(vals):+.0f} to {max(vals):+.0f} (spread {max(vals) - min(vals):.0f}) | "
                 + " ".join(f"{k[0]:+.0f}:{dx[k]:+.0f}" for k in sorted(dx)) )
        rvals = [x for x in ry.values() if np.isfinite(x)]
        L.append(f"  {'':<22} M2 ry range {min(rvals):+.4f} to {max(rvals):+.4f} deg")
    L += ["", "cell floors (elevation, rotator) per axis [µm or deg per deg]:"]
    for v in VARIANTS + [WF, V24]:
        r = rows[v]
        L.append(f"  {SHORT[v]:<22} " + "; ".join(
            f"{k.removeprefix('floor ')} {r[k][0]:.2f}/{r[k][1]:.2f}" for k in r if k.startswith("floor")))
    L += ["", "camera-fixed term c: amplitude per spin pair [µm, CCS], Z5/Z6 Z7/Z8 Z9/Z10 per corner; fit diagnostics"]
    for v in VARIANTS[1:]:
        info = rows[v]["ccs"]
        amp = info["amplitude_um"]
        L.append(f"  {SHORT[v]:<22} " + " | ".join(
            f"{r} " + " ".join(f"{amp[r][k]:.2f}" for k in ("Z5/Z6", "Z7/Z8", "Z9/Z10")) for r in RAFTS))
        if info["mode"] == "fit":
            L.append(f"  {'':<22} pairs {info['n_pairs']}, normal-matrix condition {info['cond']:.2e} (dimensionless), "
                     f"projected whitened residual rms {info['rms_before']:.2f} -> {info['rms_after']:.2f}, "
                     f"Huber-downweighted pairs {info['frac_down']:.3f} (dimensionless)")
    if BASE + "-ccs" in c_of and BASE + "-ccs-med" in c_of:
        a, b = c_of[BASE + "-ccs"], c_of[BASE + "-ccs-med"]
        L.append(f"  cosine(c fit, c median) {a @ b / np.linalg.norm(a) / np.linalg.norm(b):+.3f}; "
                 f"cosine(c fit, c fit no pointing) "
                 f"{a @ c_of[BASE + '-ccs-nopt'] / np.linalg.norm(a) / np.linalg.norm(c_of[BASE + '-ccs-nopt']):+.3f}")
    text = "\n".join(L)
    print(text)
    run = study_run("aos/astro_state", "lut_ccs")
    (run.path / "summary.txt").write_text(text + "\n")
    with PdfPages(run.path / "lut_ccs.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.03, 0.97, "Camera-fixed corner term in the 10/10 + pointing LUT", fontsize=14, va="top")
        fig.text(0.03, 0.93, __doc__.split("Prints")[0].strip(), fontsize=7.5, va="top", family="monospace")
        fig.text(0.03, 0.62, text, fontsize=5.6, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(11, 5.5))
        for ax, key, unit in zip(axs, ("M2 dx", "M2 ry"), ("µm", "deg")):
            for v, col in zip(VARIANTS + [WF, V24], ["k", "tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:gray"]):
                sp = splits[v][key]
                ks = sorted(sp)
                ax.plot([0.5 * (a + b) for a, b in ks], [sp[k] for k in ks], "o-", color=col, label=SHORT[v])
            ax.axhline(0, color="0.7", lw=0.5)
            ax.set_xlabel("camera rotator angle band centre [deg]")
            ax.set_ylabel(f"{key} change from El 70 to El 40 deg [{unit}]")
            ax.set_title(f"{key} elevation change per rotator band (slide 36)")
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        if BASE + "-ccs" in c_of:
            fig, axs = plt.subplots(2, 4, figsize=(11, 6), sharex=True)
            for row_i, j in enumerate((5, 7)):
                for k, r in enumerate(RAFTS):
                    i = cols.index(f"z{j}_{r}")
                    ax = axs[row_i, k]
                    ax.errorbar(PF.KNOTS, FO[i], EO[i], fmt="o", ms=2.5, color="k", label="measured")
                    for v, col in zip(VARIANTS[1:], ["tab:blue", "tab:orange", "tab:green"]):
                        Fc = JS.corner_ccs_rotate(c_of[v], PF.KNOTS, zk) - JS.corner_ccs_rotate(c_of[v], [0.0], zk)
                        ax.plot(PF.KNOTS, Fc[:, i], color=col, label=SHORT[v])
                    ax.set_title(f"{r} Z{j}")
                    if row_i == 1:
                        ax.set_xlabel("camera rotator angle [deg]")
                    if k == 0:
                        ax.set_ylabel(f"Z{j} change [µm]")
            axs[0, 0].legend(fontsize=6)
            fig.suptitle("Rotator curves: measured (pattern_frame) and R(θ)c − R(0)c of each c (OCS)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print("wrote", run.path / "lut_ccs.pdf")


if __name__ == "__main__":
    main()
