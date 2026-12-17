"""How much of the v24 ΔLUT pointing an elevation-only (or rotator-term) model absorbs.

The standard TPOINT terms depend on azimuth and elevation only; the ΔLUT depends on
elevation and rotator angle. Fit the ΔLUT (ca, ce) of ``lut_astrometry`` with term shapes
in elevation E and report what is left, the rotator-dependent part. Shapes, in collimation
space (ca = cross-elevation, ce = elevation): ca gets 1 (CA), cos E (IA), sin E (NPAE);
ce gets 1 (IE), cos E (TF), sin E; the ``harm`` sets add cos nE, sin nE for n = 2, 3
(HECA/HESA-type and HECE/HESE-type harmonics). The term signs, which map these
coefficients to TPOINT values, are not used here.

The ΔLUT is a model, not data, so the fit is weighted least squares; weights are uniform on
the grid or the science-visit count per (El, Rot) bin from ``colloffset_check``.

    python astrometry/lut_v24_pointing/code/el_only_fit.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import catalog, lut_astrometry as la  # noqa: E402

VARIANT, BUILD = "v24-cells-extrap140", "20261217"
CHECK_RUN = "20261217_colloffset_check"      # this study's own visit-count bins

TERM_SETS = {
    "current": {"ca": ["1", "cos1"], "ce": ["1", "cos1"]},            # CA, IA; IE, TF
    "plus_npae": {"ca": ["1", "cos1", "sin1"], "ce": ["1", "cos1", "sin1"]},
    "harm3": {"ca": ["1", "cos1", "sin1", "cos2", "sin2", "cos3", "sin3"],
              "ce": ["1", "cos1", "sin1", "cos2", "sin2", "cos3", "sin3"]},
}
# What rotator terms would add (not standard TPOINT; needs R-term support in MTPtg).
_ROT = ["1", "sinR1", "cosR1", "sinR2", "cosR2"]
TERM_SETS["rot2"] = {c: [f"{e}*{r}" for e in ("1", "cos1") for r in _ROT] for c in ("ca", "ce")}


def shape(name, el_deg, rot_deg):
    """Product of factors: ``1``, ``cosN``/``sinN`` of N·E, ``cosRN``/``sinRN`` of N·Rot."""
    out = np.ones(len(el_deg))
    for f in name.split("*"):
        if f == "1":
            continue
        ang = np.deg2rad(rot_deg if f[3] == "R" else el_deg) * int(f.lstrip("cosinR"))
        out = out * (np.cos(ang) if f.startswith("cos") else np.sin(ang))
    return out


def wfit(y, el, rot, terms, w):
    X = np.column_stack([shape(t, el, rot) for t in terms])
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return coef, y - X @ coef


def wrms(r, w):
    return float(np.sqrt(np.sum(w * r ** 2) / np.sum(w)))


def main():
    run = study_run("astrometry/lut_v24_pointing", "el_only_fit")
    s = la.load_table("summary", VARIANT, BUILD)
    counts = pd.read_csv(catalog.studies_root() / "astrometry" / "lut_v24_pointing" / CHECK_RUN
                         / "binned.csv")[["el", "rot", "n"]]
    s = s.merge(counts, on=["el", "rot"], how="left").fillna({"n": 0})
    weights = {"uniform": np.ones(len(s)), "visits": s.n.to_numpy(float)}

    rows, resid = [], {}
    for ts, terms in TERM_SETS.items():
        for wn, w in weights.items():
            r = {"terms": ts, "weight": wn}
            for comp in ("ca", "ce"):
                coef, res = wfit(s[comp].to_numpy(), s.el.to_numpy(), s.rot.to_numpy(), terms[comp], w)
                r.update({f"{comp}_rms_before": wrms(s[comp].to_numpy(), w),
                          f"{comp}_rms_after": wrms(res, w),
                          f"{comp}_maxabs_after": float(np.abs(res[w > 0]).max()),
                          f"{comp}_coef": dict(zip(terms[comp], np.round(coef, 3)))})
                resid[(ts, wn, comp)] = res
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(run.path / "el_only_fit.csv", index=False)
    lines = []
    for _, r in out.iterrows():
        lines.append(f"{r.terms:9s} {r.weight:7s}  ca rms {r.ca_rms_before:5.1f} -> "
                     f"{r.ca_rms_after:5.1f} (max {r.ca_maxabs_after:5.1f})   ce rms "
                     f"{r.ce_rms_before:5.1f} -> {r.ce_rms_after:5.1f} (max "
                     f"{r.ce_maxabs_after:5.1f}) arcsec")
    print("\n".join(lines))

    with PdfPages(run.path / "el_only_fit.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.93, "v24 ΔLUT pointing: what an elevation-only model absorbs",
                 fontsize=16, weight="bold", va="top")
        fig.text(0.06, 0.86, "\n".join([
            f"lut_astrometry {VARIANT}@{BUILD}: ΔLUT pointing (ca, ce) on El 25-80 x Rot -80..80 "
            "deg.",
            "Weighted least-squares fit in elevation only; rms and max of what is left "
            "[arcsec].",
            "Weights: uniform on the grid, or science visits per bin (v23, 2026-06-01 to "
            "2026-12-16).",
            "Term sets: current = (1, cos E) per axis, the shapes of CA, IA and IE, TF; "
            "plus_npae adds sin E;",
            "harm3 adds cos nE, sin nE for n = 2, 3. rot2: (1, cos E) x (1, sin R, cos R, "
            "sin 2R, cos 2R),",
            "R the camera rotator angle: rotator terms, not standard TPOINT.", ""] + lines),
            fontsize=10, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(17, 9))
        vmax = np.nanpercentile(np.abs(s[["ca", "ce"]].to_numpy()), 99.5)
        for row, comp in enumerate(("ca", "ce")):
            panels = [(s[comp].to_numpy(), "ΔLUT pointing"),
                      (resid[("current", "visits", comp)], "left after current shapes"),
                      (resid[("rot2", "visits", comp)], "left after rot2 shapes")]
            for ax, (val, lab) in zip(axes[row], panels):
                p = s.assign(val=val).pivot(index="el", columns="rot", values="val")
                im = ax.pcolormesh(p.columns, p.index, p.to_numpy(), cmap="RdBu_r",
                                   vmin=-vmax, vmax=vmax, shading="nearest")
                ax.set_xlabel("camera rotator angle [deg]")
                ax.set_ylabel("elevation [deg]")
                ax.set_title(f"{comp} [arcsec]: {lab} (visit weights)")
                plt.colorbar(im, ax=ax, label=f"{comp} [arcsec]")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    run.write()
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
