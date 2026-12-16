"""Two-step ΔLUT with more M2 elevation terms: refit M2, keep the Camera, score.

The step-2 data (each pair's M2 5/5 recovery less the M2 projection of the fitted Camera
ΔLUT change) are in the ``visit_pairs_lut v23post-2step`` pairs table, so the M2 axes are
refit here without recovering the pairs again. The Camera ΔLUT is the build's.

Run from the repo root: ``python aos/dlut_fit_method/code/m2_terms.py``; writes
``score.csv``, ``m2_coeffs.csv`` and ``m2_terms.pdf`` into an ``m2_terms`` run directory.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as EV  # noqa: E402
import score as SC  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402
from rubinwork.products.visit_pairs_lut.builders.build import AXIS_DOF, fit_axis  # noqa: E402

BASE = "v23post-2step"
# Elevation powers per M2 axis for each option.
OPTIONS = {
    "2step M2 dz cubic": {"z": 3, "x": 1, "y": 1, "u": 1, "v": 1},
    "2step M2 quadratic": {"z": 2, "x": 2, "y": 2, "u": 2, "v": 2},
    "2step M2 quartic": {"z": 4, "x": 4, "y": 4, "u": 4, "v": 4},
}


def main():
    run = study_run("aos/dlut_fit_method", "m2_terms")
    pairs = vpl.load_table("pairs", BASE)
    base = vpl.load_table("delta_coeffs", BASE)
    cam = base[base.hexapod == "camera"]
    tables = {"v23post-el22_12-rot5_5": vpl.load_table("delta_coeffs",
                                                       "v23post-el22_12-rot5_5"),
              f"{BASE} (M2 linear)": base}
    rows = []
    for name, degree in OPTIONS.items():
        m2_rows = []
        for axis, dof in AXIS_DOF["m2"].items():
            terms = [(i, 0) for i in range(1, degree[axis] + 1)]
            coef, cov, summ = fit_axis(pairs, terms, f"d_need_dof{dof}")
            for (i, j), c, e in zip(terms, coef, cov.diagonal() ** 0.5):
                m2_rows.append({"hexapod": "m2", "axis": axis, "dof": dof, "i": i, "j": j,
                                "coeff": c, "err": e})
            rows.append({"option": name, "axis": axis, "n_terms": len(terms),
                         "nmad_resid": summ["nmad_resid"]})
        tables[name] = pd.concat([cam, pd.DataFrame(m2_rows)], ignore_index=True)
        pd.DataFrame(m2_rows).assign(option=name).to_csv(
            run.path / "m2_coeffs.csv", mode="a", index=False,
            header=not (run.path / "m2_coeffs.csv").exists())
    t = SC.score_table(tables)
    t.to_csv(run.path / "score.csv", index=False)
    fits = pd.DataFrame(rows)
    med = t[["needed"] + list(tables)].median()
    pd.set_option("display.width", 220)
    print(t.round(3).to_string(index=False))
    print("\nmedian AOS FWHM over all rows (arcsec):")
    print(med.round(4).to_string())
    av = t[t.band == "all rotator"][["at_deg", "needed"] + list(tables)]
    print("\nelevation pairs averaged over rotator:")
    print(av.round(3).to_string(index=False))
    with PdfPages(run.path / "m2_terms.pdf") as pdf:
        EV.text_page(pdf, "Two-step ΔLUT: M2 elevation terms", [
            f"Camera ΔLUT from {BASE}; M2 refit to the step-2 data with more elevation "
            "powers. Options: " + "; ".join(
                f"{k}: " + ", ".join(f"M2 {a} i≤{n}" for a, n in v.items())
                for k, v in OPTIONS.items()) + ".",
            "Score as in score.py: AOS FWHM left after each ΔLUT, against the 10/8 needs.",
            "Median AOS FWHM left (arcsec): " + ", ".join(
                f"{k} {v:.3f}" for k, v in med.items()) + ".",
        ], mono="Elevation pairs, all rotator angles (AOS FWHM, arcsec):\n" +
           av.round(3).to_string(index=False) + "\n\nM2 step-2 residual scatter (nMAD, µm or "
           "deg):\n" + fits.pivot(index="axis", columns="option",
                                    values="nmad_resid").to_string())
        tmp = run.path / "score.png"
        EV.score_figure(t, tmp)
        EV.image_page(pdf, tmp, "AOS FWHM needed and left after each ΔLUT")
    print(run.path)


if __name__ == "__main__":
    main()
