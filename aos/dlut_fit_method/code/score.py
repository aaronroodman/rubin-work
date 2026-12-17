"""Score ΔLUT candidates by the wavefront they leave, per rotator and elevation band.

The measurement is the 10/8 needed DOF of every pair (``visit_pairs_lut v23post-wf10_8``):
the corner deviation plus the wavefront of the Trim, projected onto the 8 hexapod modes.
For each candidate, the ΔLUT change between the two visits of every pair is put through the
same binning and head-to-tail chaining as the measurement; what is left, as a wavefront
through the fitted sensitivity matrix, is given as an AOS FWHM [arcsec].

Run from the repo root: ``python aos/dlut_fit_method/code/score.py``; writes
``score.csv`` into a ``score`` run directory. Reuses the deck's binning helpers in
``notes/20261213-aos-lut-deck/make_figures.py``.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]
                       / "notes" / "20261213-aos-lut-deck"))
import make_figures as M  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402

MEASURE = "v23post-wf10_8"
CANDIDATES = ["v23post-el22_12-rot5_5", "v23post-el10_8-rot5_5", "v23post-wf10_8",
              "v23post-2step", "v23post-cells",
              "v23post-cells-m2cam", "v23post-cells-extrap",
              "v23post-cells-extrap140"]
EL_AT = np.array([30.0, 40.0, 50.0, 60.0])
ROT_AT = np.array([-60.0, -30.0, 30.0, 60.0])


def delta(co, dof, e, t):
    """ΔLUT(e, t) of one hexapod DOF from a delta_coeffs table, relative to (70, 0)."""
    hexa, axis = ("camera" if dof >= 5 else "m2"), M.HEX_AXIS[dof]
    d = co[(co.hexapod == hexa) & (co.axis == axis) & (co.i + co.j > 0)]
    e, t = np.asarray(e, float), np.asarray(t, float)
    return sum(r.coeff * (e ** r.i * t ** r.j - 70.0 ** r.i * 0.0 ** r.j)
               for r in d.itertuples())


def el_curve(sub, col):
    return np.column_stack([M.chain_curve(M.el_bin_slopes(sub, sub[col.format(d)].to_numpy()),
                                          "q", EL_AT, 70.0)[0] for d in range(10)])


def rot_curve(sub, col, lo, hi):
    out = np.full((len(ROT_AT), 10), np.nan)
    for d in range(10):
        tmp = sub.assign(**{f"d_need_dof{d}": sub[col.format(d)]})
        sl = M.rot_cells(tmp, d, lo, hi)
        if sl is None:
            return None
        inside = (ROT_AT >= sl.lo.min()) & (ROT_AT <= sl.hi.max())
        out[inside, d] = M.chain_curve(sl, "q", ROT_AT[inside], 0.0)[0]
    return out


def score_table(tables=None):
    """AOS FWHM [arcsec] needed and left after each candidate, one row per band and angle.

    ``tables``: ``{name: delta_coeffs table}``; default, the `CANDIDATES` builds.
    """
    if tables is None:
        tables = {c: vpl.load_table("delta_coeffs", c) for c in CANDIDATES}
    names = list(tables)
    tools = M.scheme_fwhm_tools()
    S, fwhm = tools["S"], tools["fwhm"]
    hexc = [M.DOF22.index(d) for d in range(10)]

    def f(v):
        return np.nan if not np.all(np.isfinite(v)) else fwhm(S[:, hexc] @ v)

    p = vpl.load_table("pairs", MEASURE)
    p = p.assign(emid=p.el_1_deg + 0.5 * p.d_el_deg, rmid=p.rot_1_deg + 0.5 * p.d_rot_deg)
    e1, r1 = p.el_1_deg.to_numpy(), p.rot_1_deg.to_numpy()
    e2, r2 = e1 + p.d_el_deg.to_numpy(), r1 + p.d_rot_deg.to_numpy()
    for c in names:
        co = tables[c]
        for d in range(10):
            p[f"{c}|{d}"] = delta(co, d, e2, r2) - delta(co, d, e1, r1)
    rows = []
    pe, pr = p[p.kind == "elevation"], p[p.kind == "rotator"]
    groups = [("elevation", "all rotator", pe)] + [
        ("elevation", f"rotator {lo} to {hi} deg", pe[(pe.rmid >= lo) & (pe.rmid < hi)])
        for lo, hi in M.ROT_BINS]
    for kind, band, sub in groups:
        need = el_curve(sub, "d_need_dof{}")
        for k, x in enumerate(EL_AT):
            row = {"pairs": kind, "band": band, "at_deg": x, "needed": f(need[k])}
            for c in names:
                row[c] = f(need[k] - el_curve(sub, c + "|{}")[k])
            rows.append(row)
    for lo, hi in M.EL_BINS[1:]:
        sub = pr
        need = rot_curve(sub, "d_need_dof{}", lo, hi)
        if need is None:
            continue
        preds = {c: rot_curve(sub, c + "|{}", lo, hi) for c in names}
        for k, x in enumerate(ROT_AT):
            row = {"pairs": "rotator", "band": f"elevation {lo} to {hi} deg", "at_deg": x,
                   "needed": f(need[k])}
            for c in names:
                row[c] = f(need[k] - preds[c][k])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    run = study_run("aos/dlut_fit_method", "score")
    t = score_table()
    t.to_csv(run.path / "score.csv", index=False)
    pd.set_option("display.width", 220)
    print("AOS FWHM (arcsec): needed, and left after each candidate ΔLUT")
    print(t.round(3).to_string(index=False))
    print("\nmedian over all rows:")
    print(t[["needed"] + CANDIDATES].median().round(4).to_string())


if __name__ == "__main__":
    main()
