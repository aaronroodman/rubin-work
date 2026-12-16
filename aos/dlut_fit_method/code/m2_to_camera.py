"""Which M2 DOF to hand to the Camera: the cell fit with M2's leftover transferred by DOF.

For each set of M2 DOF, per elevation pair, the Camera change plus the Camera 5/5 recovery
of the corner wavefront that M2's leftover (its change less its elevation-only ΔLUT) makes
in those DOF, or the Camera DOF that best make its field wavefront; Camera elevation cells refit, rotator cells as built; Camera fit; scored.
Reads ``visit_pairs_lut v23post-cells``. Run from the repo root:
``python aos/dlut_fit_method/code/m2_to_camera.py``; writes ``score.csv`` into an
``m2_to_camera`` run.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as SC  # noqa: E402
from rubinwork import visit_pairs as VP  # noqa: E402
from rubinwork.common import hexapod_lut, study_run  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402
from rubinwork.products.fitted_smatrix import reader as fsm  # noqa: E402

VARIANT = "v23post-cells"
# (label, M2 DOF transferred, projection): "corner", the Camera 5/5 recovery of the corner
# wavefront; "field", least squares over the field Zernikes of the score's focal-plane grid.
SETS = [("none", [], "corner"), ("all M2", [0, 1, 2, 3, 4], "corner"),
        ("M2 decenter and tilt", [1, 2, 3, 4], "corner"), ("M2 dz", [0], "corner"),
        ("all M2, field", [0, 1, 2, 3, 4], "field"),
        ("M2 decenter and tilt, field", [1, 2, 3, 4], "field")]
CAM_AXES = {"z": 5, "x": 6, "y": 7, "u": 8, "v": 9}


def main():
    run = study_run("aos/dlut_fit_method", "m2_to_camera")
    vc = vpl.variant_config(VARIANT)
    cc = vc["cells"]
    co = vpl.load_table("delta_coeffs", VARIANT)
    cells = vpl.load_table("cells", VARIANT)
    p = vpl.load_table("pairs", VARIANT)
    ep = p[p.kind == "elevation"].reset_index(drop=True)
    name, _, build = vc["fitted_smatrix"].partition("@")
    se_cam = fsm.state_estimator(name, build, dof_set="camera_hexapod_5", n_modes=5)
    se_src = fsm.state_estimator(name, build, dof_set="standard_22", n_modes=12)
    left = np.zeros((len(ep), 50))
    for d in range(5):
        left[:, d] = (ep[f"d_need_dof{d}"]
                      - (SC.delta(co, d, ep.el_2_deg, ep.rot_2_deg)
                         - SC.delta(co, d, ep.el_1_deg, ep.rot_1_deg))).to_numpy()
    left = np.nan_to_num(left)
    base = hexapod_lut.load_config(tag=vc["base_lut_tag"])["camera_config"]
    rot_cells = cells[cells.kind == "rotator"]
    edges = list(np.arange(-80.0, 80.1, float(cc["elevation_rot_cell_deg"])))
    tools = SC.M.scheme_fwhm_tools()
    G = tools["s22"]  # field Zernikes of the score's grid per DZ amplitude
    from rubinwork.bounce import analysis
    afw = analysis._aos_fwhm()
    BS = afw.focal_basis(G, G.iZs, afw.fp_grid()) @ tools["S"][:, :10]  # first 10 = DOF 0-9
    P_field = np.linalg.lstsq(BS[:, 5:10], BS[:, 0:5], rcond=None)[0]  # Cam DOF per M2 DOF
    tables, rows = {}, []
    for label, dofs, proj in SETS:
        x = np.zeros_like(left)
        x[:, dofs] = left[:, dofs]
        if proj == "corner":
            to_cam = VP.project_dofs(x, se_cam, 5, source_estimator=se_src)
        else:
            to_cam = np.zeros_like(x)
            to_cam[:, 5:10] = x[:, 0:5] @ P_field.T
        xp = ep.assign(**{f"d_need_dof{d}": ep[f"d_need_dof{d}"] + to_cam[:, d]
                          for d in range(5, 10)})
        el_cells = VP.cell_slopes(xp, "elevation", range(5, 10), cc["el_edges"],
                                  lambda lo: edges, int(cc["min_pairs"]))
        out = [co[co.hexapod == "m2"]]
        for axis, dof in CAM_AXES.items():
            c0 = np.asarray(base["elevation_rotation_coeffs"][hexapod_lut.AXES.index(axis)])
            terms = hexapod_lut.poly_terms(c0.shape, rotation=axis != "z")
            terms += [(0, 1)] if axis == "z" else []
            use = pd.concat([el_cells[el_cells.dof == dof], rot_cells[rot_cells.dof == dof]])
            theta, cov, summ = VP.fit_cell_slopes(use, terms, hexapod_lut.POLY_SCALE_DEG)
            coef, _ = hexapod_lut.scaled_to_native(theta, cov, terms)
            out.append(pd.DataFrame({"hexapod": "camera", "axis": axis, "dof": dof,
                                     "i": [i for i, _ in terms], "j": [j for _, j in terms],
                                     "coeff": coef}))
            rows.append({"transfer": label, "axis": axis, **summ,
                         "nmad_transfer": float(1.4826 * np.median(np.abs(to_cam[:, dof])))})
        tables[label] = pd.concat(out, ignore_index=True)
    s = SC.score_table(tables)
    s.to_csv(run.path / "score.csv", index=False)
    pd.DataFrame(rows).to_csv(run.path / "fit_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(3).to_string(index=False))
    print(s.groupby("pairs")[["needed"] + list(tables)].median().round(3))
    print(pd.DataFrame(rows)[["transfer", "axis", "floor_elevation", "chi2dof_elevation",
                              "nmad_transfer"]].round(4).to_string(index=False))
    print(run.path)


if __name__ == "__main__":
    main()
