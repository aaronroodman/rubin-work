"""Step 3c: does the joint hexapod state look like gravity sag?

Reads the per-visit states of ``joint_state.py`` (run ``20261225_joint_state``): x' = −dev
for today's 22/12 (unweighted, wavefront only) and for 22/14 with pointing. Expectations
(Aaron, 2026-12-25):

- **M2**: the hexapod is fixed to the telescope, so M2 sags with elevation only, and in the
  gravity (elevation) plane, which in OCS is y: dy and rx follow cos(El); dx and ry do not;
  nothing follows the rotator.
- **Camera**: its hexapod is fixed to the telescope too, but the camera hangs below the
  rotator (hexapod, rotator, camera), and L1-L2 sit on a non-120 deg mount. Its sag can follow
  elevation and, through a stiffness that turns with the camera, the rotator angle
  (a second harmonic, cos 2·rot, sin 2·rot, times cos El).
- M2 and camera sag should be correlated.

Per DOF and scheme, a Huber fit over the science visits of B and C:

    x'_k = c0 + c_E cos(El) + cos(El) [c_2c cos 2r + c_2s sin 2r] + c_1c cos r + c_1s sin r
           + one constant per epoch,

r the rotator angle (ConsDB). Reported: the elevation term as the change from El = 80 deg to
El = 30 deg (c_E × (cos 30° − cos 80°)), the rotator amplitudes, the fraction of the
variance (power) each term explains, and per-visit correlations between M2 and camera.

Caveat: the TPOINT model in force absorbs a smooth elevation trend in the pointing, so the
M2-against-camera decenter pair, which the pointing sets in 22/14, shows only the trend the
model does not carry.

Run from the repository root::

    python aos/astro_state/code/sag_check.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad, repo_root  # noqa: E402

RUN = "20261225_joint_state"
TAGS = {"22/12 wf, unweighted": "22_12_wf_unweighted", "22/14 wf+pt": "22_14_wf_pt"}
COLORS = {"22/12 wf, unweighted": "#7f7f7f", "22/14 wf+pt": "#d62728"}
DOF = {1: ("M2 dx", "µm"), 2: ("M2 dy", "µm"), 3: ("M2 rx", "deg"), 4: ("M2 ry", "deg"),
       6: ("Cam dx", "µm"), 7: ("Cam dy", "µm"), 8: ("Cam rx", "deg"), 9: ("Cam ry", "deg")}
EL_LEVER = np.cos(np.radians(30.0)) - np.cos(np.radians(80.0))


def design(o):
    el, r = np.radians(o.altitude_deg.to_numpy()), np.radians(o.rotator_angle_deg.to_numpy())
    ce = np.cos(el)
    cols = {"cosEl": ce, "cosEl_cos2r": ce * np.cos(2 * r), "cosEl_sin2r": ce * np.sin(2 * r),
            "cos_r": np.cos(r), "sin_r": np.sin(r)}
    X = pd.DataFrame(cols)
    for ep in sorted(o.epoch.unique()):
        X[f"ep_{ep}"] = (o.epoch == ep).to_numpy(float)
    return X


def fit(X, y):
    f = sm.RLM(y, X.to_numpy(), M=sm.robust.norms.HuberT()).fit()
    p = pd.Series(f.params, index=X.columns)
    e = pd.Series(f.bse, index=X.columns)
    resid = y - X.to_numpy() @ p.to_numpy()
    tot = nmad(y - np.median(y)) ** 2
    part = {}
    for name, cols in (("El", ["cosEl"]), ("rot 2nd", ["cosEl_cos2r", "cosEl_sin2r"]),
                       ("rot 1st", ["cos_r", "sin_r"])):
        part[name] = np.var(X[cols].to_numpy() @ p[cols].to_numpy()) / tot
    return p, e, nmad(resid), part


def main():
    src = repo_root() / "aos/astro_state/output" / RUN / "joint_visits.parquet"
    o = pd.read_parquet(src)
    o = o[o.has_pointing].reset_index(drop=True)
    run = study_run("aos/astro_state", "sag_check")
    X = design(o)
    L = [f"Gravity-sag check on {len(o)} science visits of B and C (run {RUN}). Huber fit per "
         "DOF: cos El, cos El × (cos 2r, sin 2r), (cos r, sin r) and one constant per epoch.",
         "El term as the change from El 80 to 30 deg; rotator terms as amplitudes; power "
         "fractions of the DOF's nMAD² (dimensionless); residual nMAD:"]
    curves = {}
    for label, tag in TAGS.items():
        L.append(f"\n{label}:")
        for k, (name, unit) in DOF.items():
            y = -o[f"dev_dof{k}_{tag}"].to_numpy()
            p, e, rn, part = fit(X, y)
            a2 = np.hypot(p.cosEl_cos2r, p.cosEl_sin2r)
            a1 = np.hypot(p.cos_r, p.sin_r)
            L.append(f"  {name:6s} El 80→30: {p.cosEl * EL_LEVER:+10.4g} ± {e.cosEl * EL_LEVER:.2g} "
                     f"{unit}; rot 2nd |a| {a2:.3g}, 1st |a| {a1:.3g} {unit}; power El "
                     f"{part['El']:.2f}, rot2 {part['rot 2nd']:.2f}, rot1 {part['rot 1st']:.2f}; "
                     f"resid nMAD {rn:.3g} {unit}")
            curves[(label, k)] = y
    L.append("\nPer-visit correlation, M2 against camera, same axis (Pearson r, Spearman rho, "
             f"n = {len(o)}):")
    for label, tag in TAGS.items():
        out = []
        for m2, cam in ((1, 6), (2, 7), (3, 8), (4, 9)):
            a, b = -o[f"dev_dof{m2}_{tag}"], -o[f"dev_dof{cam}_{tag}"]
            out.append(f"{DOF[m2][0]}-{DOF[cam][0]} r {stats.pearsonr(a, b)[0]:+.2f} rho "
                       f"{stats.spearmanr(a, b)[0]:+.2f}")
        L.append(f"  {label:22s} " + "; ".join(out))
    text = "\n".join(L)
    print(text)
    (run.path / "summary.txt").write_text(text + "\n")
    make_pdf(run.path / "sag_check.pdf", text, o)


def _binned(x, y, edges):
    c, med, err = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() >= 30:
            c.append(0.5 * (lo + hi))
            med.append(np.median(y[m]))
            err.append(1.2533 * nmad(y[m]) / np.sqrt(m.sum()))
    return np.array(c), np.array(med), np.array(err)


def make_pdf(path, text, o):
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.02, 0.98, text, va="top", family="monospace", fontsize=5.4)
        pdf.savefig(fig)
        plt.close(fig)
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.92, "Is the hexapod state a gravity sag?", fontsize=15, weight="bold")
        fig.text(0.06, 0.86,
                 "Binned medians of the per-visit hexapod state x' (= −dev) against elevation and\n"
                 "against the rotator angle, for today's 22/12 and for 22/14 with pointing; each\n"
                 "epoch's median removed. Expected: M2 dy and rx follow elevation, M2 dx and ry do\n"
                 "not, no M2 DOF follows the rotator; the camera may follow both. The M2-against-\n"
                 "camera decenter pair is set by the pointing in 22/14, and the TPOINT model in force\n"
                 "absorbs a smooth elevation trend in the pointing.", va="top", fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)
        for xcol, edges, xl in (("altitude_deg", np.arange(20, 90, 5.0), "elevation [deg]"),
                                ("rotator_angle_deg", np.arange(-90, 91, 15.0),
                                 "rotator angle [deg]")):
            fig, axs = plt.subplots(2, 4, figsize=(15, 7.5))
            for ax, (k, (name, unit)) in zip(axs.ravel(), DOF.items()):
                for label, tag in TAGS.items():
                    y = -o[f"dev_dof{k}_{tag}"].to_numpy()
                    y = y - o.assign(y=y).groupby("epoch").y.transform("median").to_numpy()
                    c, med, err = _binned(o[xcol].to_numpy(), y, edges)
                    ax.errorbar(c, med, err, fmt="o-", ms=3, lw=1, color=COLORS[label],
                                label=label)
                ax.axhline(0, color="0.7", lw=0.6)
                ax.set(xlabel=xl, ylabel=f"x' − epoch median [{unit}]", title=name)
            axs[0, 0].legend(fontsize=7)
            fig.suptitle(f"Hexapod state against {xl}: binned medians (error: standard error "
                         "of the median)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
