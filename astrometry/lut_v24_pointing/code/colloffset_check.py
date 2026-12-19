"""Check (b): the collOffset MTAOS sent under v23 against the pointing of the v24 ΔLUT.

Under v23 the Trim carried what v24 moves into the LUT, and MTAOS sent its pointing as
collOffset = 20 arcsec/mm × Mᵀ·Trim each visit. So, binned in (El, Rot), the collOffset
should match the ΔLUT pointing of ``lut_astrometry`` up to a constant.

    python astrometry/lut_v24_pointing/code/colloffset_check.py
"""
import asyncio
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from astropy.time import Time  # noqa: E402
from scipy import stats  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import lut_astrometry as la  # noqa: E402
from rubinwork.products.lut_astrometry.builders.build import (  # noqa: E402
    MTAOS_COLLIMATION_DOF, _git_yaml)
from rubinwork.products.value_added import reader as va  # noqa: E402

VARIANT, BUILD = "v24-cells-extrap140", "20261217"
DAY_OBS = (20260601, 20261216)       # deployed matrix signs fixed 2026-06-01; v23 LUT
SCALE = 20.0e-3                       # arcsec per µm, as MTAOS


def efd_colloffset(t0, t1):
    from astropy.time import Time
    from lsst_efd_client import EfdClient
    os.environ.setdefault("EFDAUTH", os.path.expanduser("~/.lsst/efdauth.json"))

    async def q():
        c = EfdClient("usdf_efd")
        return await c.select_time_series("lsst.sal.MTPtg.command_collOffset", ["ca", "ce"],
                                          Time(t0, scale="utc"), Time(t1, scale="utc"))
    return asyncio.run(q())


def main():
    run = study_run("astrometry/lut_v24_pointing", "colloffset_check")
    cfg = la.variant_config(VARIANT)
    mat = np.asarray(_git_yaml(cfg["mtaos_tag"], cfg["mtaos_file"])["pointing_correction_matrix"],
                     float)[:10] * 1e3       # µm per unit DOF
    s = la.load_table("summary", VARIANT, BUILD)

    cols = [f"dof{i}" for i in range(10)] + [f"dlut_dof{i}" for i in range(10)]
    v = va.join_consdb(va.visits(DAY_OBS, columns=cols), groups=("meta",))
    v = v[(v.img_type == "science") & v.altitude_deg.notna() & v.rotator_angle_deg.notna()]
    dl = v[[f"dlut_dof{i}" for i in range(10)]].abs().max(axis=1).fillna(0)
    v = v[dl < 1e-6].copy()                 # nights running the v23 LUT only
    trim = v[[f"dof{i}" for i in range(10)]].to_numpy()
    coll = np.zeros_like(trim)
    coll[:, MTAOS_COLLIMATION_DOF] = trim[:, MTAOS_COLLIMATION_DOF]
    v[["ca_trim", "ce_trim"]] = SCALE * coll @ mat

    # The collOffset in force at each visit's start, from the EFD. obs_start is TAI and the
    # EFD index is UTC (aos/docs/telemetry.md section 7); the window starts 2 h early so the
    # first visit finds the command already in force.
    t = pd.to_datetime(Time(v.obs_start.astype(str).tolist(), format="isot", scale="tai").utc.isot,
                       utc=True)
    t_lo = (t.min() - pd.Timedelta("2h")).tz_localize(None).isoformat()
    efd = efd_colloffset(t_lo, t.max().tz_localize(None).isoformat()).sort_index()
    m = pd.merge_asof(v.assign(t=t).sort_values("t"), efd.rename(columns={"ca": "ca_efd",
                      "ce": "ce_efd"}), left_on="t", right_index=True, direction="backward",
                      tolerance=pd.Timedelta("2h"))

    # Bin to the lut_astrometry grid.
    el_c, rot_c = np.sort(s.el.unique()), np.sort(s.rot.unique())
    m["el"] = el_c[np.abs(m.altitude_deg.to_numpy()[:, None] - el_c).argmin(1)]
    m["rot"] = rot_c[np.abs(m.rotator_angle_deg.to_numpy()[:, None] - rot_c).argmin(1)]
    keep = (np.abs(m.altitude_deg - m.el) <= 2.5) & (np.abs(m.rotator_angle_deg - m.rot) <= 5)
    g = m[keep].groupby(["el", "rot"])
    b = g[["ca_trim", "ce_trim", "ca_efd", "ce_efd"]].median().assign(n=g.size()).reset_index()
    b = b[b.n >= 30].merge(s[["el", "rot", "ca", "ce"]], on=["el", "rot"])

    lines = [f"visits {len(m)} (science, v23 LUT, {DAY_OBS[0]}-{DAY_OBS[1]}); bins with >= 30 "
             f"visits: {len(b)} of {len(s)}"]
    ok = m.ca_efd.notna()
    for comp in ("ca", "ce"):
        d = m.loc[ok, f"{comp}_efd"] - m.loc[ok, f"{comp}_trim"]
        lines.append(f"{comp}: EFD collOffset minus 20·Mᵀ·Trim per visit: median {d.median():+.3f}"
                     f" arcsec, nMAD {nmad(d):.3f} arcsec, n = {ok.sum()}")
    fits = {}
    for comp in ("ca", "ce"):
        off = np.median(b[f"{comp}_trim"] - b[comp])
        res = b[f"{comp}_trim"] - b[comp] - off
        pr = stats.pearsonr(b[comp], b[f"{comp}_trim"])[0]
        sr = stats.spearmanr(b[comp], b[f"{comp}_trim"])[0]
        fits[comp] = off
        lines.append(f"{comp}: binned median Trim collOffset vs ΔLUT pointing: constant "
                     f"{off:+.2f} arcsec, residual nMAD {nmad(res):.2f} arcsec, "
                     f"Pearson r {pr:+.3f}, Spearman rho {sr:+.3f}, n = {len(b)} bins")
    print("\n".join(lines))

    with PdfPages(run.path / "colloffset_check.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.93, "Check (b): MTAOS collOffset under v23 vs v24 ΔLUT pointing",
                 fontsize=16, weight="bold", va="top")
        fig.text(0.06, 0.85, "\n".join([
            "Under v23 the Trim carried what v24 moves into the LUT; MTAOS sent its pointing",
            "as collOffset (ca, ce) = 20 arcsec/mm x M^T Trim (M: deployed matrix, v0.24.4).",
            "Per (El, Rot) bin the median collOffset should equal the lut_astrometry ΔLUT",
            "pointing (ca, ce) up to a constant (ΔLUT is zero at El 70, Rot 0 deg).", ""]
            + lines), fontsize=10, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        for ax, comp in zip(axes, ("ca", "ce")):
            x, y = b[comp], b[f"{comp}_trim"] - fits[comp]
            sc = ax.scatter(x, y, c=b.rot, cmap="RdBu_r", s=12 + b.n / b.n.max() * 60,
                            vmin=-80, vmax=80)
            lim = np.nanpercentile(np.abs(np.r_[x, y]), 99.5) * 1.1
            ax.plot([-lim, lim], [-lim, lim], color="0.5", lw=1)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_xlabel(f"ΔLUT pointing {comp} [arcsec] (batoid)")
            ax.set_ylabel(f"median Trim collOffset {comp} less constant [arcsec]")
            ax.set_title(f"{comp}: Trim collOffset under v23 vs v24 ΔLUT pointing")
            plt.colorbar(sc, ax=ax, label="camera rotator angle [deg]")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        for row, comp in enumerate(("ca", "ce")):
            for ax, (col, lab) in zip(axes[row], ((comp, "ΔLUT pointing (batoid)"),
                                                  (f"{comp}_trim", "median Trim collOffset "
                                                   "less constant"))):
                p = b.assign(val=b[col] - (fits[comp] if col.endswith("trim") else 0)).pivot(
                    index="el", columns="rot", values="val")
                vmax = np.nanpercentile(np.abs(s[["ca", "ce"]].to_numpy()), 99.5)
                im = ax.pcolormesh(p.columns, p.index, p.to_numpy(), cmap="RdBu_r",
                                   vmin=-vmax, vmax=vmax, shading="nearest")
                ax.set_xlabel("camera rotator angle [deg]")
                ax.set_ylabel("elevation [deg]")
                ax.set_title(f"{comp} [arcsec]: {lab}")
                plt.colorbar(im, ax=ax, label=f"{comp} [arcsec]")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    b.to_csv(run.path / "binned.csv", index=False, float_format="%.5g")
    run.write()
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
