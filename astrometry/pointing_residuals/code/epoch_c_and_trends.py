"""Extra pages for the epoch report: epoch C before/after, and trends over A1, B and C.

Optics part of the error. MTAOS sends collOffset (ca, ce) = 20 arcsec/mm x M^T Trim; a
collOffset changes the error r by (-ca, +ce). So for every visit

    r_mount = r + (-ca, +ce)   where no collOffset was applied (A1),
    r_mount = r                where it was (B, C),

is the error with the Trim's optical pointing corrected in every epoch, and
r_mount - (-ca, +ce) = r_mount + (ca, -ce) is the error had nothing corrected it.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from pointing_heatmaps import AZ_EDGES, EL_EDGES, ROT_EDGES, binned, heat
from rubinwork.common.utils import nmad
from rubinwork.products.lut_astrometry.builders.build import MTAOS_COLLIMATION_DOF, _git_yaml
from rubinwork.products.value_added import reader as va

W, H = 11, 8.5
TREND_EPOCHS = ("A1", "B", "C")
NIGHT_TERMS = ["IA", "CA", "AN", "AW", "IE", "TF"]   # NPAE fixed at 0 for single nights
MIN_NIGHT = 150                                      # exposures for a single-night fit
COLORS = {"xel": "#2a6fdb", "el": "#e8833a", "rot": "#5b8c3a"}


def rotation_fit(v):
    """Huber fit of signed ΔRot to (1, cos R, sin R, cos 2R, sin 2R) x (1, cos E)."""
    R = np.deg2rad(v.rotator_angle_deg.to_numpy(float))
    E = np.deg2rad(v.altitude_deg.to_numpy(float))
    base = [np.ones_like(R), np.cos(R), np.sin(R), np.cos(2 * R), np.sin(2 * R)]
    X = np.column_stack(base + [b * np.cos(E) for b in base])
    y = v.bt_delta_rot_signed_arcsec.to_numpy(float)
    r = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    return y - X @ r.params


def collimation(v):
    """(ca, ce) [arcsec] MTAOS sends, or would send, for each visit's Trim."""
    mat = np.asarray(_git_yaml("v0.24.4", "MTAOS/v14/_init.yaml")["pointing_correction_matrix"],
                     float)[:10]
    t = va.visits((int(v.day_obs.min()), int(v.day_obs.max())),
                  columns=[f"dof{i}" for i in range(10)])
    t = v[["visit_id"]].merge(t, on="visit_id", how="left")
    trim = np.zeros((len(t), 10))
    trim[:, MTAOS_COLLIMATION_DOF] = t[[f"dof{i}" for i in MTAOS_COLLIMATION_DOF]].to_numpy(float)
    ca, ce = (20.0 * trim @ mat).T
    return ca, ce


def c_summary_pages(pdf, vc):
    vc = vc[vc.bt_delta_rot_signed_arcsec.notna()].copy()
    vc["rot_after"] = rotation_fit(vc)
    rows = [("cross-elevation ΔA cos E", "pointing_dxel_arcsec", "res_xel"),
            ("elevation ΔE", "pointing_del_arcsec", "res_el"),
            ("signed ΔRot", "bt_delta_rot_signed_arcsec", "rot_after")]
    for xcol, xedges, xlabel in (("az360", AZ_EDGES, "azimuth [deg]"),
                                 ("rotator_angle_deg", ROT_EDGES, "camera rotator angle [deg]")):
        fig, axes = plt.subplots(3, 2, figsize=(W * 1.05, H * 1.25))
        for k, (lab, before, after) in enumerate(rows):
            mb, _ = binned(vc, before, xcol, xedges)
            ma, _ = binned(vc, after, xcol, xedges)
            lim = np.nanpercentile(np.abs(np.r_[mb.ravel(), ma.ravel()]), 99)
            for j, (m, when) in enumerate(((mb, "before"), (ma, "after"))):
                heat(axes[k, j], m, xedges, EL_EDGES, -lim, lim, "RdBu_r",
                     f"median {lab} [arcsec]", xlabel)
                what = ("TPOINT fit" if k < 2 else "rotator fit, not a TPOINT term")
                axes[k, j].set_title(f"{lab} [arcsec], {when}"
                                     + (f" ({what})" if when == "after" else ""), fontsize=10)
        fig.suptitle(f"Epoch C (2026-10-29 to 12-16, n = {len(vc)}): median error before and "
                     f"after correction vs elevation and {xlabel.split(' [')[0]}", fontsize=12)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    return vc


def c_histograms(pdf, vc):
    fig, axes = plt.subplots(1, 3, figsize=(W * 1.35, H * 0.55))
    for ax, (lab, before, after, col) in zip(axes, (
            ("cross-elevation ΔA cos E", "pointing_dxel_arcsec", "res_xel", COLORS["xel"]),
            ("elevation ΔE", "pointing_del_arcsec", "res_el", COLORS["el"]),
            ("signed ΔRot", "bt_delta_rot_signed_arcsec", "rot_after", COLORS["rot"]))):
        b, a = vc[before].to_numpy(float), vc[after].to_numpy(float)
        lo, hi = np.percentile(np.r_[b, a], [0.5, 99.5])
        bins = np.linspace(lo, hi, 80)
        ax.hist(b, bins, histtype="step", lw=2, color="0.55",
                label=f"before: median {np.median(b):+.1f}, nMAD {nmad(b):.1f}")
        ax.hist(a, bins, histtype="step", lw=2, color=col,
                label=f"after: median {np.median(a):+.1f}, nMAD {nmad(a):.1f}")
        ax.set_xlabel(f"{lab} [arcsec]")
        ax.set_ylabel("exposures per bin")
        ax.set_title(f"{lab} [arcsec], epoch C", fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle(f"Epoch C: distribution of the error before and after correction "
                 f"(n = {len(vc)}; ΔRot after the rotator fit)", fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def huber_trend(days, y):
    X = sm.add_constant(days)
    r = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    return r.params, r.bse


def trend_pages(pdf, data):
    v = pd.concat([data[ep].assign(epoch=ep) for ep in TREND_EPOCHS], ignore_index=True)
    ca, ce = collimation(v)
    applied = v.epoch.isin(["B", "C"]).to_numpy()
    v["mount_xel"] = v.pointing_dxel_arcsec + np.where(applied, 0.0, -ca)
    v["mount_el"] = v.pointing_del_arcsec + np.where(applied, 0.0, ce)
    v["optics_xel"], v["optics_el"] = ca, -ce      # what the Trim adds if uncorrected
    th = va.join_consdb(v[["visit_id"]].copy(), groups=("thermal",))
    v = v.merge(th[["visit_id", "outside_temp", "truss_temp_mean_c"]], on="visit_id", how="left")

    g = v.groupby("day_obs")
    n = g[["pointing_dxel_arcsec", "pointing_del_arcsec", "mount_xel", "mount_el",
           "optics_xel", "optics_el", "outside_temp", "truss_temp_mean_c"]].median()
    n["epoch"] = g.epoch.first()
    n["n"] = g.size()
    n["date"] = pd.to_datetime(n.index.astype(str))
    t0 = n.date.min()
    n["days"] = (n.date - t0).dt.days.to_numpy(float)

    lines = []
    # Within-epoch slopes: a steady drift shows inside each epoch, steps between epochs do not.
    for c in ("mount_xel", "mount_el"):
        for ep in TREND_EPOCHS:
            s = n[(n.epoch == ep) & n[c].notna()]
            par, err = huber_trend(s.days, s[c].to_numpy(float))
            lines.append(f"{c} within {ep}: Huber slope {par[1] * 100:+.2f} ± {err[1] * 100:.2f} "
                         f"arcsec per 100 days, n = {len(s)} nights over "
                         f"{s.days.max() - s.days.min():.0f} days")

    # Per-night TPOINT fits of the mount part.
    rows = []
    for day, s in v.groupby("day_obs"):
        if len(s) < MIN_NIGHT:
            continue
        s = s.assign(pointing_dxel_arcsec=s.mount_xel, pointing_del_arcsec=s.mount_el)
        try:
            p, e = _night_fit(s)
        except Exception:
            continue
        rows.append({"day_obs": day, **{t: p[t] for t in NIGHT_TERMS},
                     **{f"{t}_err": e[t] for t in NIGHT_TERMS}})
    nt = pd.DataFrame(rows).set_index("day_obs").join(n[["date", "days", "epoch"]])

    fig, axes = plt.subplots(3, 1, figsize=(W * 1.3, H * 1.15), sharex=True)
    for ax, (cols, title) in zip(axes, (
            (("pointing_dxel_arcsec", "pointing_del_arcsec"), "as measured (A1 without the "
             "MTAOS collimation offset, B and C with it)"),
            (("mount_xel", "mount_el"), "mount and model part: the Trim's optical pointing "
             "corrected in every epoch"),
            (("optics_xel", "optics_el"), "optics part: the Trim's pointing, 20 arcsec/mm "
             "x M^T Trim, as it adds to r if uncorrected"))):
        for c, axn, colr in zip(cols, ("cross-elevation", "elevation"),
                                (COLORS["xel"], COLORS["el"])):
            y = n[c].to_numpy(float)
            ok = np.isfinite(y)
            par, err = huber_trend(n.days[ok], y[ok])
            pr = stats.pearsonr(n.days[ok], y[ok])[0]
            sr = stats.spearmanr(n.days[ok], y[ok])[0]
            ax.plot(n.date, y, "o", ms=3.5, color=colr,
                    label=f"{axn}: slope {par[1] * 100:+.2f} ± {err[1] * 100:.2f} arcsec per "
                          f"100 days (Pearson r {pr:+.2f}, Spearman rho {sr:+.2f})")
            ax.plot(n.date, par[0] + par[1] * n.days, "-", color=colr, lw=1)
            lines.append(f"{c}: Huber slope {par[1] * 100:+.2f} ± {err[1] * 100:.2f} arcsec "
                         f"per 100 days, Pearson r {pr:+.2f}, Spearman rho {sr:+.2f}, "
                         f"n = {ok.sum()} nights")
        allv = n[list(cols)].to_numpy(float)
        lo, hi = np.nanpercentile(allv, [1, 99])
        pad = 0.15 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_ylabel("nightly median [arcsec]")
        ax.set_title(f"Nightly median error [arcsec]: {title}", fontsize=10)
        ax.legend(fontsize=7.5, loc="best")
        _shade(ax)
    fig.suptitle("Pointing error vs date, epochs A1, B and C (encoder-derived minus "
                 "plate-solved; Huber linear trends)", fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(W * 1.35, H * 1.2), sharex=True)
    for ax, t in zip(axes.ravel(), NIGHT_TERMS):
        y, e = nt[t].to_numpy(float), nt[f"{t}_err"].to_numpy(float)
        ok = np.isfinite(y) & (e < np.nanpercentile(e, 95))
        par, err = huber_trend(nt.days[ok], y[ok])
        pr = stats.pearsonr(nt.days[ok], y[ok])[0]
        ax.errorbar(nt.date[ok], y[ok], yerr=e[ok], fmt="o", ms=3, color="#2a6fdb", lw=0.8)
        ax.plot(nt.date, par[0] + par[1] * nt.days, "-", color="#e8833a", lw=1,
                label=f"slope {par[1] * 100:+.2f} ± {err[1] * 100:.2f} arcsec per 100 days, "
                      f"Pearson r {pr:+.2f}")
        lo, hi = np.nanpercentile(y[ok], [2, 98])
        pad = 0.25 * (hi - lo) + 1
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(f"Δ{t} [arcsec]")
        ax.set_title(f"Per-night Δ{t} [arcsec], mount and model part", fontsize=10)
        ax.legend(fontsize=7.5)
        _shade(ax)
        lines.append(f"night fits Δ{t}: slope {par[1] * 100:+.2f} ± {err[1] * 100:.2f} arcsec "
                     f"per 100 days, Pearson r {pr:+.2f}, n = {ok.sum()} nights")
    ax = axes.ravel()[-2]
    for c, lab, colr in (("truss_temp_mean_c", "TMA truss (mean of 2 sensors)", "#7a4fb5"),
                         ("outside_temp", "outside air", "0.4")):
        ax.plot(n.date, n[c], "o", ms=3, color=colr, label=lab)
    ax.set_ylabel("nightly median [°C]")
    ax.set_title("Nightly median temperature [°C]", fontsize=10)
    ax.legend(fontsize=7.5)
    _shade(ax)
    ax = axes.ravel()[-1]
    ax.plot(n.date, n.n, "o", ms=3, color="0.3")
    ax.set_ylabel("exposures per night")
    ax.set_title("Plate-solved exposures per night", fontsize=10)
    _shade(ax)
    fig.suptitle(f"Per-night TPOINT term changes fit to the mount and model part "
                 f"(nights with >= {MIN_NIGHT} exposures; NPAE fixed at 0), and temperature",
                 fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(W * 1.2, H * 0.55))
    for ax, c, lab, colr in ((axes[0], "mount_xel", "cross-elevation", COLORS["xel"]),
                             (axes[1], "mount_el", "elevation", COLORS["el"])):
        ok = n.truss_temp_mean_c.notna() & n[c].notna()
        x, y = n.truss_temp_mean_c[ok], n[c][ok]
        pr, sr = stats.pearsonr(x, y)[0], stats.spearmanr(x, y)[0]
        for ep, mk in zip(TREND_EPOCHS, ("o", "s", "^")):
            m = (n.epoch[ok] == ep)
            ax.plot(x[m], y[m], mk, ms=4, color=colr, alpha=0.8, label=f"epoch {ep}")
        ax.set_xlabel("nightly median TMA truss temperature [°C]")
        ax.set_ylabel(f"nightly median {lab} error, mount part [arcsec]")
        ax.set_title(f"{lab}: Pearson r {pr:+.2f}, Spearman rho {sr:+.2f}, n = {ok.sum()} "
                     "nights", fontsize=10)
        ax.legend(fontsize=8)
        lines.append(f"{c} vs truss temperature: Pearson r {pr:+.2f}, Spearman rho {sr:+.2f}, "
                     f"n = {ok.sum()} nights")
    fig.suptitle("Is the drift time or temperature? Nightly median mount-part error vs TMA "
                 "truss temperature", fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return n, nt, lines


def _night_fit(s):
    from rubinwork.tpoint import design
    X, y, names = design(s)
    keep = [names.index(t) for t in NIGHT_TERMS]
    r = sm.RLM(y, X[:, keep], M=sm.robust.norms.HuberT()).fit()
    return dict(zip(NIGHT_TERMS, r.params)), dict(zip(NIGHT_TERMS, r.bse))


def _shade(ax):
    import matplotlib.dates as mdates
    from rubinwork.tpoint import EPOCHS
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for ep in TREND_EPOCHS:
        a, b, _ = EPOCHS[ep]
        ax.axvspan(pd.Timestamp(str(a)), pd.Timestamp(str(b)), color="0.93", zorder=0)
