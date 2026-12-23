"""Step 3b: is the hexapod state recovered from the wavefront the physical state the
pointing sees?

Reads ``pointing_visits.parquet`` (``pointing_table.py``). Residual convention
(`rubinwork.tpoint`): r = encoder-derived − plate-solved, arcsec, (cross-el, el). For a
hexapod DOF vector x, (ca, ce)(x) is the MTAOS collimation-offset convention and
Q(x) = (ca, −ce)(x) is its contribution to r if left uncorrected: the collOffset, applied
as +CA and +IE, adds −Q(Trim) to r. Adding the collOffset back,

    r' = r + Q(collOffset) = TP(az, el) + s·Q(x_phys) + noise,
    x_phys = LUT + Trim + u = −dev − x_other,

with s = 1 (the *_astro rows equal the deployed matrix to 0.7 %). Fit

    r' = TP(az, el) [+ rotator shapes] + α·Q(Trim) + β·Q(LUT) + γ·Q(dev)

per axis. H1 (dev physical): α = β = 0, γ = −1. H2 (dev not physical, sag u smooth and
absorbed by TP): α = β = 1, γ = 0. A physical fraction f gives γ = −f, α = 1 − f. The LUT
is a function of (El, Rot), so β is only fitted without rotator shapes and only its
rotator dependence constrains it.

Tests:

- **A, maps**: per epoch, binned (El, Rot) medians of r' after a TPOINT fit, against the
  same for the H1 prediction −Q(dev) and the H2 prediction Q(LUT + Trim).
- **B, per visit**: the joint Huber fit, with an instrumental-variable (IV) version for
  the noise in dev: Q(dev) is replaced by its projection on the previous and next visits'
  Q(dev) on the same night (within 10 min). Errors from a night-block bootstrap.
- **C, pairs**: consecutive visits on one night within 5 min, the slew under 5 deg in El
  and cross-el: Δr' − ΔTP against ΔQ(Trim), ΔQ(LUT), ΔQ(dev). Classes: rotator pairs
  (|ΔRot| 2-15 deg), Trim-change pairs, and quiet pairs (no Trim change, |ΔRot| < 1 deg),
  whose scatter is the pair noise σ_pair.

Run from ``aos/astro_state/code``::

    python pointing_vs_state.py --table <run>/pointing_visits.parquet

writes ``pointing_vs_state.npz`` and ``pointing_vs_state.pdf`` into run
``<date>_pointing_vs_state``.
"""
import argparse
import pathlib

import matplotlib
import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork import tpoint  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402

AXES = ("xel", "el")
SOURCES = ("trim", "lut", "dev")
SPLIT = ("trimm2", "trimcam", "devm2", "devcam")
RESID_RMS_MAX_UM = 0.5          # recovery residual cut, µm of wavefront
N_BOOT = 100
EL_BINS = np.arange(20, 90, 10.0)
ROT_BINS = np.arange(-90, 91, 20.0)


def q_columns(v, src):
    """Q(x) = (ca, −ce)(x) in residual space, arcsec, shape (n, 2)."""
    return np.column_stack([v[f"ca_{src}"].to_numpy(float), -v[f"ce_{src}"].to_numpy(float)])


def prepare(path):
    v = pd.read_parquet(path)
    v = v[(v.hex_n_move.fillna(0) == 0) & v.colloff_ca.notna()].copy()
    co = np.column_stack([v.colloff_ca.to_numpy(float), -v.colloff_ce.to_numpy(float)])
    v["rp_xel"] = v.pointing_dxel_arcsec.to_numpy(float) + co[:, 0]
    v["rp_el"] = v.pointing_del_arcsec.to_numpy(float) + co[:, 1]
    for s in SOURCES:
        q = q_columns(v, s)
        v[f"q_{s}_xel"], v[f"q_{s}_el"] = q[:, 0], q[:, 1]
    # M2 (DOF 0-4) and camera (5-9) parts, from the P saved with the table.
    P = np.load(pathlib.Path(path).parent / "P_astro.npy")
    for s in ("trim", "dev"):
        X = v[[f"{s}_dof{k}" for k in range(10)]].to_numpy(float)
        for part, sl in (("m2", slice(0, 5)), ("cam", slice(5, 10))):
            cc = X[:, sl] @ P[:, sl].T
            v[f"q_{s}{part}_xel"], v[f"q_{s}{part}_el"] = cc[:, 0], -cc[:, 1]
    v["has_dev"] = v.dev_dof0.notna() & (v.resid_rms_um < RESID_RMS_MAX_UM)
    return v.sort_values("obs_start_mjd").reset_index(drop=True)


def neighbours(v, col, max_min=10.0):
    """Mean of the previous and next visits' `col` on the same night within `max_min`."""
    t = v.obs_start_mjd.to_numpy() * 1440.0
    x = v[col].to_numpy(float)
    night = v.day_obs.to_numpy()
    prev = np.r_[np.nan, x[:-1]]
    nxt = np.r_[x[1:], np.nan]
    okp = np.r_[False, (night[1:] == night[:-1]) & (np.diff(t) < max_min)]
    okn = np.r_[(night[1:] == night[:-1]) & (np.diff(t) < max_min), False]
    prev[~okp] = np.nan
    nxt[~okn] = np.nan
    return np.nanmean(np.column_stack([prev, nxt]), axis=1)


def stacked(v, sources, rotator, iv=False):
    """Stacked (xel, el) design: TPOINT terms [+ rotator shapes] and α, β, γ per axis."""
    X, y, names = tpoint.design(v.assign(pointing_dxel_arcsec=v.rp_xel,
                                         pointing_del_arcsec=v.rp_el), rotator=rotator)
    n = len(v)
    z = np.zeros(n)
    for s in sources:
        for ax in AXES:
            col = v[f"q_{s}_{ax}"].to_numpy(float)
            if iv and s == "dev":  # noqa: SIM102
                col = v[f"q_dev_{ax}_hat"].to_numpy(float)
            X = np.column_stack([X, np.concatenate([col, z] if ax == "xel" else [z, col])])
            names.append(f"{s}_{ax}")
    return X, y, names


def huber(X, y):
    r = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    return r.params, y - X @ r.params


def first_stage(v):
    """IV first stage: Q(dev) on the neighbours' Q(dev), per axis, plus the exogenous
    regressors; writes q_dev_<ax>_hat."""
    for ax in AXES:
        inst = neighbours(v, f"q_dev_{ax}")
        ok = np.isfinite(inst)
        Z = np.column_stack([np.ones(ok.sum()), inst[ok], v.loc[ok, f"q_trim_{ax}"],
                             v.loc[ok, f"q_lut_{ax}"]])
        c, *_ = np.linalg.lstsq(Z, v.loc[ok, f"q_dev_{ax}"].to_numpy(float), rcond=None)
        hat = np.full(len(v), np.nan)
        hat[ok] = Z @ c
        v[f"q_dev_{ax}_hat"] = hat
        v[f"iv_r2_{ax}"] = np.corrcoef(Z @ c, v.loc[ok, f"q_dev_{ax}"])[0, 1] ** 2
    return v


def fit_model(v, sources, rotator, iv=False, boot=True, seed=1):
    """Coefficients of `sources` per axis, night-block bootstrap errors, residual nMAD."""
    X, y, names = stacked(v, sources, rotator, iv)
    p, res = huber(X, y)
    keep = [i for i, nm in enumerate(names) if nm.rsplit("_", 1)[0] in sources]
    out = {names[i]: p[i] for i in keep}
    err = {k: np.nan for k in out}
    if boot:
        rng = np.random.default_rng(seed)
        nights = v.day_obs.unique()
        n = len(v)
        bs = []
        for _ in range(N_BOOT):
            pick = rng.choice(nights, len(nights))
            idx = np.concatenate([np.flatnonzero(v.day_obs.to_numpy() == d) for d in pick])
            rows = np.r_[idx, idx + n]
            pb, _ = huber(X[rows], y[rows])
            bs.append(pb[keep])
        bs = np.array(bs)
        err = {names[i]: s for i, s in zip(keep, bs.std(axis=0))}
    n = len(v)
    return dict(coef=out, err=err, nmad_xel=nmad(res[:n]), nmad_el=nmad(res[n:]), n=n)


def tp_only(v, col_xel, col_el):
    """Residual of a TPOINT-only Huber fit of the given column pair."""
    X, y, _ = tpoint.design(v.assign(pointing_dxel_arcsec=v[col_xel],
                                     pointing_del_arcsec=v[col_el]))
    _, res = huber(X, y)
    n = len(v)
    return res[:n], res[n:]


def binned(v, val):
    """Median of `val` in (El, Rot) bins: (len(EL_BINS)-1, len(ROT_BINS)-1)."""
    out = np.full((len(EL_BINS) - 1, len(ROT_BINS) - 1), np.nan)
    ie = np.digitize(v.altitude_deg, EL_BINS) - 1
    ir = np.digitize(v.rotator_angle_deg, ROT_BINS) - 1
    for a in range(out.shape[0]):
        for b in range(out.shape[1]):
            m = (ie == a) & (ir == b)
            if m.sum() >= 20:
                out[a, b] = np.median(val[m])
    return out


def pairs(v, max_min=5.0, max_slew_deg=5.0):
    """Consecutive visits on one night: differences of r' − TP fit and of Q(sources)."""
    t = v.obs_start_mjd.to_numpy() * 1440.0
    same = (v.day_obs.to_numpy()[1:] == v.day_obs.to_numpy()[:-1]) & (np.diff(t) < max_min)
    el = v.altitude_deg.to_numpy()
    az = v.azimuth_deg_consdb.to_numpy()
    dxel = ((np.diff(az) + 180) % 360 - 180) * np.cos(np.deg2rad(el[1:]))
    ok = same & (np.abs(np.diff(el)) < max_slew_deg) & (np.abs(dxel) < max_slew_deg) \
        & v.has_dev.to_numpy()[1:] & v.has_dev.to_numpy()[:-1]
    i = np.flatnonzero(ok)
    d = pd.DataFrame({"day_obs": v.day_obs.to_numpy()[i + 1],
                      "drot": np.diff(v.rotator_angle_deg.to_numpy())[i],
                      "dtrim": np.any(np.abs(np.diff(v[[f"trim_dof{k}" for k in range(10)]]
                                                     .to_numpy(float), axis=0)) > 0,
                                      axis=1)[i]})
    for ax in AXES:
        d[f"dr_{ax}"] = np.diff(v[f"rtp_{ax}"].to_numpy())[i]
        for s in SOURCES + SPLIT:
            d[f"dq_{s}_{ax}"] = np.diff(v[f"q_{s}_{ax}"].to_numpy())[i]
    return d


def pair_fit(d, sources):
    """Per axis Huber fit of Δ(r' − TP) on ΔQ(sources), no intercept."""
    out = {}
    for ax in AXES:
        X = np.column_stack([d[f"dq_{s}_{ax}"] for s in sources])
        y = d[f"dr_{ax}"].to_numpy()
        if len(y) < 30:
            continue
        r = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
        for s, c, e in zip(sources, r.params, r.bse):
            out[f"{s}_{ax}"] = (c, e)
        out[f"nmad_{ax}"] = nmad(y - X @ r.params)
        out["n"] = len(y)
    return out


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return st.pearsonr(a[ok], b[ok])[0], st.spearmanr(a[ok], b[ok])[0], ok.sum()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", required=True)
    ap.add_argument("--no-boot", action="store_true")
    a = ap.parse_args(argv)
    run = study_run("aos/astro_state", "pointing_vs_state")
    v = prepare(a.table)
    lines = ["Step 3b: pointing residual against the recovered hexapod state", "",
             f"table {a.table}",
             "r' = r + Q(collOffset); Q(x) = (ca, −ce)(x), arcsec. Fit r' = TP + α Q(Trim) "
             "+ β Q(LUT) + γ Q(dev).",
             "H1 (dev physical): α = β = 0, γ = −1.  H2 (dev not physical): α = β = 1, "
             "γ = 0.  Physical fraction f: γ = −f, α = 1 − f.",
             f"Cuts: no hexapod move in the exposure; recovery residual < {RESID_RMS_MAX_UM}"
             " µm; Huber; errors from a night-block bootstrap ({} resamples).".format(
                 0 if a.no_boot else N_BOOT), ""]
    results, maps, pair_res = {}, {}, {}
    for ep in sorted(v.epoch.unique()):
        e = v[(v.epoch == ep) & v.has_dev].copy()
        e = first_stage(e)
        rx, ry = tp_only(e, "rp_xel", "rp_el")
        e["rtp_xel"], e["rtp_el"] = rx, ry
        h1x, h1y = tp_only(e.assign(p1x=-e.q_dev_xel, p1y=-e.q_dev_el), "p1x", "p1y")
        h2x, h2y = tp_only(e.assign(p2x=e.q_lut_xel + e.q_trim_xel,
                                    p2y=e.q_lut_el + e.q_trim_el), "p2x", "p2y")
        maps[ep] = {"data_xel": binned(e, rx), "data_el": binned(e, ry),
                    "H1_xel": binned(e, h1x), "H1_el": binned(e, h1y),
                    "H2_xel": binned(e, h2x), "H2_el": binned(e, h2y)}
        lines.append(f"epoch {ep}: {len(e)} visits, {e.day_obs.nunique()} nights; "
                     f"r' after TPOINT nMAD {nmad(rx):.2f} (cross-el), {nmad(ry):.2f} (el) "
                     "arcsec")
        lines.append(f"   predicted after TPOINT, nMAD: H1 {nmad(h1x):.2f}, {nmad(h1y):.2f}; "
                     f"H2 {nmad(h2x):.2f}, {nmad(h2y):.2f} arcsec")
        for ax, dat in (("xel", rx), ("el", ry)):
            for H, pred in (("H1", h1x if ax == "xel" else h1y),
                            ("H2", h2x if ax == "xel" else h2y)):
                pr, sr, n = corr(dat, pred)
                X = sm.add_constant(pred)
                sl = sm.RLM(dat, X, M=sm.robust.norms.HuberT()).fit().params[1]
                lines.append(f"   {ax:3s} data vs {H} (per visit): Huber slope {sl:+.3f}, "
                             f"Pearson r {pr:+.3f}, Spearman rho {sr:+.3f}, n {n}")
        res = {}
        for label, kw in (("no rot", dict(sources=SOURCES, rotator=False)),
                          ("no rot, IV", dict(sources=SOURCES, rotator=False, iv=True)),
                          ("rot", dict(sources=("trim", "dev"), rotator=True)),
                          ("rot, IV", dict(sources=("trim", "dev"), rotator=True, iv=True)),
                          ("rot, split", dict(sources=SPLIT, rotator=True))):
            ee = e[np.isfinite(e.q_dev_xel_hat)] if kw.get("iv") else e
            res[label] = fit_model(ee, boot=not a.no_boot, **kw)
            c, er = res[label]["coef"], res[label]["err"]
            lines.append(f"   fit [{label:10s}] n {res[label]['n']:6d}: " + ", ".join(
                f"{k} {c[k]:+.3f}±{er[k]:.3f}" for k in c)
                + f"; resid nMAD {res[label]['nmad_xel']:.2f}, {res[label]['nmad_el']:.2f}")
        lines.append(f"   IV first-stage R² (dimensionless): xel {e.iv_r2_xel.iloc[0]:.2f}, "
                     f"el {e.iv_r2_el.iloc[0]:.2f}")
        results[ep] = res
        d = pairs(e)
        pr = {}
        for cls, m in (("all", np.ones(len(d), bool)),
                       ("rotator", (np.abs(d.drot) >= 2) & (np.abs(d.drot) <= 15)),
                       ("trim change", d.dtrim.to_numpy()),
                       ("quiet", (~d.dtrim) & (np.abs(d.drot) < 1))):
            dd = d[m]
            if cls == "quiet":
                pr[cls] = {"n": len(dd), "nmad_xel": nmad(dd.dr_xel), "nmad_el": nmad(dd.dr_el)}
                lines.append(f"   pairs [{cls:11s}] n {len(dd):5d}: σ_pair nMAD "
                             f"{pr[cls]['nmad_xel']:.2f} (cross-el), {pr[cls]['nmad_el']:.2f}"
                             " (el) arcsec")
                continue
            for srcs, tag in ((SOURCES, ""), (("lut",) + SPLIT, ", split")):
                fr = pair_fit(dd, srcs)
                pr[cls + tag] = fr
                if "n" in fr:
                    lines.append(f"   pairs [{cls + tag:18s}] n {fr['n']:5d}: " + ", ".join(
                        f"{s}_{ax} {fr[f'{s}_{ax}'][0]:+.3f}±{fr[f'{s}_{ax}'][1]:.3f}"
                        for ax in AXES for s in srcs))
        pair_res[ep] = (pr, d)
        lines.append("")
    print("\n".join(lines))

    np.savez(run.path / "pointing_vs_state.npz", el_bins=EL_BINS, rot_bins=ROT_BINS,
             **{f"{ep}__{k}": m for ep, mm in maps.items() for k, m in mm.items()},
             **{f"{ep}__{lab}__{k}": val for ep, rr in results.items()
                for lab, r in rr.items() for k, val in r["coef"].items()})
    with PdfPages(run.path / "pointing_vs_state.pdf") as pdf:
        for chunk in range(0, len(lines), 60):
            fig = plt.figure(figsize=(11, 8.5))
            fig.text(0.02, 0.98, "\n".join(lines[chunk:chunk + 60]), va="top",
                     family="monospace", fontsize=6.3)
            pdf.savefig(fig)
            plt.close(fig)
        for ep, mm in maps.items():
            fig, axs = plt.subplots(2, 3, figsize=(13, 8))
            for row, ax_name in enumerate(AXES):
                lim = np.nanpercentile(np.abs(np.r_[mm[f"data_{ax_name}"].ravel(),
                                                    mm[f"H1_{ax_name}"].ravel(),
                                                    mm[f"H2_{ax_name}"].ravel()]), 99)
                for col, (key, title) in enumerate((("data", "data r' after TPOINT"),
                                                    ("H1", "H1: −Q(dev)"),
                                                    ("H2", "H2: Q(LUT + Trim)"))):
                    ax = axs[row, col]
                    im = ax.pcolormesh(ROT_BINS, EL_BINS, mm[f"{key}_{ax_name}"],
                                       cmap="RdBu_r", vmin=-lim, vmax=lim)
                    ax.set_title(f"{title}, {ax_name}", fontsize=9)
                    ax.set_xlabel("rotator angle (deg)")
                    ax.set_ylabel("elevation (deg)")
                    fig.colorbar(im, ax=ax, label="median after TPOINT fit (arcsec)")
            fig.suptitle(f"Epoch {ep}: pointing residual and the two predictions, binned "
                         "median in (El, Rot), each after its own TPOINT fit")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        for ep, (pr, d) in pair_res.items():
            fig, axs = plt.subplots(2, 2, figsize=(11, 9))
            rot = (np.abs(d.drot) >= 2) & (np.abs(d.drot) <= 15)
            for row, ax_name in enumerate(AXES):
                for col, (s, lab) in enumerate((("dev", "−ΔQ(dev) (H1)"),
                                                ("lut", "ΔQ(LUT) (H2)"))):
                    ax = axs[row, col]
                    x = -d[f"dq_dev_{ax_name}"] if s == "dev" else d[f"dq_lut_{ax_name}"]
                    ax.hexbin(x[rot], d[f"dr_{ax_name}"][rot], gridsize=50, mincnt=1,
                              extent=(-15, 15, -15, 15), cmap="viridis")
                    ax.plot([-15, 15], [-15, 15], "w--", lw=1)
                    ax.set_xlabel(f"{lab}, {ax_name} (arcsec)")
                    ax.set_ylabel(f"Δ(r' − TP), {ax_name} (arcsec)")
                    ax.set_title(f"rotator pairs (|ΔRot| 2-15 deg), n {rot.sum()}",
                                 fontsize=9)
            fig.suptitle(f"Epoch {ep}: rotator pairs, measured pointing change against the "
                         "H1 and H2 predictions")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(run.path)


if __name__ == "__main__":
    main()
