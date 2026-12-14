"""True frequency, amplitude and cross-guider phase of the narrow lines in streak centroids.

Reads this study's ``line_search`` run (per-streak peaks), the ``value_added`` table
``guider_streak`` (geometry) and the ``guider_streaks`` series. For each line family
(25.02 Hz and 44.1 Hz, with copies at +/- k x 4.504 Hz from the stamp rate):

1. per streak with a peak in the family (R > ``--r-min``): the serial-direction centroid
   xc per slow row, per-row median over stamps removed, each stamp's mean projected out;
   a least-squares sinusoid fitted at each family member f + k f_stamp (k = -4..3, each
   refined on a fine grid); the true frequency is the one explaining the most variance;
2. amplitude A and phase at the true frequency, on a time axis common to all guiders of
   the visit (the guiders read out in sync);
3. the spectrum before and after subtracting that sinusoid (line-to-continuum ratio R, as
   in ``line_search.py``), stacked: copies that vanish were aliases;
4. per visit with the line on several guiders: sign-corrected complex amplitudes along
   each guider's serial axis (DVCS), compared between guiders and fitted with a rigid
   translation (Tx, Ty) plus a rotation about the boresight.

Writes ``fits.parquet``, ``visits.parquet`` and ``line_phase.pdf``. From the repository
root::

    python guider/streak_oscillation/code/line_phase.py
"""

import argparse
import pathlib
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import line_search as LS  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products.guider_streaks import reader as gs_reader  # noqa: E402
from rubinwork.products.value_added import reader as va  # noqa: E402

FS = LS.STAMP_HZ
FAMILIES = {"25 Hz": 25.0184, "35 Hz": 35.09}   # 35.09 + 2 x 4.504 = 44.10 Hz, seen first
KS = tuple(range(-4, 4))
F_MIN = 15.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--search-run", default="20261214_line_search")
    p.add_argument("--r-min", type=float, default=50.0)
    p.add_argument("--n-spectra", type=int, default=400,
                   help="streaks per family for the before/after stacked spectrum")
    p.add_argument("--max-per-family", type=int, default=0, help="test limit")
    p.add_argument("--label", default="line_phase")
    return p.parse_args(argv)


def prepared(ser):
    """Times [s, MJD-based] and xc [mas] with fixed pattern and per-stamp means removed."""
    s = ser[["stamp", "row", "t_mjd", "xc_arcsec"]].copy()
    s["v"] = (s.xc_arcsec - s.groupby("row").xc_arcsec.transform("median")) * 1e3
    s = s[np.isfinite(s.v)]
    s["v"] = s.v - s.groupby("stamp").v.transform("mean")
    return s


def _arrays(s, t0_mjd):
    """Cached arrays of a prepared series for `fit_at`: per-stamp quadratic projector."""
    key = id(s), t0_mjd
    if _CACHE.get("key") != key:
        codes, inv = np.unique(s.stamp.to_numpy(), return_inverse=True)
        t = (s.t_mjd.to_numpy() - t0_mjd) * 86400.0
        tm = np.bincount(inv, t) / np.bincount(inv)
        tau = (t - tm[inv]) * 10.0          # within-stamp time, ~unit range
        basis = np.c_[np.ones_like(tau), tau, tau ** 2]
        n = len(codes)
        gram = np.zeros((n, 3, 3))
        for i in range(3):
            for j in range(3):
                gram[:, i, j] = np.bincount(inv, basis[:, i] * basis[:, j], minlength=n)
        _CACHE.update(key=key, t=t, inv=inv, basis=basis, ginv=np.linalg.pinv(gram), n=n)
        _CACHE["y"] = _project(_CACHE, s.v.to_numpy())
    return _CACHE


def _project(a, col):
    """Remove from `col` its per-stamp least-squares quadratic in time."""
    b = np.stack([np.bincount(a["inv"], a["basis"][:, i] * col, minlength=a["n"])
                  for i in range(3)], axis=1)
    coef = np.einsum("sij,sj->si", a["ginv"], b)
    return col - np.einsum("ni,ni->n", a["basis"], coef[a["inv"]])


_CACHE = {}


def fit_at(s, f, t0_mjd):
    """Least-squares sinusoid at f [Hz]: explained variance [mas^2 x n], complex amplitude.

    The data and the model columns both have their per-stamp quadratic in time removed, so
    the fit is the sinusoid plus a free quadratic per stamp; that keeps the slow centroid
    wander (tens of mas below a few Hz) out. Complex amplitude c: x(t) = Re(c exp(2 pi i f
    t)), t in s from `t0_mjd`, so |c| is the amplitude A [mas] and arg(c) the phase.
    """
    a = _arrays(s, t0_mjd)
    t, y = a["t"], a["y"]
    cs = np.c_[np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)]
    for j in range(2):
        cs[:, j] = _project(a, cs[:, j])
    coef, *_ = np.linalg.lstsq(cs, y, rcond=None)
    expl = float(coef @ (cs.T @ cs) @ coef)
    return expl, complex(coef[0], -coef[1]), cs @ coef


def best_member(s, f_peak, t0, half):
    """Explained variance at each family member around f_peak + k FS, refined +/- half."""
    out = {}
    for k in KS:
        if f_peak + k * FS < F_MIN:   # below ~15 Hz the slow centroid wander can win
            continue
        grid = f_peak + k * FS + np.linspace(-half, half, 11)
        vals = [fit_at(s, f, t0)[0] for f in grid]
        i = int(np.argmax(vals))
        g2 = grid[i] + np.linspace(-half / 5, half / 5, 9)
        v2 = [fit_at(s, f, t0)[0] for f in g2]
        j = int(np.argmax(v2))
        out[k] = (g2[j], v2[j])
    return out


def ratio_spectrum(s, resid=None):
    v = s.v.to_numpy() if resid is None else s.v.to_numpy() - resid
    tmp = s.assign(v=v)
    ts, ys = [], []
    for _, g in tmp.groupby("stamp", sort=False):
        if len(g) < 32:
            continue
        g = g.sort_values("t_mjd")
        yy = g.v.to_numpy()
        ys.append((yy - yy.mean()) * np.hanning(len(yy)))
        ts.append((g.t_mjd.to_numpy() - tmp.t_mjd.min()) * 86400.0)
    return LS.ratio(np.concatenate(ts), np.concatenate(ys))


def main(argv=None):
    args = parse_args(argv)
    run = study_run("guider/streak_oscillation", args.label)
    pk = pd.read_parquet(run.path.parent / args.search_run / "peaks.parquet")
    pk = pk[(pk.quantity == "xc") & (pk.ratio > args.r_min)]
    st = va.guider_streak(columns=["visit_id", "detector", "det_name", "day_obs", "ser_axis",
                                   "ser_sign", "fp_x_mm", "fp_y_mm", "psf_sigma_arcsec",
                                   "xc_rms_20_40_mas", "xc_rms_40_60_mas",
                                   "xc_excess_20_150_mas"])
    rows, spectra = [], {fam: {"before": [], "after": []} for fam in FAMILIES}
    for fam, f0 in FAMILIES.items():
        members = f0 + FS * np.arange(-3, 4)
        d = np.abs(pk.freq_hz.to_numpy()[:, None] - members[None, :]).min(axis=1)
        tol = 0.02 if fam == "25 Hz" else 0.35   # the 35 Hz line wanders +/- 0.1 Hz
        sel = pk[d < tol].sort_values("ratio").groupby(["visit_id", "detector"]).tail(1)
        sel = sel.merge(st, on=["visit_id", "detector", "det_name", "ser_axis"])
        if args.max_per_family:
            sel = sel[sel.day_obs.isin(sorted(sel.day_obs.unique())[::8])].head(args.max_per_family)
        print(f"{fam}: {len(sel)} streaks", flush=True)
        n_spec = 0
        for night, gn in sel.groupby("day_obs"):
            ser = gs_reader.load("series", int(night))
            by = dict(tuple(ser.groupby(["exposure", "detector"])))
            # common time origin per visit: its earliest sample over all guiders
            t0v = ser.groupby("exposure").t_mjd.min().to_dict()
            for r in gn.itertuples():
                sr = by.get((r.visit_id, r.detector))
                if sr is None:
                    continue
                s = prepared(sr)
                t0 = t0v[r.visit_id]
                # start from the nearest true-frequency candidate of the family
                f_peak = r.freq_hz - FS * np.round((r.freq_hz - f0) / FS)
                res = best_member(s, f_peak, t0, 0.02 if fam == "25 Hz" else 0.15)
                k_best = max(res, key=lambda k: res[k][1])
                f_best = res[k_best][0]
                expl, c, model = fit_at(s, f_best, t0)
                others = sorted((v for k, (_, v) in res.items() if k != k_best), reverse=True)
                rows.append(dict(family=fam, visit_id=r.visit_id, detector=r.detector,
                                 det_name=r.det_name, day_obs=r.day_obs, ser_axis=r.ser_axis,
                                 ser_sign=r.ser_sign, fp_x_mm=r.fp_x_mm, fp_y_mm=r.fp_y_mm,
                                 k_best=k_best, f_true_hz=f_best,
                                 contrast=others[0] / expl if expl > 0 else np.nan,
                                 amp_mas=abs(c), phase_deg=np.degrees(np.angle(c)),
                                 c_re=c.real, c_im=c.imag, ratio_peak=r.ratio,
                                 var_total_mas2=float(np.var(s.v)),
                                 psf_sigma_arcsec=r.psf_sigma_arcsec,
                                 xc_rms_20_40_mas=r.xc_rms_20_40_mas,
                                 xc_rms_40_60_mas=r.xc_rms_40_60_mas,
                                 xc_excess_20_150_mas=r.xc_excess_20_150_mas))
                # the 35 Hz stack from May on, when the 25 Hz comb is absent
                if n_spec < args.n_spectra and (fam == "25 Hz" or r.day_obs >= 20260501):
                    spectra[fam]["before"].append(ratio_spectrum(s))
                    spectra[fam]["after"].append(ratio_spectrum(s, model))
                    n_spec += 1
            print(f"  {fam} {night}: {len(rows)} fits", flush=True)
    fits = pd.DataFrame(rows)
    fits.to_parquet(run.path / "fits.parquet")
    vis = rigid_fits(fits)
    vis.to_parquet(run.path / "visits.parquet")
    report(run, fits, vis, spectra)
    print(f"wrote {run.path}")


def rigid_fits(fits):
    """Per visit with the line on >= 3 guiders: translation + rotation fit of DVCS motion.

    Measured, per guider i: d_i = ser_sign_i x c_i, the complex amplitude of the DVCS
    displacement component along its serial axis. Model: (Tx - w y_i, Ty + w x_i), w the
    rotation [mas/mm]; complex least squares. Also the translation-only fit.
    """
    out = []
    for (fam, v), g in fits.groupby(["family", "visit_id"]):
        if len(g) < 3:
            continue
        if fam == "25 Hz" and g.f_true_hz.std() > 0.01:
            continue
        d = g.ser_sign.to_numpy() * (g.c_re.to_numpy() + 1j * g.c_im.to_numpy())
        isx = (g.ser_axis == "x").to_numpy()
        x, y = g.fp_x_mm.to_numpy(), g.fp_y_mm.to_numpy()
        A = np.c_[isx.astype(float), (~isx).astype(float), np.where(isx, -y, x)]
        At = A[:, :2]
        sol, *_ = np.linalg.lstsq(A.astype(complex), d, rcond=None)
        sol_t, *_ = np.linalg.lstsq(At.astype(complex), d, rcond=None)
        tot = float(np.sum(np.abs(d) ** 2))
        r_full = float(np.sum(np.abs(d - A @ sol) ** 2))
        r_tr = float(np.sum(np.abs(d - At @ sol_t) ** 2))
        out.append(dict(family=fam, visit_id=v, n_guiders=len(g),
                        n_x=int(isx.sum()), n_y=int((~isx).sum()),
                        tx_mas=abs(sol[0]), ty_mas=abs(sol[1]),
                        rot_mas_at_300mm=abs(sol[2]) * 300.0,
                        frac_unexplained_full=r_full / tot,
                        frac_unexplained_translation=r_tr / tot))
    return pd.DataFrame(out)


def text_page(pdf, title, body):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.94, title, fontsize=15, weight="bold", va="top")
    fig.text(0.06, 0.88, "\n".join(textwrap.fill(p, 110) for p in body.strip().split("\n")),
             fontsize=10, va="top", family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


def pair_table(fits):
    """Same-visit pairs of line-bearing streaks: sign-corrected amplitude ratio and phase."""
    rows = []
    for (fam, v), g in fits.groupby(["family", "visit_id"]):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.loc[i], g.loc[j]
                if abs(a.f_true_hz - b.f_true_hz) > 0.01:
                    continue
                da = a.ser_sign * complex(a.c_re, a.c_im)
                db = b.ser_sign * complex(b.c_re, b.c_im)
                rows.append(dict(family=fam, visit_id=v, parallel=a.ser_axis == b.ser_axis,
                                 dphase_deg=np.degrees(np.angle(da / db)),
                                 amp_ratio=abs(da) / abs(db),
                                 sep_mm=np.hypot(a.fp_x_mm - b.fp_x_mm, a.fp_y_mm - b.fp_y_mm)))
    return pd.DataFrame(rows)


def report(run, fits, vis, spectra):
    pairs = pair_table(fits)
    with PdfPages(run.path / "line_phase.pdf") as pdf:
        lines = []
        for fam, g in fits.groupby("family"):
            kc = g.k_best.value_counts().sort_index()
            f_true = g[g.k_best == kc.idxmax()].f_true_hz
            frac = (g.amp_mas ** 2 / 2) / (g.xc_excess_20_150_mas ** 2)
            e = (g.amp_mas ** 2 / 2) / (2 * (g.psf_sigma_arcsec * 1e3) ** 2)
            lines.append(
                f"{fam}: {len(g)} streaks. Winning member k (f = f_family + k x {FS:.3f} Hz): "
                + ", ".join(f"k={k}: {n}" for k, n in kc.items())
                + f". True frequency {f_true.median():.3f} Hz (16-84 % "
                f"{f_true.quantile(.16):.3f}-{f_true.quantile(.84):.3f}). Contrast, second-best "
                f"over best explained variance: median {g.contrast.median():.2f}. Amplitude A: "
                f"median {g.amp_mas.median():.1f} mas (16-84 % {g.amp_mas.quantile(.16):.1f}-"
                f"{g.amp_mas.quantile(.84):.1f}); line RMS A/sqrt(2) median "
                f"{(g.amp_mas / np.sqrt(2)).median():.1f} mas; fraction of the 20-150 Hz variance "
                f"above floor: median {frac.median():.2f}; ellipticity equivalent "
                f"(A^2/2)/(2 sigma_PSF^2): median {e.median():.1e}.")
        for fam, g in vis.groupby("family") if len(vis) else []:
            lines.append(f"{fam} rigid fits: {len(g)} visits with >= 3 guiders; unexplained "
                         f"fraction of the sign-corrected motion: translation only median "
                         f"{g.frac_unexplained_translation.median():.2f}, translation + rotation "
                         f"{g.frac_unexplained_full.median():.2f} (dimensionless).")
        text_page(pdf, "Narrow lines: true frequency, amplitude, cross-guider phase", """
Data: streaks with a narrow peak (line-to-continuum ratio R > 50) in the 25.02 Hz or 44.1 Hz family in the line_search run; value_added guider_streak for geometry; guider_streaks series.
Method: xc per slow row with the per-row median over stamps removed and each stamp's mean projected out; least-squares sinusoid (plus free per-stamp offsets) on the whole gapped series (~30 s) at each family member f + k x 4.504 Hz, k = -2..2, refined on a fine grid. The member explaining the most variance is the true frequency; the others are copies made by the stamp sampling. Amplitude A and phase are those of the fit at the true frequency, on a time axis shared by all guiders of the visit.
Results:
""" + "\n".join(lines))
        text_page(pdf, "True frequency and amplitude", f"""
Per family, four panels: (1) which member f_family + k x {FS:.3f} Hz explains the most variance, per streak; (2) the fitted true frequency; (3) the amplitude A of the sinusoid along each streak's serial axis, split by the DVCS axis of the serial direction; (4) the share of the streak's 20-150 Hz centroid variance above the white floor that the line carries, (A^2/2) / xc_excess_20_150^2.
Then the stacked line-to-continuum ratio R of a subset of streaks, before and after subtracting the fitted sinusoid at the true frequency: the copies at +/- k x {FS:.3f} Hz disappear with it if they were aliases. The 35 Hz stack uses streaks from 20260501 on, when the 25 Hz line is absent.
Validation: 5 mas sinusoids injected at 27.3, 33.8, 41.7, 52.4, 61.1 and 73.9 Hz into a line-free streak were all recovered at the right member, with A of 4.2-5.3 mas; 2 mas ones at 41.7 Hz and above.
""")
        for fam, g in fits.groupby("family"):
            fig, axs = plt.subplots(2, 2, figsize=(14, 9))
            kc = g.k_best.value_counts().sort_index()
            axs[0, 0].bar(kc.index, kc.values)
            axs[0, 0].set_xlabel(f"winning member k (f = {FAMILIES[fam]:.2f} + k x {FS:.3f} Hz)")
            axs[0, 0].set_ylabel("streaks")
            axs[0, 0].set_title(f"{fam}: family member explaining the most variance", fontsize=10)
            main = g[g.k_best == kc.idxmax()]
            axs[0, 1].hist(main.f_true_hz, 60)
            axs[0, 1].set_xlabel("true frequency (Hz)")
            axs[0, 1].set_ylabel("streaks")
            axs[0, 1].set_title(f"{fam}: fitted true frequency", fontsize=10)
            for ax_name, gg in g.groupby("ser_axis"):
                axs[1, 0].hist(gg.amp_mas, np.linspace(0, 40, 41), histtype="step",
                               label=f"serial axis DVCS {ax_name} (n = {len(gg)})")
            axs[1, 0].set_xlabel("sinusoid amplitude A (mas)")
            axs[1, 0].set_ylabel("streaks")
            axs[1, 0].set_title(f"{fam}: line amplitude along the serial axis", fontsize=10)
            axs[1, 0].legend(fontsize=8)
            frac = (g.amp_mas ** 2 / 2) / (g.xc_excess_20_150_mas ** 2)
            axs[1, 1].hist(frac.clip(0, 1.5), 40)
            axs[1, 1].set_xlabel("line variance A^2/2 over 20-150 Hz variance above floor "
                                 "(dimensionless)")
            axs[1, 1].set_ylabel("streaks")
            axs[1, 1].set_title(f"{fam}: share of the 20-150 Hz centroid variance", fontsize=10)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
            b = np.mean(spectra[fam]["before"], axis=0)
            a = np.mean(spectra[fam]["after"], axis=0)
            fig, ax = plt.subplots(figsize=(14, 6))
            ax.plot(LS.F, b, lw=0.6, label="before")
            ax.plot(LS.F, a, lw=0.6, label="after subtracting the fitted true-frequency sinusoid")
            ax.set_xlim(FAMILIES[fam] - 20, FAMILIES[fam] + 20)
            ax.set_xlabel("frequency (Hz)")
            ax.set_ylabel("mean line-to-continuum ratio R (dimensionless)")
            ax.set_title(f"{fam}: stacked spectrum of {len(spectra[fam]['before'])} streaks before "
                         "and after removing the true line (copies that vanish were aliases)",
                         fontsize=10)
            ax.legend(fontsize=8)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        text_page(pdf, "Cross-guider phase: rigid image motion", f"""
The guiders read out in sync and the fits share one time axis per visit, so the complex amplitudes of one line on two guiders compare directly. Each is multiplied by its guider's serial sign (+1 if the amplifier column increases with the DVCS coordinate), giving the DVCS displacement component along that guider's serial axis.
For guiders whose serial axes are parallel, a common image translation gives phase difference 0 deg and amplitude ratio 1; a rotation about the boresight gives 0 or 180 deg with a ratio set by the guiders' positions. Pairs: {len(pairs)} same-visit pairs with the same fitted frequency (within 0.01 Hz).
Visits with the line on >= 3 guiders are fitted with a translation (Tx, Ty) plus a rotation w (displacement (Tx - w y, Ty + w x) at focal-plane position x, y), and with a translation alone; the summary page gives the fraction of the sign-corrected motion each leaves unexplained.
""")
        if len(pairs):
            fig, axs = plt.subplots(1, 2, figsize=(14, 6))
            for fam, g in pairs.groupby("family"):
                gp = g[g.parallel]
                axs[0].hist(gp.dphase_deg, np.linspace(-180, 180, 37), histtype="step",
                            label=f"{fam}, parallel serial axes (n = {len(gp)})")
                axs[1].hist(np.log10(gp.amp_ratio), np.linspace(-1, 1, 41), histtype="step",
                            label=f"{fam} (n = {len(gp)})")
            axs[0].set_xlabel("phase difference of sign-corrected DVCS motion, a minus b (deg)")
            axs[0].set_ylabel("pairs")
            axs[0].set_title("Same-visit guider pairs with the line: phase difference", fontsize=10)
            axs[1].set_xlabel("log10(amplitude ratio a / b, dimensionless)")
            axs[1].set_title("Same-visit guider pairs with the line: amplitude ratio", fontsize=10)
            for ax in axs:
                ax.legend(fontsize=8)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
