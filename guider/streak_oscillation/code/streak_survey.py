"""Survey of guide-star streak motion over all guider_streaks nights: one PDF.

Reads ``value_added`` tables ``guider_streak``, ``guider_streak_pairs`` and
``visit_telemetry`` (current build), and the ``guider_streaks`` Welch spectra for the
combined spectral density. Pages, each group after a page describing it:

1. combined amplitude spectral density (ASD) of the serial-direction centroid, the
   fractional flux and the star-free control, over all good streaks;
2. band RMS distributions and the ellipticity equivalent;
3. band RMS against wind, elevation, louvers and visit ellipticity;
4. pair coherence and phase.

Run from the repository root::

    python guider/streak_oscillation/code/streak_survey.py
"""

import argparse
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products.guider_streaks import reader as gs_reader  # noqa: E402
from rubinwork.products.value_added import reader as va  # noqa: E402

GUIDERS = ["R00_SG0", "R00_SG1", "R04_SG0", "R04_SG1", "R40_SG0", "R40_SG1", "R44_SG0",
           "R44_SG1"]
BANDS = [(10, 20), (20, 40), (40, 60), (60, 100), (100, 250), (400, 600)]
MAX_CONTROL_MAS = 2.0   # pxc_rms_40_60: star-free columns quiet


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", default="streak_survey")
    return p.parse_args(argv)


def text_page(pdf, title, body):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.94, title, fontsize=15, weight="bold", va="top")
    wrapped = "\n".join(textwrap.fill(par, 110) if not par.startswith(("  ", "-")) else par
                        for par in textwrap.dedent(body).strip().split("\n"))
    fig.text(0.06, 0.88, wrapped, fontsize=10, va="top", family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


def corr(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return "n < 10"
    r = stats.pearsonr(x[m], y[m])[0]
    rho = stats.spearmanr(x[m], y[m])[0]
    return f"Pearson r = {r:+.2f}, Spearman rho = {rho:+.2f}, n = {m.sum()}"


def load():
    s = va.guider_streak()
    p = va.guider_streak_pairs()
    vt = va.visits(columns=["visit_id", "wind_speed_ms", "lut_elevation_deg",
                            "louvers_open_sum", "psf_e_azel_p50"]
                   + [f"sonic{i}_mag_mean_ms" for i in (123, 124, 125, 126)])
    vt["sonic_top_ms"] = vt[[f"sonic{i}_mag_mean_ms" for i in (123, 124, 125, 126)]].mean(axis=1)
    s = s.merge(vt.drop(columns=["day_obs", "seq_num"], errors="ignore"), on="visit_id",
                how="left")
    s["good"] = (~s.r40_bitflip_night.astype(bool)) & (s.pxc_rms_40_60_mas < MAX_CONTROL_MAS)
    return s, p


def combined_spectra(good):
    """Mean power, floor-subtracted mean power and percentiles of the ASD, 200-column ROIs."""
    keys = set(zip(good.visit_id, good.detector))
    floor = good.set_index(["visit_id", "detector"])
    parts = []
    for night in sorted(good.day_obs.unique()):
        sp = gs_reader.load("spectra", night)
        sp = sp[[k in keys for k in zip(sp.exposure, sp.detector)]]
        parts.append(sp)
    sp = pd.concat(parts, ignore_index=True).rename(columns={"exposure": "visit_id"})
    sp = sp.merge(floor[["roicols", "ser_axis", "xc_floor_mas_rthz", "pxc_floor_mas_rthz",
                         "flux_floor_pct_rthz"]].reset_index(), on=["visit_id", "detector"])
    sp = sp[sp.roicols == 200]
    sp["f"] = sp.freq_hz.round(3)
    fl = {"xc_arcsec": "xc_floor_mas_rthz", "pxc_arcsec": "pxc_floor_mas_rthz",
          "flux_adu": "flux_floor_pct_rthz"}
    out = []
    for (q, L, ax, f), g in sp[sp.quantity.isin(fl)].groupby(["quantity", "seg_len",
                                                              "ser_axis", "f"]):
        w = g.n_seg.to_numpy(float)
        p = g.asd.to_numpy() ** 2
        pf = g[fl[q]].to_numpy() ** 2
        out.append(dict(quantity=q, seg_len=L, ser_axis=ax, freq_hz=f, n=len(g),
                        asd_mean=np.sqrt((w * p).sum() / w.sum()),
                        excess_mean=np.sqrt(max((w * (p - pf)).sum() / w.sum(), 0.0)),
                        p16=np.percentile(g.asd, 16), p50=np.median(g.asd),
                        p84=np.percentile(g.asd, 84)))
    return pd.DataFrame(out)


def psd_pages(pdf, c):
    unit = {"xc_arcsec": "mas", "pxc_arcsec": "mas", "flux_adu": "percent"}
    name = {"xc_arcsec": "serial-direction centroid (xc)",
            "pxc_arcsec": "control: pseudo-centroid on star-free columns (pxc)",
            "flux_adu": "fractional streak flux"}
    for q in ("xc_arcsec", "flux_adu"):
        fig, axs = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
        for ax, axis in zip(axs, ("x", "y")):
            for L, col in ((128, "C0"), (64, "C1")):
                g = c[(c.quantity == q) & (c.seg_len == L) & (c.ser_axis == axis)]
                if not len(g):
                    continue
                n = int(g.n.max())
                ax.fill_between(g.freq_hz, g.p16, g.p84, color=col, alpha=0.15)
                ax.loglog(g.freq_hz, g.asd_mean, "-", color=col,
                          label=f"mean power, {L}-row segments ({n} streaks)")
                ax.loglog(g.freq_hz, g.excess_mean, "--", color=col,
                          label=f"mean power minus each streak's white floor, {L} rows")
                if q == "xc_arcsec":
                    k = c[(c.quantity == "pxc_arcsec") & (c.seg_len == L) & (c.ser_axis == axis)]
                    ax.loglog(k.freq_hz, k.asd_mean, ":", color=col,
                              label=f"control pxc, mean power, {L} rows")
            ax.axvspan(150, 700, color="0.92", zorder=0)
            ax.set_xlabel("frequency (Hz)")
            ax.set_title(f"Combined ASD of {name[q]}, serial axis along DVCS {axis}",
                         fontsize=10)
            ax.legend(fontsize=7)
        axs[0].set_ylabel(f"ASD ({unit[q]} / sqrt(Hz))")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def per_guider_psd(pdf, good):
    parts = []
    for night in sorted(good.day_obs.unique()):
        sp = gs_reader.load("spectra", night)
        parts.append(sp[(sp.quantity == "xc_arcsec") & (sp.seg_len == 64)])
    sp = pd.concat(parts).rename(columns={"exposure": "visit_id"})
    sp = sp.merge(good[["visit_id", "detector", "roicols"]], on=["visit_id", "detector"])
    sp = sp[sp.roicols == 200]
    sp["f"] = sp.freq_hz.round(3)
    fig, ax = plt.subplots(figsize=(11, 7))
    for det in GUIDERS:
        g = sp[sp.det_name == det]
        if not len(g):
            continue
        m = g.groupby("f").apply(lambda x: np.sqrt((x.n_seg * x.asd ** 2).sum() / x.n_seg.sum()),
                                 include_groups=False)
        ax.loglog(m.index, m.values, label=f"{det} ({g.visit_id.nunique()} streaks)")
    ax.axvspan(150, 700, color="0.92", zorder=0)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("ASD (mas / sqrt(Hz))")
    ax.set_title("Combined ASD of serial-direction centroid (xc) per guider, "
                 "mean power, 64-row segments", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def band_pages(pdf, g):
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    bins = np.logspace(-0.5, 2, 60)
    for ax, (lo, hi) in zip(axs.flat, BANDS):
        for axis in ("x", "y"):
            v = g[g.ser_axis == axis][f"xc_excess_{lo}_{hi}_mas"].dropna()
            ax.hist(v[v > 0], bins, histtype="step",
                    label=f"serial axis DVCS {axis}, median {v.median():.1f} mas, n = {len(v)}")
        k = g[f"pxc_rms_{lo}_{hi}_mas"].dropna()
        ax.hist(k[k > 0], bins, histtype="step", color="0.5",
                label=f"control pxc band RMS, median {k.median():.1f} mas")
        ax.set_xscale("log")
        ax.set_xlabel("band RMS above white floor (mas)")
        ax.set_ylabel("streaks")
        ax.set_title(f"xc band RMS above white floor, {lo}-{hi} Hz", fontsize=10)
        ax.legend(fontsize=7)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    e = g.xc_e_equiv.dropna()
    axs[0].hist(np.log10(e[e > 0]), 60, histtype="step")
    axs[0].set_xlabel("log10(ellipticity equivalent, dimensionless)")
    axs[0].set_ylabel("streaks")
    axs[0].set_title("Ellipticity equivalent (xc band RMS 20-150 Hz above floor)^2 / "
                     f"(2 sigma_PSF^2); median {e.median():.1e}", fontsize=10)
    m = np.isfinite(g.xc_e_equiv) & np.isfinite(g.psf_e_azel_p50) & (g.xc_e_equiv > 0)
    axs[1].hexbin(g.psf_e_azel_p50[m], np.log10(g.xc_e_equiv[m]), gridsize=50, mincnt=1,
                  cmap="viridis", bins="log")
    axs[1].set_xlabel("visit PSF |e|, median over CCDs (dimensionless)")
    axs[1].set_ylabel("log10(ellipticity equivalent, dimensionless)")
    axs[1].set_title("Ellipticity equivalent vs visit PSF |e|; "
                     + corr(g.psf_e_azel_p50[m].to_numpy(), g.xc_e_equiv[m].to_numpy()),
                     fontsize=9)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    data = [g[g.det_name == d].xc_excess_40_60_mas.dropna() for d in GUIDERS]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, 9), [f"{d}\n({len(v)})" for d, v in zip(GUIDERS, data)])
    ax.set_ylabel("xc band RMS above floor, 40-60 Hz (mas)")
    ax.set_title("xc band RMS above white floor, 40-60 Hz, per guider (streak counts)",
                 fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def env_pages(pdf, g):
    xs = [("sonic_top_ms", "top-ring wind speed, mean of sonics 123-126 (m/s)"),
          ("wind_speed_ms", "outside wind speed, weather tower (m/s)"),
          ("lut_elevation_deg", "telescope elevation (deg)"),
          ("louvers_open_sum", "dome louvers, equivalent fully open (count)"),
          ("psf_e_azel_p50", "visit PSF |e|, median over CCDs (dimensionless)")]
    for band in ((20, 40), (40, 60)):
        ycol = f"xc_excess_{band[0]}_{band[1]}_mas"
        fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
        for ax, (xc, lab) in zip(axs.flat, xs):
            m = np.isfinite(g[xc]) & np.isfinite(g[ycol])
            x, y = g[xc][m], g[ycol][m]
            lo, hi = np.percentile(x, [0.5, 99.5])
            ylo, yhi = np.percentile(y, [0.5, 99.5])
            ax.hexbin(x, y, gridsize=40, extent=(lo, hi, ylo, yhi), mincnt=1, cmap="viridis",
                      bins="log")
            edges = np.linspace(lo, hi, 11)
            idx = np.digitize(x, edges)
            cen = [0.5 * (edges[i - 1] + edges[i]) for i in range(1, 11)]
            med = [np.median(y[idx == i]) if (idx == i).sum() > 10 else np.nan
                   for i in range(1, 11)]
            ax.plot(cen, med, "r.-", label="binned median")
            ax.set_xlabel(lab)
            ax.set_ylabel(f"xc band RMS above floor, {band[0]}-{band[1]} Hz (mas)")
            ax.set_title(corr(x.to_numpy(), y.to_numpy()), fontsize=8)
            ax.legend(fontsize=7)
        axs.flat[-1].axis("off")
        fig.suptitle(f"xc band RMS above white floor, {band[0]}-{band[1]} Hz, vs "
                     "telemetry (heat map: streaks per cell)", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def pair_pages(pdf, p):
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    bins = np.linspace(0, 1, 41)
    for ax, (lo, hi) in zip(axs.flat, BANDS):
        c, k = p[f"xc_coh_{lo}_{hi}"].dropna(), p[f"pxc_coh_{lo}_{hi}"].dropna()
        ax.hist(c, bins, histtype="step", label=f"xc, median {c.median():.2f}, n = {len(c)}")
        ax.hist(k, bins, histtype="step", color="0.5",
                label=f"control pxc, median {k.median():.2f}")
        ax.set_yscale("log")
        ax.set_xlabel("band magnitude-squared coherence (dimensionless)")
        ax.set_ylabel("pairs")
        ax.set_title(f"Pair coherence of serial-direction centroids, {lo}-{hi} Hz", fontsize=10)
        ax.legend(fontsize=7)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    p = p.assign(sign=np.where(p.axes_parallel, p.ser_sign_a * p.ser_sign_b, 0))
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (lo, hi) in zip(axs, ((20, 40), (40, 60))):
        strong = p[p[f"xc_coh_{lo}_{hi}"] > 0.5]
        for lab, m in (("serial axes parallel, same sign", strong.sign == 1),
                       ("serial axes parallel, opposite sign", strong.sign == -1),
                       ("serial axes perpendicular", strong.sign == 0)):
            ax.hist(strong[f"xc_phase_{lo}_{hi}_deg"][m], np.linspace(-180, 180, 37),
                    histtype="step", label=f"{lab} (n = {m.sum()})")
        ax.set_xlabel("cross-spectrum phase, a minus b (deg)")
        ax.set_ylabel("pairs")
        ax.set_title(f"Phase of pairs with coherence > 0.5, {lo}-{hi} Hz", fontsize=10)
        ax.legend(fontsize=7)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.hexbin(p.sep_mm, p.xc_coh_40_60, gridsize=35, mincnt=1, cmap="viridis", bins="log")
    ax.set_xlabel("star separation in the focal plane (mm)")
    ax.set_ylabel("xc band coherence, 40-60 Hz (dimensionless)")
    ax.set_title("Pair coherence of serial-direction centroids, 40-60 Hz, vs separation; "
                 + corr(p.sep_mm.to_numpy(), p.xc_coh_40_60.to_numpy()), fontsize=9)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    run = study_run("guider/streak_oscillation", args.label)
    s, p = load()
    g = s[s.good]
    c = combined_spectra(g)
    c.to_csv(run.path / "combined_asd.csv", index=False)
    n128 = int(c[(c.quantity == "xc_arcsec") & (c.seg_len == 128)].groupby("ser_axis").n.max().sum())
    med = {f"{lo}-{hi} Hz": g[f"xc_excess_{lo}_{hi}_mas"].median() for lo, hi in BANDS}
    with PdfPages(run.path / "streak_survey.pdf") as pdf:
        text_page(pdf, "Guide-star readout streaks: survey of image motion, 10-600 Hz", f"""
            Data: value_added tables guider_streak ({len(s)} streaks, {s.visit_id.nunique()} visits, nights {s.day_obs.min()}-{s.day_obs.max()}) and guider_streak_pairs ({len(p)} pairs), built from the guider_streaks v1 product; visit_telemetry for wind, elevation, louvers and PSF |e|.
            Good streaks: {len(g)} (not an R40 bit-flip night, control pxc band RMS 40-60 Hz < {MAX_CONTROL_MAS} mas).
            Median xc band RMS above the white floor (mas): """ + ", ".join(f"{k} {v:.1f}" for k, v in med.items()) + f"""
            Median ellipticity equivalent (dimensionless): {g.xc_e_equiv.median():.1e}; median visit PSF |e|: {g.psf_e_azel_p50.median():.3f}.
            Pages: (1) combined spectral densities, (2) band RMS distributions, (3) band RMS vs telemetry, (4) pair coherence. Each group starts with a page describing it.
            """)
        text_page(pdf, "1. Combined amplitude spectral density", f"""
            Each selected streak has Welch amplitude spectral densities (ASD) of its per-row series: the serial-direction centroid xc (first moment over the star column +/- 4 columns, 0.2 arcsec/px), the fractional flux, and the control pxc (the same estimator on star-free columns 40 columns away, divided by the star flux). The per-row median over stamps (fixed pattern locked to the readout cycle) is removed first. Segments are 32, 64 or 128 rows of the slow streak, Hann-windowed, 50 % overlap, taken within one stamp; one row is t_line = 0.727 ms for a 200-column ROI, so the Nyquist frequency is 688 Hz.
            The combined curve averages power over all good streaks with 200-column ROIs, weighted by segment count, then takes the square root. Dashed: the same after subtracting each streak's own white floor (median ASD over 250-400 Hz) squared, so photon and read noise drop out. Shaded: 16-84 percentile range of the individual ASDs. Dotted: the control pxc.
            Frequency resolution is set by the segment length, which a stamp's slow run limits to at most about 180 rows: 128-row segments give 10.7 Hz bins ({n128} streaks have them), 64-row segments 21.5 Hz bins (most streaks). Averaging streaks lowers the noise of the curve, not its bin width. The gray band (above 150 Hz) is where the star's crossing of its row (sigma_t ~ 1-2 ms) smooths real motion away.
            Then per guider: the same mean-power ASD of xc with 64-row segments.
            """)
        psd_pages(pdf, c)
        per_guider_psd(pdf, g)
        text_page(pdf, "2. Band RMS and ellipticity equivalent", """
            Per streak, the band RMS is the square root of the ASD^2 summed over the bins centred in the band times the bin width, using the longest segment with a bin there (10-20 Hz needs 128-row segments). "Above white floor" subtracts the floor power over the same bins.
            Histograms: xc band RMS above the floor, per band, split by the DVCS axis of the serial direction (x: R00_SG0, R04_SG1, R40_SG1, R44_SG0 have the parallel axis along x, so the others measure x motion); the control pxc band RMS in gray.
            Ellipticity equivalent: (xc band RMS above floor, 20-150 Hz)^2 / (2 sigma_PSF^2), with sigma_PSF the visit's ConsDB psf_sigma_median (0.2 arcsec/px): the ellipticity a 1-D jitter of that RMS adds to a Gaussian PSF. Compared with the visit PSF |e| (median over CCDs, Az/El frame).
            Then per guider: box plot (quartiles, whiskers 1.5 IQR) of the 40-60 Hz band RMS above floor.
            """)
        band_pages(pdf, g)
        text_page(pdf, "3. Band RMS against telemetry", """
            xc band RMS above the white floor, 20-40 Hz and 40-60 Hz, against: the top-ring wind speed (mean of the sonic anemometers 123-126 over the exposure), the outside wind speed (weather tower), telescope elevation (the hexapod look-up-table input), the dome louvers open (equivalent fully open count) and the visit PSF |e|. Heat maps count streaks per cell over the 0.5-99.5 percentile range; red points are binned medians (bins with > 10 streaks). Titles give Pearson r and Spearman rho with n.
            """)
        env_pages(pdf, g)
        text_page(pdf, "4. Pair coherence", f"""
            Pairs are two streaks of one visit on different guiders whose slow windows share >= 30 rows of absolute time; the guiders read out in sync. Their series (fixed pattern removed) are interpolated onto a common time grid over each shared span and cut into 64-row segments (32 rows when the median shared span is shorter); the cross-spectra are summed over segments and over the bins in each band. Coherence = |sum S_ab|^2 / (sum S_aa sum S_bb), dimensionless, about 1 / (segments x bins) for unrelated series. Phase is that of sum S_ab, a minus b, in deg. The control pxc pairs the star-free pseudo-centroids the same way.
            Histograms of coherence per band ({len(p)} pairs), with the control in gray. Then the phase of strongly coherent pairs (> 0.5) by geometry: for parallel serial axes, a common image translation gives 0 deg with the same sign of the serial direction and 180 deg with opposite signs; perpendicular axes see different components. Last: coherence vs star separation.
            """)
        pair_pages(pdf, p)
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
