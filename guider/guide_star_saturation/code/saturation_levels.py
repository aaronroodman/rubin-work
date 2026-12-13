"""Saturation level per guider CCD from flux against catalog magnitude.

Reads a ``catalog_match.py`` run. For guider files whose star is the TCS catalog star
(``matched``), not corrupted, with a band magnitude:

1. effective magnitude m = mag_band + vig_dmag (the TCS vignetting dimming);
2. per CCD and band, the zero point ZP = m + 2.5 log10(F), F the median box flux per
   second (ADU/s), fitted robustly (Huber, statsmodels RLM on a constant) on stars with
   peak < ``--linear-peak``;
3. flux deficit per stamp, 1 - F_stamp / F_pred with F_pred = 10^(-0.4 (m - ZP)); stars
   falling off the line are saturated;
4. saturation level: the median per-stamp peak of stamps whose predicted flux exceeds
   1e6 ADU, well onto the plateau (the flux deficit itself is too noisy: the zero-point
   scatter is 0.1-0.2 mag), and, as a check, of stamps with a flat top (>= 4 px within 1%
   of the peak). Per amplifier values are kept in the table; plots are per CCD.

Writes ``saturation_levels.pdf`` (summary page first), ``levels_ccd.csv``,
``levels_amp.csv`` and ``zero_points.csv`` into a new run directory.
"""

import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402

T_INT = 0.050  # s, ROIMILLI
HIFLUX_ADU = 1.0e6  # predicted flux per stamp; the peak has plateaued above ~5e5 ADU
GUIDERS = ["R00_SG0", "R00_SG1", "R04_SG0", "R04_SG1", "R40_SG0", "R40_SG1", "R44_SG0",
           "R44_SG1"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("match_run", help="catalog_match.py run directory")
    p.add_argument("--linear-peak", type=float, default=25000.0,
                   help="ADU above bias; stars below this fit the zero point")
    p.add_argument("--label", default="saturation_levels")
    return p.parse_args(argv)


def huber_location(y):
    res = sm.RLM(np.asarray(y), np.ones((len(y), 1)), M=sm.robust.norms.HuberT()).fit()
    return float(res.params[0]), float(res.bse[0])


def main(argv=None):
    args = parse_args(argv)
    src = pathlib.Path(args.match_run)
    stars = pd.read_parquet(src / "stars.parquet")
    stamps = pd.read_parquet(src / "stamps.parquet")
    run = study_run("guider/guide_star_saturation", args.label)

    s = stars[(stars.matched == True) & (stars.n_corrupt_closed < 100)  # noqa: E712
              & np.isfinite(stars.mag_band) & (stars.flux_med > 0)].copy()
    s["m_eff"] = s.mag_band + s.vig_dmag
    s["minst"] = -2.5 * np.log10(s.flux_med / T_INT)
    zp = []
    for (det, band), g in s.groupby(["det_name", "band"]):
        lin = g[g.peak_max < args.linear_peak]
        if len(lin) < 5:
            continue
        z, ze = huber_location(lin.m_eff - lin.minst)
        resid = lin.m_eff - lin.minst - z
        zp.append(dict(det_name=det, band=band, zp_mag=z, zp_err_mag=ze, n_linear=len(lin),
                       nmad_mag=float(1.4826 * np.median(np.abs(resid - np.median(resid))))))
    zp = pd.DataFrame(zp)
    if zp.empty:
        raise SystemExit("no CCD and band has >= 5 linear stars; nothing to fit")
    s = s.merge(zp[["det_name", "band", "zp_mag"]], on=["det_name", "band"], how="inner")
    s["f_pred"] = 10 ** (-0.4 * (s.m_eff - s.zp_mag)) * T_INT  # ADU per stamp
    st = stamps.merge(s[["exposure", "det_name", "amp", "f_pred", "m_eff", "band"]],
                      on=["exposure", "det_name"], how="inner")
    st["deficit"] = 1.0 - st.flux_adu / st.f_pred
    # Well onto the plateau: predicted flux far above what saturates any seeing.
    just = st[st.f_pred > HIFLUX_ADU]
    flat = st[st.n_flat >= 4]

    def levels(by):
        a = just.groupby(by).peak_adu.agg(sat_hiflux_adu="median", n_hiflux="size")
        b = flat.groupby(by).peak_adu.agg(sat_flat_adu="median", n_flat_stamps="size")
        c = flat.groupby(by).exposure.nunique().rename("n_flat_stars")
        return a.join(b, how="outer").join(c, how="outer").reset_index()

    lev_ccd, lev_amp = levels("det_name"), levels(["det_name", "amp"])
    zp.to_csv(run.path / "zero_points.csv", index=False)
    lev_ccd.to_csv(run.path / "levels_ccd.csv", index=False)
    lev_amp.to_csv(run.path / "levels_amp.csv", index=False)

    with PdfPages(run.path / "saturation_levels.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")
        txt = ("Guider saturation level per CCD (ADU above column bias)\n"
               f"source: {src.name}; {len(s)} matched stars, {len(st)} open stamps\n"
               "sat_hiflux: median peak of stamps with predicted flux > 1e6 ADU; "
               "sat_flat: median peak of flat-topped stamps (>= 4 px within 1% of peak)\n\n"
               + lev_ccd.round(0).to_string(index=False) + "\n\nZero points "
               "(mag of 1 ADU/s, Huber on stars with peak < "
               f"{args.linear_peak:.0f} ADU):\n" + zp.round(3).to_string(index=False))
        ax.text(0, 1, txt, va="top", family="monospace", fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)
        for det in GUIDERS:
            g, gs_ = s[s.det_name == det], st[st.det_name == det]
            if g.empty:
                continue
            fig, axs = plt.subplots(1, 3, figsize=(15, 5.5))
            for band, gb in g.groupby("band"):
                z = zp[(zp.det_name == det) & (zp.band == band)].zp_mag
                axs[0].scatter(gb.m_eff, np.log10(gb.flux_med / T_INT), s=6, label=band)
                if len(z):
                    m = np.linspace(g.m_eff.min(), g.m_eff.max(), 2)
                    axs[0].plot(m, -0.4 * (m - z.iloc[0]), "-", lw=0.8)
            axs[0].set_xlabel("catalog magnitude + vignetting dmag (mag)")
            axs[0].set_ylabel("log10(star flux rate / (ADU/s))")
            axs[0].set_title(f"{det}: flux rate vs catalog magnitude, lines slope -0.4",
                             fontsize=9)
            axs[0].legend(fontsize=7, title="band")
            axs[1].scatter(gs_.f_pred, gs_.peak_adu, s=1, alpha=0.3, c="0.4")
            axs[1].scatter(just[just.det_name == det].f_pred, just[just.det_name == det].peak_adu,
                           s=1, c="C3", label="predicted flux > 1e6 ADU")
            axs[1].set_xscale("log")
            axs[1].set_yscale("log")
            axs[1].set_xlabel("predicted flux per stamp from catalog (ADU)")
            axs[1].set_ylabel("peak pixel per stamp (ADU above bias)")
            axs[1].set_title(f"{det}: per-stamp peak vs predicted flux", fontsize=9)
            axs[1].legend(fontsize=7)
            bins = np.arange(20000, 100001, 1000)
            axs[2].hist(just[just.det_name == det].peak_adu, bins, histtype="step",
                        label="predicted flux > 1e6 ADU")
            axs[2].hist(flat[flat.det_name == det].peak_adu, bins, histtype="step",
                        label="flat top >= 4 px")
            axs[2].set_xlabel("peak pixel per stamp (ADU above bias)")
            axs[2].set_ylabel("stamps")
            axs[2].set_title(f"{det}: peak of stamps at saturation", fontsize=9)
            axs[2].legend(fontsize=7)
            fig.tight_layout()
            pdf.savefig(fig)
            fig.savefig(run.path / f"{det}.png", dpi=70)
            plt.close(fig)
    print(lev_ccd.round(0).to_string(index=False))
    print(zp.round(3).to_string(index=False))
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
