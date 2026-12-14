"""Narrow-line search in the streak centroid series, over the full gapped time series.

For each good streak: the serial-direction centroid xc (and the star-free control pxc)
per slow row, with the per-row median over stamps removed; each stamp's run de-meaned and
Hann-tapered (which stops the slow centroid wander leaking to high frequency); a
Lomb-Scargle periodogram of all stamps together on a 0.01 Hz grid, 8-300 Hz (the series
spans ~30 s, so lines resolve to ~0.03 Hz); divided by its running median over 6 Hz (the
local continuum), giving the line-to-continuum ratio R, about 1 with no line.

The stamps repeat every 222.02 ms, so a line at f also appears at f +/- 4.504 Hz (and
weaker at +/- 9.0, 13.5 Hz); the true frequency has the largest R. A 1 mas sinusoid
injected at 63.37 Hz into the brightest streak gave R = 20 there and 14, 11 at the
first aliases.

Writes ``stack.parquet`` (mean R per frequency for xc and pxc, by serial axis),
``peaks.parquet`` (per-streak local maxima with R > ``--r-min``) and ``line_search.pdf``.
From the repository root::

    python guider/streak_oscillation/code/line_search.py --max-streaks 3000
"""

import argparse
import textwrap
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.timeseries import LombScargle  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402
from scipy.signal import argrelmax  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products.guider_streaks import reader as gs_reader  # noqa: E402
from rubinwork.products.value_added import reader as va  # noqa: E402

DF = 0.01
F = np.arange(8.0, 300.0, DF)
STAMP_HZ = 1.0 / 0.22202
CONT_HZ = 6.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-streaks", type=int, default=0, help="0: all good streaks")
    p.add_argument("--min-rows", type=int, default=64, help="slow rows per stamp run")
    p.add_argument("--r-min", type=float, default=25.0, help="per-streak peak threshold")
    p.add_argument("--label", default="line_search")
    return p.parse_args(argv)


def tapered_series(ser, col):
    """Times [s] and tapered, de-meaned values [mas] of all stamp runs of one streak."""
    s = ser[["stamp", "row", "t_mjd", col]].copy()
    s["v"] = (s[col] - s.groupby("row")[col].transform("median")) * 1e3
    s = s[np.isfinite(s.v)].sort_values(["stamp", "t_mjd"])
    t0 = s.t_mjd.min()
    ts, ys = [], []
    for _, g in s.groupby("stamp", sort=False):
        if len(g) < 32:
            continue
        y = g.v.to_numpy()
        ys.append((y - y.mean()) * np.hanning(len(y)))
        ts.append((g.t_mjd.to_numpy() - t0) * 86400.0)
    if not ts:
        return None, None
    return np.concatenate(ts), np.concatenate(ys)


def ratio(t, y):
    p = LombScargle(t, y, fit_mean=False, center_data=False, normalization="psd").power(
        F, method="fast", assume_regular_frequency=True)
    cont = median_filter(p, size=int(CONT_HZ / DF), mode="nearest") / np.log(2)
    return p / np.maximum(cont, 1e-30)


def main(argv=None):
    args = parse_args(argv)
    run = study_run("guider/streak_oscillation", args.label)
    s = va.guider_streak(columns=["visit_id", "detector", "det_name", "day_obs", "ser_axis",
                                  "roicols", "n_slow_rows", "pxc_rms_40_60_mas",
                                  "r40_bitflip_night", "xc_floor_mas_rthz", "flux_rate_adu_s"])
    g = s[(s.roicols == 200) & (s.n_slow_rows >= args.min_rows) & (s.pxc_rms_40_60_mas < 2)
          & ~s.r40_bitflip_night.astype(bool)]
    if args.max_streaks and len(g) > args.max_streaks:
        g = g.sample(args.max_streaks, random_state=1)
    print(f"{len(g)} streaks on {g.day_obs.nunique()} nights", flush=True)
    acc = {(q, ax): np.zeros(len(F)) for q in ("xc", "pxc") for ax in ("x", "y")}
    n_acc = {ax: 0 for ax in ("x", "y")}
    peaks = []
    t_start = time.time()
    done = 0
    for night, gn in g.groupby("day_obs"):
        ser = gs_reader.load("series", int(night))
        by = dict(tuple(ser.groupby(["exposure", "detector"])))
        for r in gn.itertuples():
            sr = by.get((r.visit_id, r.detector))
            if sr is None:
                continue
            rs = {}
            for q, col in (("xc", "xc_arcsec"), ("pxc", "pxc_arcsec")):
                t, y = tapered_series(sr, col)
                if t is None:
                    break
                rs[q] = ratio(t, y)
            if len(rs) < 2:
                continue
            for q, rr in rs.items():
                acc[(q, r.ser_axis)] += rr
                i = argrelmax(rr, order=20)[0]
                i = i[rr[i] > args.r_min]
                peaks.extend(dict(visit_id=r.visit_id, detector=r.detector, det_name=r.det_name,
                                  ser_axis=r.ser_axis, quantity=q, freq_hz=F[k], ratio=rr[k])
                             for k in i)
            n_acc[r.ser_axis] += 1
            done += 1
        print(f"  {night}: {done} streaks, {time.time() - t_start:.0f} s", flush=True)
    stack = pd.DataFrame(dict(freq_hz=F, **{f"{q}_{ax}": acc[(q, ax)] / max(n_acc[ax], 1)
                                            for (q, ax) in acc}))
    stack.to_parquet(run.path / "stack.parquet")
    pk = pd.DataFrame(peaks)
    pk.to_parquet(run.path / "peaks.parquet")
    report(run, stack, pk, n_acc, args)
    print(f"wrote {run.path}")


def text_page(pdf, title, body):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.94, title, fontsize=15, weight="bold", va="top")
    fig.text(0.06, 0.88, "\n".join(textwrap.fill(p, 110) for p in body.strip().split("\n")),
             fontsize=10, va="top", family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


def report(run, stack, pk, n_acc, args):
    n = n_acc["x"] + n_acc["y"]
    xc = pk[pk.quantity == "xc"]
    ctl = pk[pk.quantity == "pxc"]
    hb = np.arange(8, 300.05, 0.1)
    hx, _ = np.histogram(xc.freq_hz, hb)
    hc, _ = np.histogram(ctl.freq_hz, hb)
    top = np.argsort(hx)[::-1][:25]
    rows = [f"{hb[i]:7.1f}-{hb[i + 1]:5.1f} Hz: {hx[i]:5d} streaks (control {hc[i]:4d})"
            for i in sorted(top) if hx[i] > 0]
    with PdfPages(run.path / "line_search.pdf") as pdf:
        text_page(pdf, "Narrow-line search in guide-star streak centroids", f"""
Data: {n} good streaks (x serial axis {n_acc['x']}, y {n_acc['y']}) with >= {args.min_rows} slow rows, 200-column ROIs, quiet control, not an R40 bit-flip night; guider_streaks v1 series.
Method: per streak, xc (and the star-free control pxc) per slow row with the per-row median over stamps removed; each stamp's run de-meaned and Hann-tapered; Lomb-Scargle periodogram of all ~130 stamps together (~30 s) on a 0.01 Hz grid, 8-300 Hz; divided by its running median over {CONT_HZ:.0f} Hz (converted to the mean) to give the line-to-continuum ratio R, about 1 without a line. The stamp period 222.02 ms puts copies of any line at +/- {STAMP_HZ:.3f} Hz; the true frequency has the largest R. Injected test: 1 mas at 63.37 Hz in the brightest streak gave R = 20 (aliases 14, 11).
Pages: stacked mean R vs frequency (xc and control, both serial axes); histogram of the frequencies of single-streak peaks with R > {args.r_min:.0f} (local maxima over +/- 0.2 Hz); zooms on the most common peak frequencies.
Most common single-streak peak frequencies (0.1 Hz bins):
""" + "\n".join(rows))
        fig, axs = plt.subplots(2, 1, figsize=(14, 8.5), sharex=True)
        for ax, axis in zip(axs, ("x", "y")):
            ax.plot(stack.freq_hz, stack[f"xc_{axis}"], lw=0.4, label="streak centroid xc")
            ax.plot(stack.freq_hz, stack[f"pxc_{axis}"], lw=0.4, color="0.5",
                    label="control pxc (star-free columns)")
            ax.set_ylabel("mean line-to-continuum ratio R (dimensionless)")
            ax.set_title(f"Stacked line-to-continuum ratio of the centroid periodogram, serial "
                         f"axis DVCS {axis} ({n_acc[axis]} streaks)", fontsize=10)
            ax.legend(fontsize=8)
        axs[-1].set_xlabel("frequency (Hz)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.step(hb[:-1], hx, where="post", lw=0.6, label="streak centroid xc")
        ax.step(hb[:-1], hc, where="post", lw=0.6, color="0.5", label="control pxc")
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel(f"streaks with a peak R > {args.r_min:.0f} in the 0.1 Hz bin")
        ax.set_title("Frequencies of single-streak narrow peaks in the centroid periodogram",
                     fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        for i in sorted(top[:6]):
            f0 = 0.5 * (hb[i] + hb[i + 1])
            fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
            m = (stack.freq_hz > f0 - 15) & (stack.freq_hz < f0 + 15)
            for axis in ("x", "y"):
                axs[0].plot(stack.freq_hz[m], stack[f"xc_{axis}"][m], lw=0.7,
                            label=f"xc, serial axis {axis}")
            axs[0].plot(stack.freq_hz[m], stack["pxc_x"][m], lw=0.7, color="0.5",
                        label="control pxc, axis x")
            for k in (-2, -1, 1, 2):
                axs[0].axvline(f0 + k * STAMP_HZ, color="C3", lw=0.5, ls=":")
            axs[0].set_xlabel("frequency (Hz)")
            axs[0].set_ylabel("mean line-to-continuum ratio R (dimensionless)")
            axs[0].set_title(f"Stacked R around {f0:.1f} Hz (dotted: +/- k x {STAMP_HZ:.3f} Hz)",
                             fontsize=10)
            axs[0].legend(fontsize=7)
            near = xc[np.abs(xc.freq_hz - f0) < 0.3]
            cnt = near.groupby("det_name").size().reindex(
                sorted(pk.det_name.unique()), fill_value=0)
            axs[1].bar(range(len(cnt)), cnt.values)
            axs[1].set_xticks(range(len(cnt)), cnt.index, rotation=45, fontsize=8)
            axs[1].set_ylabel("streaks with a peak within 0.3 Hz")
            axs[1].set_title(f"Guiders with a narrow peak near {f0:.1f} Hz", fontsize=10)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
