"""Band RMS of streak x-centroid motion, its ellipticity scale, and cross-guider coherence.

Reads a ``streak_spectra.py`` samples table. For each (visit, guider): the x-centroid
power in 8-250 Hz minus the white floor (median ASD^2 above 400 Hz), as an RMS in mas,
and the ellipticity it alone would add, e = V / (2 sigma^2), with V the added variance and
sigma the visit PSF sigma (dimensionless, distortion convention).

For a pair of guiders in one visit, the two series are interpolated, stamp by stamp, onto
the time span both cover, and the magnitude-squared coherence is averaged over stamps.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DT = 0.727e-3  # s, slow line time


def seg_asd2(x, dt):
    n = len(x)
    w = np.hanning(n)
    X = np.fft.rfft((x - x.mean()) * w)
    return np.fft.rfftfreq(n, dt), np.abs(X) ** 2 * 2 * dt / (w ** 2).sum()


def band_rms(df):
    p = []
    for _, g in df.groupby("stamp"):
        f, a2 = seg_asd2(g.xc_arcsec.to_numpy() * 1e3, DT)
        p.append(a2)
    p = np.mean(p, axis=0)
    floor = np.median(p[f > 400])
    band = (f >= 8) & (f <= 250)
    df_ = f[1] - f[0]
    return float(np.sqrt(max((p[band] - floor).sum() * df_, 0))), float(np.sqrt(floor))


def coherence(a, b, col="xc_arcsec"):
    """Coherence of two x-centroid series, over the time spans they share.

    Segments are paired by absolute time, not stamp index: a lower streak samples the
    previous cycle, so its stamp k overlaps stamp k + 1 of an upper streak.
    """
    pa = pb = cab = None
    nseg = 0
    gb = [g for _, g in b.groupby("stamp")]
    spans = np.array([(g.t_s.min(), g.t_s.max()) for g in gb])
    n_fix = None
    for _, ga in a.groupby("stamp"):
        a0, a1 = ga.t_s.min(), ga.t_s.max()
        for (b0, b1), g in zip(spans, gb):
            lo, hi = max(a0, b0), min(a1, b1)
            if hi - lo < 30 * DT:
                continue
            n = int((hi - lo) / DT)
            n_fix = n_fix or n
            t = lo + np.arange(n_fix) * DT
            if t[-1] > hi:
                continue
            xa = np.interp(t, ga.t_s, ga[col])
            xb = np.interp(t, g.t_s, g[col])
            w = np.hanning(n_fix)
            A = np.fft.rfft((xa - xa.mean()) * w)
            B = np.fft.rfft((xb - xb.mean()) * w)
            pa = np.abs(A) ** 2 if pa is None else pa + np.abs(A) ** 2
            pb = np.abs(B) ** 2 if pb is None else pb + np.abs(B) ** 2
            cab = A * np.conj(B) if cab is None else cab + A * np.conj(B)
            nseg += 1
    if nseg == 0:
        raise ValueError("no overlapping time spans")
    f = np.fft.rfftfreq(n_fix, DT)
    print(f"  {nseg} overlapping segments of {n_fix} samples ({n_fix * DT * 1e3:.0f} ms)")
    return f, np.abs(cab) ** 2 / (pa * pb), np.angle(cab, deg=True), nseg


def coherence_figure(s, v, da, db, verbose=False):
    """Coherence page for guiders `da` and `db` of visit `v`, with the pseudo-centroid control."""
    a = s[(s.visit_id == v) & (s.det_name == da)]
    b = s[(s.visit_id == v) & (s.det_name == db)]
    f, coh, ph, nseg = coherence(a, b)
    coh_c = coherence(a, b, "pxc_arcsec")[1] if "pxc_arcsec" in s else None
    fig, ax = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
    ax[0].semilogx(f[1:], coh[1:], ".-", label="streak x-centroid")
    if coh_c is not None:
        ax[0].semilogx(f[1:], coh_c[1:], ".-", label="control: pseudo-centroid on star-free columns")
    ax[0].axhline(1.0 / nseg, color="gray", lw=0.5, label="1 / n_segments (no coherence)")
    ax[0].legend(fontsize=8)
    ax[0].set_ylabel("magnitude-squared coherence (dimensionless)")
    ax[0].set_title(f"Magnitude-squared coherence of streak x-centroids, {da} vs {db}, visit {v}; "
                    f"{nseg} segments of {2 * (len(f) - 1) * DT * 1e3:.0f} ms", fontsize=10)
    ax[1].semilogx(f[1:], ph[1:], ".")
    ax[1].set_ylabel("cross-spectrum phase (deg)")
    ax[1].set_xlabel("frequency (Hz)")
    ax[1].set_title("Cross-spectrum phase, streak x-centroids", fontsize=10)
    for a_ in ax:
        a_.axvspan(5, 250, color="0.9", zorder=0)
    fig.tight_layout()
    if verbose:
        cc = coh_c if coh_c is not None else np.full_like(coh, np.nan)
        for fi, ci, pi, ki in zip(f[1:], coh[1:], ph[1:], cc[1:]):
            print(f"  {fi:6.1f} Hz  coherence {ci:.2f}  phase {pi:6.0f} deg  control {ki:.2f}")
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("samples")
    p.add_argument("--visits", required=True, help="select_visits.py table (for PSF sigma)")
    p.add_argument("--pair", nargs=3, metavar=("VISIT", "DET_A", "DET_B"))
    p.add_argument("--out", required=True, help="output PNG for the coherence plot")
    args = p.parse_args(argv)
    s = pd.read_parquet(args.samples)
    vis = pd.read_parquet(args.visits).set_index("visit_id")
    for (v, d), g in s.groupby(["visit_id", "det_name"]):
        rms, fl = band_rms(g)
        if "pxc_arcsec" in g:
            prms, pfl = band_rms(g.assign(xc_arcsec=g.pxc_arcsec))
            print(f"  {v} {d} control pseudo-centroid: RMS 8-250 Hz above floor {prms:.1f} mas, "
                  f"floor {pfl:.3f} mas/sqrt(Hz)")
        sig = vis.loc[v, "fwhm_arcsec"] / 2.3548 * 1e3
        e = rms ** 2 / (2 * sig ** 2)
        print(f"{v} {d}: x-centroid RMS 8-250 Hz above floor {rms:.1f} mas, floor "
              f"{fl:.3f} mas/sqrt(Hz); PSF sigma {sig:.0f} mas; e from this motion "
              f"{e:.1e} (dimensionless); visit e {vis.loc[v, 'e_med']:.3f}")
    if args.pair:
        v, da, db = int(args.pair[0]), args.pair[1], args.pair[2]
        fig = coherence_figure(s, v, da, db, verbose=True)
        fig.savefig(args.out, dpi=70)


if __name__ == "__main__":
    main()
