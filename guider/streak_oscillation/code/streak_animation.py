"""Animated GIFs of how a guide star makes readout streaks, ending with model vs data.

Three cases, each a real guider file:

- ``upper``: ROI next to the serial register (small ROIROW). Packets from the ROI rows above
  the star pass over the star's row during the slow line reads of their own cycle.
- ``lower``: ROI at the far end of the segment (ROIROW near 1800). Empty packets entering
  from the top pass the star's row during the previous cycle's slow reads, stop below the
  star, and are read one cycle later.
- ``middle``: ROI in the middle of the segment. The star's row is crossed only during fast
  shifts, so there is no slow streak.

The simulation shifts the amplifier's charge (star light only: no bias, noise or fixed
pattern) with the shift times of `rubinwork.guider_readout`, which the product uses, and
deposits the star (a Gaussian fitted to the data) at its fixed row for each dwell. Frames
are time-warped; the clock shows real time. Each GIF ends with the model stamp vs a data
stamp (column-bias subtracted), the flux time history, and, where there is a slow streak,
the centroid motion vs time and its amplitude spectral density (ASD).

Writes ``streak_<case>.gif``, ``streak_<case>_end<k>.png`` and ``streak_animation.pdf``
(description pages plus the end panels) into a new run directory. From the repository root::

    python guider/streak_oscillation/code/streak_animation.py
"""

import argparse
import io
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from rubinwork import guider_streak as gs  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.guider_readout import (GuiderTiming, N_ROWS, line_time,  # noqa: E402
                                      shift_times, star_crossing)
from rubinwork.products.guider_streaks import reader as gs_reader  # noqa: E402
from rubinwork.products.value_added import reader as va  # noqa: E402

CASES = {
    "upper": dict(visit=2026033000115, det="R00_SG0",
                  title="Upper streak: ROI at the serial register, light from the same cycle"),
    "lower": dict(visit=2026060400139, det="R44_SG0",
                  title="Lower streak: ROI at the far end, light from the previous cycle"),
    "middle": dict(visit=2026062500352, det="R00_SG0",
                   title="ROI mid-segment: only fast crossings, no slow streak"),
}
N_COLS_AMP = 509
POOL = 4            # rows per displayed pixel (max-pooled so a 3-row star survives)
FRAME_MS = 100
N_MATCH = 200       # streaks in the floor-matched comparison subsample
HALF = gs.HALF_COL
TIMING = GuiderTiming()
CHARGE_CMAP = LinearSegmentedColormap.from_list(
    "charge", ["black", "#2a0a4a", "#6a1b9a", "#b45ad6", "#f0d8ff"])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", default="upper,lower,middle")
    p.add_argument("--survey-run", default="20261214_streak_survey",
                   help="streak_survey run of this study, for the combined ASD")
    p.add_argument("--label", default="streak_animation")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- data
def load_case(visit, det_name):
    night = int(str(visit)[:8])
    cen = gs_reader.load("census", night)
    row = cen[(cen.exposure == visit) & (cen.det_name == det_name)].iloc[0].to_dict()
    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam
    det = LsstCam.getCamera()[det_name]
    try:
        b = Butler("embargo", collections=["LSSTCam/raw/guider"])
        ref = b.query_datasets("guider_raw", explain=False, where=(
            f"instrument='LSSTCam' and exposure={visit} and detector={det.getId()}"))[0]
        with gs.local_guider_file(b.getURI(ref)) as path:
            header, cube, stmp = gs.read_guider(path)
    except Exception:  # noqa: BLE001  moved out of the embargo: the raw zip
        root = gs_reader.variant_config()["raw_zip_root"]
        stem = f"MC_O_{night}_{visit % 100000:06d}"
        with gs.local_guider_file(f"file://{root}/{night}/{stem}.zip#zip-path="
                                  f"{stem}_{det_name}_guider.fits") as path:
            header, cube, stmp = gs.read_guider(path)
    c3 = cube.astype(np.float32) - gs._bias(cube)
    ser = gs_reader.load("series", night)
    ser = ser[(ser.exposure == visit) & (ser.det_name == det_name)]
    spec = gs_reader.load("spectra", night)
    spec = spec[(spec.exposure == visit) & (spec.det_name == det_name)]
    return row, c3, ser, spec


def fit_psf(img, s, c, dwell, t_int, half=20, rows=15):
    """Circular double-Gaussian PSF and the star's flux rate, from a median stamp.

    The column profile (rows s +/- `rows` summed, the median of columns 22-30 px away per
    row removed) is the PSF's marginal along the serial direction; the streak in those rows
    has the same column shape, so it does not bias the fit. The flux rate divides the
    summed flux by the exposure of those rows: the integration for the star plus each
    row's crossing dwell (`dwell`, s, per ROI row, from `star_crossing`).

    Returns
    -------
    psf : `dict`
        ``s1``, ``s2`` (px, core and wing sigma), ``w`` (core fraction), ``rate`` (ADU/s).
    """
    from scipy.optimize import curve_fit
    r0, r1 = max(s - rows, 0), min(s + rows + 1, img.shape[0])
    c0, c1 = max(c - 30, 0), min(c + 31, img.shape[1])
    sub = img[r0:r1, c0:c1].astype(float)
    xx = np.arange(c0, c1) - c
    side = np.abs(xx) >= 22
    sub = sub - np.median(sub[:, side], axis=1, keepdims=True)
    keep = np.abs(xx) <= half
    prof = sub[:, keep].sum(axis=0)
    x = xx[keep]

    def marg(x, a, x0, s1, s2, w):
        g = lambda sg: np.exp(-0.5 * ((x - x0) / sg) ** 2) / (np.sqrt(2 * np.pi) * sg)  # noqa: E731
        return a * (w * g(s1) + (1 - w) * g(s2))
    p0 = (prof.sum(), 0.0, 2.0, 5.0, 0.8)
    (a, _, s1, s2, w), _ = curve_fit(marg, x, prof, p0=p0, maxfev=20000,
                                     bounds=([0, -3, 0.5, 1.0, 0.0], [np.inf, 3, 10, 30, 1.0]))
    if w < 0.5:   # label the larger component the core
        s1, s2, w = s2, s1, 1 - w
    exposure = t_int + np.sum(np.minimum(dwell[r0:r1], t_int)[np.arange(r0, r1) != s])
    return dict(s1=float(s1), s2=float(s2), w=float(w), rate=float(a / exposure))


# --------------------------------------------------------------------------- simulation
class Amp:
    """Charge of the ROI columns of one amplifier; ring buffer over rows."""

    def __init__(self, n_cols, star_row_amp, star_col, psf):
        self.q = np.zeros((N_ROWS, n_cols), np.float32)
        self.slow = np.zeros_like(self.q)
        self.direct = np.zeros_like(self.q)   # deposited during integration
        self.off = 0
        k = int(np.ceil(5 * max(psf["s1"], psf["s2"])))
        rr = np.arange(-k, k + 1)
        r2 = rr[:, None] ** 2 + rr[None, :] ** 2
        ker = sum(wt * np.exp(-0.5 * r2 / sg ** 2) / (2 * np.pi * sg ** 2)
                  for wt, sg in ((psf["w"], psf["s1"]), (1 - psf["w"], psf["s2"])))
        cols = star_col + rr
        ok = (cols >= 0) & (cols < n_cols)
        rows = star_row_amp + rr
        okr = (rows >= 0) & (rows < N_ROWS)
        self.rows = rows[okr]
        self.cols = cols[ok]
        self.ker = (ker[np.ix_(okr, ok)] * psf["rate"]).astype(np.float32)   # ADU/s per pixel

    def deposit(self, dt, kind):
        """Add the star's light for `dt` seconds; kind is direct, slow or fast."""
        idx = (self.rows + self.off) % N_ROWS
        add = self.ker * dt
        self.q[np.ix_(idx, self.cols)] += add
        if kind == "slow":
            self.slow[np.ix_(idx, self.cols)] += add
        elif kind == "direct":
            self.direct[np.ix_(idx, self.cols)] += add

    def shift(self):
        i = self.off % N_ROWS
        out = self.q[i].copy(), self.slow[i].copy()
        self.q[i] = 0.0
        self.slow[i] = 0.0
        self.direct[i] = 0.0
        self.off += 1
        return out

    def image(self):
        k = -(self.off % N_ROWS)
        return (np.roll(self.q, k, axis=0), np.roll(self.slow, k, axis=0),
                np.roll(self.direct, k, axis=0))


def run_cycles(amp, geo, n_cycles, n_shown, frames_cb):
    """Simulate `n_cycles` (integration then readout); call `frames_cb` on shown cycles.

    `frames_cb(event)` gets a dict: ``cycle`` (index among the shown), ``phase``, ``t``
    (s from the first shown integration start), ``n`` (shift), ``digit`` (row j and
    star-column flux digitized at this shift, or None).
    """
    s, period, t_int = geo["s"], geo["period"], geo["t_int"]
    roirow, roirows = geo["roirow"], geo["roirows"]
    t_line = geo["t_line"]
    c0 = geo["star_col"]
    first_shown = n_cycles - n_shown
    stamps = []
    for cyc in range(n_cycles):
        shown = cyc >= first_shown
        k = cyc - first_shown
        t_cyc = k * period            # integration start of this cycle, from first shown
        stamp = np.zeros((roirows, amp.q.shape[1]), np.float32)
        n_frames = 6
        for f in range(n_frames):
            amp.deposit(t_int / n_frames, "direct")
            if shown:
                frames_cb(dict(cycle=k, phase="integration", t=t_cyc + (f + 1) * t_int / n_frames,
                               n=0, digit=None))
        t_ro = t_cyc + t_int
        for n in range(1, N_ROWS + 1):
            reg, _ = amp.shift()
            digit = None
            j = n - roirow - 1
            if 0 <= j < roirows:
                stamp[j] = reg
                digit = (j, float(reg[max(c0 - HALF, 0):c0 + HALF + 1].sum()))
            dwell = (s[n + 1] - s[n]) if n < N_ROWS else 0.0
            if dwell > 0:
                amp.deposit(dwell, "slow" if np.isclose(dwell, t_line, rtol=1e-6) else "fast")
            if shown:
                if n <= roirow:
                    phase = "fast_pre"
                elif j < roirows:
                    phase = "slow"
                else:
                    phase = "fast_post"
                frames_cb(dict(cycle=k, phase=phase, t=t_ro + s[n], n=n, digit=digit,
                               t_readout=t_ro))
        stamps.append(stamp)
        # cycle ends at s[2000]; the next integration starts at once
    return stamps


# --------------------------------------------------------------------------- frames
def to_image(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class Movie:
    def __init__(self, case, row, sigma, rate, geo):
        self.case, self.row, self.geo, self.sigma = case, row, geo, sigma
        self.frames, self.durations = [], []
        self.fig = plt.figure(figsize=(11, 6.5))
        gsp = self.fig.add_gridspec(3, 2, width_ratios=[1.0, 1.25], height_ratios=[1.2, 0.85, 0.07],
                                    left=0.07, right=0.97, top=0.80, bottom=0.08,
                                    hspace=0.55, wspace=0.25)
        self.ax_amp = self.fig.add_subplot(gsp[0:2, 0])
        self.ax_reg = self.fig.add_subplot(gsp[2, 0])
        self.ax_stamp = self.fig.add_subplot(gsp[0, 1])
        self.ax_flux = self.fig.add_subplot(gsp[1:, 1])
        self.ax_in = self.fig.add_axes(   # clear of the star-row note
            [0.30, {"upper": 0.50, "lower": 0.22, "middle": 0.18}[case], 0.15, 0.22])
        self.pos_amp = self.ax_amp.get_position()
        self.pos_reg = self.ax_reg.get_position()
        self.vmax = np.log10(row["peak_med"] * 1.3)
        self.digits = []          # (t_digit, flux, t_collect, slow?)
        self.stamp_live = np.full((geo["roirows"], geo["roicols"]), np.nan)
        self.t_max = geo["n_shown"] * geo["period"]
        tm, dwell, _ = star_crossing(row["star_row"], geo["roirow"], geo["roirows"],
                                     geo["roicols"], geo["period"], TIMING, geo["roiflush"])
        self.t_collect_rel, self.dwell_rel = tm, dwell
        self.flux_ylim = (1.0, 10 ** (self.vmax + 1.5))
        self.slow_note = {
            "upper": "each packet of this stamp\nsits on the star's row for\n0.727 ms, then is read\n"
                     f"{int(row['roirow'] + row['star_row'])} lines later",
            "lower": "packets of the next stamp\nsit on the star's row for\n0.727 ms each;\n"
                     "read in the next cycle",
            "middle": "these packets also sit here\n0.727 ms, but end the cycle\nbelow the ROI "
                      "and are dumped"}[case]

    def add(self, ms=FRAME_MS):
        self.frames.append(to_image(self.fig))
        self.durations.append(ms)

    def header(self, phase_text, t):
        self.fig.texts.clear()
        self.fig.text(0.07, 0.955, CASES[self.case]["title"], fontsize=12, weight="bold")
        r = self.row
        self.fig.text(0.07, 0.918, f"{r['det_name']} {r['amp']}, visit {r['exposure']}: "
                      f"ROIROW {int(r['roirow'])}, ROICOL {int(r['roicol'])}, 200 x 200 px, "
                      f"50 ms; star at ROI row {int(r['star_row'])}, column {int(r['star_col'])}"
                      ".  Simulation, star light only.", fontsize=8.5)
        self.fig.text(0.97, 0.955, f"t = {t * 1e3:7.2f} ms", ha="right", fontsize=11,
                      family="monospace")
        self.fig.text(0.07, 0.882, phase_text, fontsize=10, color="C3")
        self.fig.text(0.97, 0.01, "frames time-warped; clock is real time", ha="right",
                      fontsize=7, color="0.4")

    def draw_amp(self, q, reg, xlim, full=False, ylim=(-0.5, N_ROWS - 0.5), n=0,
                 equal=False):
        """Left panel: deposited charge (purple), the star's light (cyan), packet outlines."""
        g = self.geo
        ax = self.ax_amp
        ax.clear()
        pool = POOL if ylim[1] - ylim[0] > 600 else 1
        x0 = g["roicol"]
        ext = (x0 - 0.5, x0 + g["roicols"] - 0.5, -0.5, N_ROWS - 0.5)
        ax.set_facecolor("black")
        if q is not None:
            pooled = q.reshape(N_ROWS // pool, pool, -1).max(axis=1)
            ax.imshow(np.log10(1 + pooled), origin="lower", aspect="auto", cmap=CHARGE_CMAP,
                      vmin=0, vmax=self.vmax, interpolation="nearest", extent=ext)
        # The star's light, a 2-D Gaussian at its fixed position (taller than life in rows
        # so it shows at this scale), drawn over the charge it is depositing into.
        rr = np.arange(N_ROWS)[:, None] - (g["roirow"] + g["star_row"])
        cc = np.arange(g["roicols"])[None, :] - g["star_col"]
        s_r = max(self.sigma, 5.0 * pool)
        star = np.exp(-0.5 * ((rr / s_r) ** 2 + (cc / self.sigma) ** 2))
        sp = star.reshape(N_ROWS // pool, pool, -1).max(axis=1)
        rgba = np.zeros(sp.shape + (4,))
        rgba[..., 1] = rgba[..., 2] = 1.0
        rgba[..., 3] = np.sqrt(sp) * 0.95
        ax.imshow(rgba, origin="lower", aspect="auto", interpolation="nearest", extent=ext)
        if q is not None and self.slow_note and g["roirow"] < n <= g["roirow"] + g["roirows"]:
            ys = g["roirow"] + g["star_row"]
            dx, dy, ha = {"upper": (25, 0.12, "left"), "lower": (25, -0.25, "left"),
                          "middle": (-25, 0.15, "right")}[self.case]
            ax.annotate(self.slow_note, (x0 + g["star_col"] + np.sign(dx) * 8, ys),
                        (x0 + g["star_col"] + dx, ys + dy * (ylim[1] - ylim[0])), color="w",
                        fontsize=7.5, ha=ha, arrowprops=dict(arrowstyle="->", color="w", lw=0.8))
        # Where this stamp's and the next stamp's packets are now.
        for lo, col in ((g["roirow"] - n, "w"), (g["roirow"] + N_ROWS - n, "lime")):
            a, b = max(lo, 0), min(lo + g["roirows"], N_ROWS)
            if b > a:
                ax.add_patch(Rectangle((x0 - 0.5, a - 0.5), g["roicols"], b - a,
                                       fill=False, ec=col, ls="--", lw=1.2))
        if q is None:
            ax.plot(x0 + g["star_col"], g["roirow"] + g["star_row"], "o", mfc="none",
                    mec="c", ms=10, mew=1.2)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_position(self.pos_amp)
        ax.set_aspect("equal" if equal else "auto")
        self.draw_inset(q)
        if full:
            ax.annotate("output\nnode", (0, 0), (60, 260), color="w", fontsize=7,
                        arrowprops=dict(arrowstyle="->", color="w"))
            ax.annotate("parallel\nshifts", (255, 600), (255, 1100), color="w", fontsize=7,
                        ha="center", arrowprops=dict(arrowstyle="->", color="w"))
        if not equal:
            ax.text(0.98, 0.98, "Cyan: Star light\nPurple: Deposited charge", color="w",
                    fontsize=7.5, ha="right", va="top", transform=ax.transAxes,
                    bbox=dict(fc="black", ec="0.6", lw=0.6))
        ax.set_xlabel("amplifier column (readout frame)", fontsize=8)
        ax.set_ylabel("amplifier row (0 = next to the serial register)", fontsize=8)
        ax.set_title("Charge in Pixels [log ADU]\nDashed: packets of this stamp (white), "
                     "of the next stamp (green)", fontsize=8)
        ax.tick_params(labelsize=7)
        ar = self.ax_reg
        ar.clear()
        if reg is not None:
            ar.imshow(np.log10(1 + reg[None, :]), aspect="auto", cmap=CHARGE_CMAP, vmin=0,
                      vmax=self.vmax, extent=(ext[0], ext[1], 0, 1))
        ar.set_facecolor("black")
        ar.set_xlim(*xlim)
        ar.set_yticks([])
        ar.tick_params(labelsize=6)
        ar.set_title("serial register (row being read)", fontsize=7, pad=2)
        if equal:   # follow the narrowed 1:1 panel
            ax.apply_aspect()
            pa = ax.get_position()
            ar.set_position([pa.x0, self.pos_reg.y0, pa.width, self.pos_reg.height])
        else:
            ar.set_position(self.pos_reg)

    def draw_inset(self, q, half=40):
        """1:1 view of the charge around the star, with the star's light as cyan contours."""
        g = self.geo
        ai = self.ax_in
        ai.clear()
        if q is None:
            ai.set_visible(False)
            return
        ai.set_visible(True)
        ys, xs = g["roirow"] + g["star_row"], g["star_col"]
        r0, r1 = max(ys - half, 0), min(ys + half + 1, N_ROWS)
        c0, c1 = max(xs - half, 0), min(xs + half + 1, g["roicols"])
        ext = (g["roicol"] + c0 - 0.5, g["roicol"] + c1 - 0.5, r0 - 0.5, r1 - 0.5)
        ai.imshow(np.log10(1 + q[r0:r1, c0:c1]), origin="lower", cmap=CHARGE_CMAP, vmin=0,
                  vmax=self.vmax, extent=ext, interpolation="nearest")
        yy, xx = np.mgrid[r0:r1, c0:c1]
        star = np.exp(-0.5 * ((yy - ys) ** 2 + (xx - xs) ** 2) / self.sigma ** 2)
        ai.contour(g["roicol"] + xx, yy, star, levels=[0.1, 0.5], colors="c", linewidths=0.8)
        ai.set_aspect("equal")
        ai.text(0.04, 0.96, "1:1 around the star", fontsize=6.5, color="w", va="top",
                transform=ai.transAxes)
        ai.tick_params(labelsize=5, colors="w")
        for sp_ in ai.spines.values():
            sp_.set_color("w")

    def draw_right(self, t):
        g = self.geo
        ax = self.ax_stamp
        ax.clear()
        ax.imshow(np.log10(1 + np.nan_to_num(self.stamp_live)), origin="lower", cmap=CHARGE_CMAP,
                  vmin=0, vmax=self.vmax, aspect="equal")
        ax.set_title("Stamp as digitized [log ADU]", fontsize=8)
        ax.set_xlabel("ROI column", fontsize=7)
        ax.set_ylabel("ROI row", fontsize=7)
        ax.tick_params(labelsize=7)
        af = self.ax_flux
        af.clear()
        if self.digits:
            d = np.array(self.digits)
            af.semilogy(d[:, 0] * 1e3, np.clip(d[:, 1], 0.3, None), ".", ms=3, color="C0",
                        label="star columns +/- 4, summed per ROI row")
        af.set_yscale("log")
        af.axvline(t * 1e3, color="C3", lw=0.8)
        af.set_xlim(-0.02 * self.t_max * 1e3, self.t_max * 1e3)
        af.set_ylim(*self.flux_ylim)
        af.set_xlabel("time (ms)", fontsize=8)
        af.set_ylabel("flux per ROI row (ADU)", fontsize=8)
        af.set_title("Flux vs. Time", fontsize=8)
        af.tick_params(labelsize=7)
        if self.digits:
            af.legend(fontsize=6.5, loc="upper left")


PHASE_TEXT = {
    "integration": "integration: no clocking, charge collects",
    "fast_pre": "fast parallel shifts, 13.5 us/row: ROI moves to row 0",
    "slow": "slow line read: per row 200 pixels of 512 are read, 0.727 ms per line",
    "fast_post": "fast parallel shifts: the rest of the amplifier is dumped",
}


def make_movie(case, run, survey_csv):
    cfg = CASES[case]
    row, c3, ser, spec = load_case(cfg["visit"], cfg["det"])
    s_r, s_c = int(row["star_row"]), int(row["star_col"])
    open_k = np.where(c3[2:, max(s_r - 7, 0):s_r + 8, max(s_c - 7, 0):s_c + 8].sum(axis=(1, 2))
                      > 0.5 * row["flux_med"])[0] + 2
    med = np.median(c3[open_k], axis=0)
    period0 = float(row["period_s"])
    s0 = shift_times(TIMING, int(row["roirow"]), int(row["roirows"]), int(row["roicols"]),
                     int(row["roiflush"] or 2))
    _, dwell0, _ = star_crossing(row["star_row"], int(row["roirow"]), int(row["roirows"]),
                                 int(row["roicols"]), period0, TIMING, int(row["roiflush"] or 2))
    psf = fit_psf(med, s_r, s_c, dwell0, period0 - s0[N_ROWS])
    sigma, rate = psf["s1"], psf["rate"]
    roirow, roirows, roicols = int(row["roirow"]), int(row["roirows"]), int(row["roicols"])
    roiflush = int(row["roiflush"] or 2)
    s = shift_times(TIMING, roirow, roirows, roicols, roiflush)
    period = float(row["period_s"])
    geo = dict(s=s, period=period, t_int=period - s[N_ROWS], roirow=roirow, roirows=roirows,
               roicols=roicols, roicol=int(row["roicol"]), roiflush=roiflush,
               star_col=s_c, star_row=s_r, t_line=line_time(TIMING, roicols),
               n_shown=2 if case == "lower" else 1)
    mv = Movie(case, row, sigma, rate, geo)
    full = (-0.5, N_COLS_AMP - 0.5)
    zoom = (geo["roicol"] - 0.5, geo["roicol"] + roicols - 0.5)

    # Intro: the ROI in the whole amplifier at 1:1, then its columns at 1:1, then stretched.
    mv.header("the ROI in the amplifier (1:1)", 0.0)
    mv.draw_amp(None, None, full, full=True, equal=True)
    mv.draw_right(0.0)
    mv.add(3000)
    for f in np.linspace(0, 1, 6)[1:]:
        lim = (full[0] + f * (zoom[0] - full[0]), full[1] + f * (zoom[1] - full[1]))
        mv.draw_amp(None, None, lim, full=f < 0.5, equal=True)
        mv.add(150)
    mv.add(800)
    mv.header("ROI columns, horizontal scale stretched from here on", 0.0)
    mv.draw_amp(None, None, zoom)
    mv.add(2000)

    ylim = (-0.5, N_ROWS - 0.5)
    if case == "upper":   # all the action is within the bottom 400 rows
        target = (-0.5, 419.5)
        for f in np.linspace(0, 1, 6)[1:]:
            ylim = (ylim[0], (N_ROWS - 0.5) + f * (target[1] - (N_ROWS - 0.5)))
            mv.draw_amp(None, None, zoom, ylim=ylim)
            mv.add(150)
    mv.ylim = ylim

    pre = Amp(roicols, roirow + s_r, s_c, psf)
    prof = streak_profile(run_cycles(pre, geo, 2, 0, lambda ev: None)[-1], s_c, 12, 30)
    prof = prof[prof > 1.0]
    mv.flux_ylim = (0.25 * np.percentile(prof, 1), 15 * prof.max())   # headroom for legend

    amp = Amp(roicols, roirow + s_r, s_c, psf)
    slow_step = 3 if case == "lower" else 2
    fast_frames = 14
    state = dict(last_phase=None)

    def cb(ev):
        if ev["digit"] is not None:
            j, flux = ev["digit"]
            t_col = ev["t_readout"] + mv.t_collect_rel[j]
            slow = float(np.isclose(mv.dwell_rel[j], geo["t_line"], rtol=1e-6))
            mv.digits.append((ev["t"], flux, t_col, slow))
        ph, n = ev["phase"], ev["n"]
        if ph != state["last_phase"] and ph == "integration":
            mv.stamp_live[:] = np.nan
        show = False
        if ph == "integration":
            show = True
        elif ph == "fast_pre":
            show = roirow < 20 and n == roirow or roirow >= 20 and (
                n % max(roirow // fast_frames, 1) == 0 or n == roirow)
        elif ph == "slow":
            j = n - roirow - 1
            show = j % slow_step == 0 or j == roirows - 1
        elif ph == "fast_post":
            post = N_ROWS - roirow - roirows
            m = n - roirow - roirows
            show = post >= 20 and (m % max(post // fast_frames, 1) == 0) or n == N_ROWS
        state["last_phase"] = ph
        if show:
            q = amp.image()[0]
            reg = mv.last_reg
            mv.header(PHASE_TEXT[ph] + (f" (line {n - roirow} of {roirows})" if ph == "slow"
                                        else ""), ev["t"])
            mv.draw_amp(q, reg, zoom, ylim=mv.ylim, n=(n if ph != "integration" else 0))
            mv.draw_right(ev["t"])
            mv.add(FRAME_MS)

    # Wrap Amp.shift to keep the register row for display and the live stamp.
    orig_shift = amp.shift

    def shift_and_keep():
        reg, sl = orig_shift()
        mv.last_reg = reg
        n_done = amp.off % N_ROWS if amp.off % N_ROWS else N_ROWS
        j = n_done - roirow - 1
        if 0 <= j < roirows:
            mv.stamp_live[j] = reg
        return reg, sl
    amp.shift = shift_and_keep
    mv.last_reg = np.zeros(roicols, np.float32)
    n_hidden = 2
    stamps = run_cycles(amp, geo, n_hidden + geo["n_shown"], geo["n_shown"], cb)
    model = stamps[-1]
    mv.add(1500)

    # End panels.
    k_data = int(open_k[min(10, len(open_k) - 1)])
    data = c3[k_data]
    ends = end_panels(case, row, model, data, med, geo, mv, ser, spec, survey_csv, k_data)
    for fig, ms in ends:
        mv.frames.append(to_image(fig))
        mv.durations.append(ms)
    plt.close(mv.fig)
    write_mp4(mv.frames, mv.durations, run.path / f"streak_{case}.mp4")
    gif = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT) for f in mv.frames]
    out = run.path / f"streak_{case}.gif"
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=mv.durations,
                loop=0, optimize=True, disposal=1)
    for i, (fig, _) in enumerate(ends):
        fig.savefig(run.path / f"streak_{case}_end{i + 1}.png", dpi=100)
    print(f"{case}: {len(mv.frames)} frames, {sum(mv.durations) / 1e3:.0f} s, "
          f"{out.stat().st_size / 1e6:.1f} MB; PSF sigma {psf['s1']:.2f} / {psf['s2']:.2f} px, "
          f"core fraction {psf['w']:.2f}", flush=True)
    return ends, dict(case=case, sigma_px=sigma, rate=rate, row=row, k_data=k_data)


def write_mp4(frames, durations, path):
    """H.264 MP4 (for slides) from RGB frames with per-frame durations [ms]."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        lines = []
        for i, (f, ms) in enumerate(zip(frames, durations)):
            name = f"f{i:04d}.png"
            f.save(pathlib.Path(tmp) / name)
            lines += [f"file '{name}'", f"duration {ms / 1e3:.3f}"]
        lines.append(f"file 'f{len(frames) - 1:04d}.png'")   # concat needs the last repeated
        (pathlib.Path(tmp) / "list.txt").write_text("\n".join(lines) + "\n")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-i", "list.txt",
                        "-vf", "fps=20,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(path.resolve())], cwd=tmp, check=True)


def streak_profile(img, c, side_lo=gs.BKG_COLS[0], side_hi=gs.BKG_COLS[1]):
    """Star-column (+/- 4) sum per row, minus the side-band median level."""
    ncol = img.shape[1]
    cols = np.arange(max(c - HALF, 0), min(c + HALF + 1, ncol))
    side = np.r_[max(c - side_hi, 0):max(c - side_lo, 0), c + side_lo:min(c + side_hi, ncol)]
    lvl = np.median(img[:, side], axis=1)
    return img[:, cols].sum(axis=1) - len(cols) * lvl


def end_panels(case, row, model, data, med, geo, mv, ser, spec, survey_csv, k_data):
    figs = []
    title = CASES[case]["title"]
    vmax = mv.vmax

    def new(ttl):
        fig = plt.figure(figsize=(11, 6.5))
        fig.text(0.07, 0.955, title, fontsize=12, weight="bold")
        fig.text(0.07, 0.915, ttl, fontsize=9)
        return fig

    fig = new(f"Model stamp vs data stamp {k_data} of visit {row['exposure']} "
              f"{row['det_name']} (raw minus the column median of shutter-closed stamps 0-1)")
    for i, (img, lab) in enumerate(((model, "model: simulated stamp, star light only"),
                                    (data, f"data: stamp {k_data}, column bias subtracted"))):
        ax = fig.add_axes([0.07 + 0.46 * i, 0.1, 0.4, 0.74])
        im = ax.imshow(np.log10(np.clip(img, 1, None)), origin="lower", cmap="magma", vmin=0,
                       vmax=vmax)
        ax.set_title(lab + " (log10 ADU)", fontsize=9)
        ax.set_xlabel("ROI column")
        ax.set_ylabel("ROI row")
    fig.colorbar(im, ax=fig.axes, fraction=0.03, label="log10(ADU above bias)")
    figs.append((fig, 4000))

    c = geo["star_col"]
    pm, pd_ = streak_profile(model, c), streak_profile(data, c)
    tm = mv.t_collect_rel
    fig = new("Flux time history: star-column flux per ROI row vs the time its light arrived "
              "(ms from the stamp's readout start; negative = previous cycle)")
    ax = fig.add_axes([0.09, 0.12, 0.86, 0.72])
    order = np.argsort(tm)
    ax.semilogy(tm[order] * 1e3, np.clip(pd_[order], 0.3, None), ".", ms=4, color="0.3",
                label=f"data, stamp {k_data}")
    ax.semilogy(tm[order] * 1e3, np.clip(pm[order], 0.3, None), "-", color="C1", lw=1.5,
                label="model: star flux rate x time on the star's row")
    ax.set_xlabel("time the packet sat on the star's row (ms from STMPTIME)")
    ax.set_ylabel("star columns +/- 4, minus side-band level (ADU per ROI row)")
    ax.set_title("Star columns +/- 4 flux per ROI row vs light-arrival time, data and model",
                 fontsize=10)
    ax.legend(fontsize=8)
    slow = np.isclose(mv.dwell_rel, geo["t_line"], rtol=1e-6)
    if slow.sum() > 10:
        ratio = np.median(pd_[slow]) / np.median(pm[slow])
        ax.text(0.99, 0.03, f"slow rows: data / model = {ratio:.2f} (median, dimensionless); "
                "model PSF: double Gaussian fitted to the star's column profile", fontsize=8,
                ha="right", transform=ax.transAxes)
    figs.append((fig, 4500))

    if len(ser):
        st = sorted(ser.stamp.unique())[:8]
        g = ser[ser.stamp.isin(st)].sort_values("t_mjd")
        t = (g.t_mjd - g.t_mjd.min()) * 86400.0
        fig = new("Serial-direction centroid of the slow streak vs time, 8 consecutive stamps "
                  "(fixed pattern per row removed)")
        ax = fig.add_axes([0.08, 0.12, 0.56, 0.72])
        xc = (g.xc_arcsec - g.groupby("row").xc_arcsec.transform("median")) * 1e3
        for k_, gg in g.assign(xc=xc, t=t).groupby("stamp"):
            ax.plot(gg.t, gg.xc, ".-", ms=2, lw=0.5)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("serial-direction centroid (mas)")
        ax.set_title("Streak centroid vs time, stamps " + f"{st[0]}-{st[-1]}", fontsize=10)
        ax2 = fig.add_axes([0.71, 0.12, 0.26, 0.72])
        g1 = g.assign(xc=xc)[g.stamp == st[0]].sort_values("t_mjd")
        ax2.plot((g1.t_mjd - g1.t_mjd.min()) * 86400e3, g1.xc, ".-", ms=3, lw=0.6)
        ax2.set_xlabel("time (ms)")
        ax2.set_title(f"One stamp ({st[0]}): {len(g1)} rows, 0.727 ms apart", fontsize=9)
        figs.append((fig, 4500))

        L = int(spec.seg_len.max())
        ex = spec[(spec.quantity == "xc_arcsec") & (spec.seg_len == L)]
        ctl = spec[(spec.quantity == "pxc_arcsec") & (spec.seg_len == L)]
        st = va.guider_streak(columns=["visit_id", "detector", "day_obs", "roicols",
                                       "seg_len_max", "pxc_rms_40_60_mas",
                                       "r40_bitflip_night", "xc_floor_mas_rthz"])
        me = st[(st.visit_id == row["exposure"]) & (st.detector == row["detector"])].iloc[0]
        pool = st[(st.seg_len_max >= L) & (st.roicols == 200) & (st.pxc_rms_40_60_mas < 2)
                  & ~st.r40_bitflip_night.astype(bool)
                  & ~((st.visit_id == row["exposure"]) & (st.detector == row["detector"]))]
        near = pool.iloc[np.argsort(np.abs(np.log(pool.xc_floor_mas_rthz
                                                  / me.xc_floor_mas_rthz)))[:N_MATCH]]
        sub = subsample_asd(near, L)
        f_lo, f_hi = near.xc_floor_mas_rthz.min(), near.xc_floor_mas_rthz.max()
        fig = new(f"ASD of the serial-direction centroid, {L}-row segments: this streak and the "
                  f"{len(near)} good streaks with the closest white floor "
                  f"({f_lo:.3f}-{f_hi:.3f} mas/sqrt(Hz))")
        ax = fig.add_axes([0.09, 0.12, 0.86, 0.72])
        fl = me.xc_floor_mas_rthz
        lo = sub[sub.freq_hz < 250]   # above, floor-removed is noise about zero by construction
        ax.fill_between(lo.freq_hz, lo.p16, lo.p84, color="0.75", alpha=0.5,
                        label="subsample, floor removed: 16-84 percentile")
        ax.loglog(lo.freq_hz, lo.p50, "-", color="0.35", lw=2.5,
                  label="subsample, floor removed: median")
        ax.loglog(sub.freq_hz, sub.raw_mean, "-", color="0.35", lw=0.7,
                  label="subsample, raw: mean power")
        e = ex[ex.freq_hz < 250]
        ax.loglog(e.freq_hz, np.sqrt(np.clip(e.asd ** 2 - fl ** 2, 0, None)), "-", color="C0",
                  lw=2.5, label="this streak, floor removed (below 250 Hz)")
        ax.loglog(ex.freq_hz, ex.asd, "-", color="C0", lw=0.7, label="this streak, raw")
        ax.loglog(ctl.freq_hz, ctl.asd, ":", color="C0", lw=1, label="this streak's control pxc, raw")
        ax.axvspan(150, 700, color="0.93", zorder=0)
        ax.set_ylim(0.3 * min(ctl.asd.min(), fl), None)
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("ASD (mas / sqrt(Hz))")
        ax.set_title("ASD of serial-direction centroid, raw and with the white floor removed "
                     "(median ASD over 250-400 Hz, per streak)", fontsize=10)
        ax.legend(fontsize=8)
        figs.append((fig, 6000))
    else:
        fig = new("No slow streak")
        dw = TIMING.t_fast_row
        y_star = int(row["roirow"] + row["star_row"])
        lo_r = y_star + int(row["roirow"]) + 1 - N_ROWS
        hi_r = lo_r + int(row["roirows"]) - 1
        fig.text(0.1, 0.35, textwrap_text(
            f"During the slow line reads, every packet pauses, including the ones on the "
            f"star's row (amplifier row {y_star}), and they do collect 0.727 ms of light each "
            f"(cyan near the star in the animation). But those packets end the cycle at "
            f"amplifier rows {lo_r}-{hi_r}, outside the ROI (rows {int(row['roirow'])}-"
            f"{int(row['roirow'] + row['roirows'] - 1)}), and are dumped by the next cycle's "
            "fast shifts, never read."), fontsize=12, va="top")
        fig.text(0.1, 0.6, textwrap_text(
            f"With ROIROW = {int(row['roirow'])}, every packet crosses the star's row during a "
            f"fast shift: {dw * 1e6:.1f} us per row, {dw / (row['roimilli'] * 1e-3):.1e} of the "
            "50 ms integration. The streak is then a few ADU per row, sampled only every "
            "13.5 us over 2.7 ms, so there is no centroid series and no spectrum. A slow streak "
            "needs the ROI within about 200 rows (ROIROWS) of a segment end."), fontsize=12,
            va="top")
        figs.append((fig, 5000))
    return figs


def subsample_asd(streaks, L):
    """Floor-removed ASD percentiles and raw mean-power ASD of `streaks`, `L`-row segments."""
    keys = set(zip(streaks.visit_id, streaks.detector))
    floor = dict(zip(zip(streaks.visit_id, streaks.detector), streaks.xc_floor_mas_rthz))
    parts = []
    for night in sorted(streaks.day_obs.unique()):
        sp = gs_reader.load("spectra", int(night))
        sp = sp[(sp.quantity == "xc_arcsec") & (sp.seg_len == L)]
        parts.append(sp[[k in keys for k in zip(sp.exposure, sp.detector)]])
    sp = pd.concat(parts, ignore_index=True)
    sp["fl"] = [floor[k] for k in zip(sp.exposure, sp.detector)]
    sp["exc"] = np.sqrt(np.clip(sp.asd ** 2 - sp.fl ** 2, 0, None))
    sp["f"] = sp.freq_hz.round(3)
    g = sp.groupby("f")
    return pd.DataFrame(dict(freq_hz=g.f.first(), p16=g.exc.quantile(0.16),
                             p50=g.exc.median(), p84=g.exc.quantile(0.84),
                             raw_mean=np.sqrt(g.apply(lambda x: (x.n_seg * x.asd ** 2).sum()
                                                      / x.n_seg.sum(), include_groups=False))))


def textwrap_text(t, width=95):
    import textwrap
    return textwrap.fill(t, width)


def main(argv=None):
    args = parse_args(argv)
    run = study_run("guider/streak_oscillation", args.label)
    survey = run.path.parent / args.survey_run / "combined_asd.csv"
    results = []
    for case in args.cases.split(","):
        results.append(make_movie(case, run, survey))
    with PdfPages(run.path / "streak_animation.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.94, "How guide stars make readout streaks: animations", fontsize=15,
                 weight="bold", va="top")
        fig.text(0.06, 0.88, textwrap_text(
            "Three GIFs (streak_upper.gif, streak_lower.gif, streak_middle.gif) simulate one "
            "guider amplifier through the ReadGuider cycle: integration with no clocking, "
            "ROIROW fast parallel shifts (13.5 us per row), 2 serial flushes (2.28 ms), "
            "200 slow lines (one parallel shift into the serial register, 200 pixels read, "
            "0.727 ms each), then the remaining fast shifts, so every cycle shifts all 2000 "
            "rows. Shift times are from rubinwork.guider_readout, the model the guider_streaks "
            "product uses. Only the star's light is simulated: a Gaussian with the sigma "
            "fitted to the median stamp and the flux of the data, fixed at its amplifier row "
            "and column; each packet gains the star's light for as long as it sits on the "
            "star's row. Left panel: deposited charge in the amplifier's ROI columns (purple, log ADU), "
            "the star's light at its fixed position (cyan), and dashed outlines of where this "
            "stamp's packets (white) and the next stamp's packets (green) are; the serial "
            "register below. Right: the stamp as it is digitized, and the star-column flux per "
            "ROI row vs time. Frames are time-warped; the clock shows real time. The pages "
            "that follow are the end panels of each GIF: model vs data stamp, flux time "
            "history, centroid vs time, and the centroid ASD with 128-row segments, raw and "
            "with each streak's white floor removed, against the 200 good streaks with the "
            "closest white floor (median and 16-84 percentile band).", 110), fontsize=10, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        for ends, info in results:
            for fig, _ in ends:
                pdf.savefig(fig)
                plt.close(fig)
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
