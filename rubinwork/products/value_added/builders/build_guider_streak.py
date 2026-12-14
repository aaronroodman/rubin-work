"""Build the ``guider_streak`` and ``guider_streak_pairs`` tables, one night at a time.

Reads the ``guider_streaks`` product (selected stars, their per-row series and Welch
spectra) and writes per streak the band statistics of `rubinwork.guider_streak.band_stats`,
and per pair of streaks in one visit the band coherence of
`rubinwork.guider_streak.pair_coherence`. The visit PSF size for the ellipticity
equivalent comes from the Consolidated Database (ConsDB), ``visit1_quicklook``.

Run from the repository root::

    python -m rubinwork.products.value_added.builders.build_guider_streak \\
        --day-obs 20260222-20261212 --db <live database>
    python -m rubinwork.products.value_added.builders.build_guider_streak --missing \\
        --db <live database>

``--missing`` takes the ``guider_streaks`` nights that have no rows in ``guider_streak``.
A night is replaced whole. Opens the database read-write; no other process may hold it.
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd

from rubinwork import guider_streak as gs
from rubinwork.products.guider_streaks import reader as gs_reader
from rubinwork.products.value_added import reader as efd_db
from rubinwork.products.value_added import write_manifest
from rubinwork.products.value_added.builders.build_m1m3_thermal_r2 import parse_day_obs

R40_BITFLIP_NIGHTS = (20261126, 20261201)   # inclusive; bias + 2^13..2^17 ADU on R40
PAIR_SEG_LEN = 64                           # rows; 21.5 Hz bins for a 200-column ROI


def amp_to_focal_mm(det, amp, col, row):
    """Focal-plane position [mm] of amplifier readout pixel (col, row)."""
    from lsst.afw.cameraGeom import FOCAL_PLANE, PIXELS
    from lsst.geom import Point2D

    a = det[amp]
    bb = a.getBBox()
    x = bb.getMaxX() - col if a.getRawFlipX() else bb.getMinX() + col
    y = bb.getMaxY() - row if a.getRawFlipY() else bb.getMinY() + row
    p = det.getTransform(PIXELS, FOCAL_PLANE).applyForward(Point2D(float(x), float(y)))
    return p.getX(), p.getY()


def psf_sigma(nights):
    """ConsDB visit PSF sigma [arcsec] for the nights, by visit_id."""
    from rubinwork.common.telemetry_clients import make_consdb_client

    lo, hi = min(nights), max(nights)
    q = f"""SELECT visit_id, psf_sigma_median FROM cdb_lsstcam.visit1_quicklook
            WHERE visit_id BETWEEN {lo * 100000} AND {hi * 100000 + 99999}"""
    v = make_consdb_client("auto").query(q).to_pandas()
    return (v.set_index("visit_id").psf_sigma_median.astype(float) * gs.PIX_ARCSEC).to_dict()


def streak_rows(night, camera, sigma):
    """`guider_streak` rows of one night, and the series of the selected streaks."""
    cen = gs_reader.load("census", night)
    sel = cen[cen.reject == ""]
    if not len(sel):
        return pd.DataFrame(), None, sel
    spec = gs_reader.load("spectra", night)
    ser = gs_reader.load("series", night)
    spec_by = dict(tuple(spec.groupby(["exposure", "detector"])))
    xw_med = ser.groupby(["exposure", "detector"]).xw_arcsec.median()
    min_rows = gs_reader.variant_config()["cuts"]["min_slow_rows"]
    units = efd_db._GS_UNITS
    rows = []
    for r in sel.itertuples():
        key = (r.exposure, r.detector)
        st = gs.band_stats(spec_by.get(key))
        side = "hi" if r.n_slow_hi >= min_rows else "lo"
        fx, fy = amp_to_focal_mm(camera[int(r.detector)], r.amp, r.roicol + r.star_col,
                                 r.roirow + r.star_row)
        sig = sigma.get(int(r.exposure), np.nan)
        d = dict(visit_id=int(r.exposure), detector=int(r.detector), day_obs=int(night),
                 seq_num=int(r.seq_num), det_name=r.det_name, amp=r.amp,
                 ser_axis=r.ser_axis, ser_sign=int(r.ser_sign), fp_x_mm=fx, fp_y_mm=fy,
                 side=side, n_slow_rows=int(r.n_slow_hi if side == "hi" else r.n_slow_lo),
                 n_open=int(r.n_open), roirows=int(r.roirows), roicols=int(r.roicols),
                 roimilli=int(r.roimilli), roirow=int(r.roirow), roicol=int(r.roicol),
                 star_row=int(r.star_row), star_col=int(r.star_col),
                 t_line_ms=r.t_line_s * 1e3, nyquist_hz=0.5 / r.t_line_s,
                 seg_len_max=st.get("seg_len_max"),
                 flux_rate_adu_s=r.flux_med / (r.roimilli * 1e-3), peak_adu=r.peak_med,
                 peak_frac_sat=r.peak_max / r.plateau_adu,
                 xw_med_arcsec=float(xw_med.get(key, np.nan)), psf_sigma_arcsec=sig,
                 n_corrupt_closed=int(r.n_corrupt_closed),
                 r40_bitflip_night=bool(r.det_name.startswith("R40")
                                        and R40_BITFLIP_NIGHTS[0] <= night
                                        <= R40_BITFLIP_NIGHTS[1]))
        for q, u in units.items():
            d[f"{q}_floor_{u}_rthz"] = st.get(f"{q}_floor", np.nan)
            d[f"{q}_peak_hz"] = st.get(f"{q}_peak_hz", np.nan)
            d[f"{q}_peak_asd_{u}_rthz"] = st.get(f"{q}_peak_asd", np.nan)
            for lo, hi in efd_db.GUIDER_STREAK_BANDS:
                for stat in ("rms", "excess"):
                    d[f"{q}_{stat}_{lo}_{hi}_{u}"] = st.get(f"{q}_{stat}_{lo}_{hi}", np.nan)
        exc = d["xc_excess_20_150_mas"]
        d["xc_e_equiv"] = exc ** 2 / (2.0 * (sig * 1e3) ** 2) if np.isfinite(sig) else np.nan
        rows.append(d)
    return pd.DataFrame(rows), ser, sel


def pair_rows(night, streaks, ser):
    """`guider_streak_pairs` rows of one night."""
    if ser is None or not len(streaks):
        return pd.DataFrame()
    by = dict(tuple(ser.groupby(["exposure", "detector"])))
    rows = []
    for v, g in streaks.groupby("visit_id"):
        if len(g) < 2:
            continue
        for a, b in itertools.combinations(g.sort_values("detector").itertuples(), 2):
            c = gs.pair_coherence(by[(v, a.detector)], by[(v, b.detector)], PAIR_SEG_LEN)
            if c is None:
                continue
            d = dict(visit_id=int(v), day_obs=int(night), seq_num=int(a.seq_num),
                     detector_a=a.detector, detector_b=b.detector, det_a=a.det_name,
                     det_b=b.det_name, side_a=a.side, side_b=b.side,
                     ser_axis_a=a.ser_axis, ser_axis_b=b.ser_axis, ser_sign_a=a.ser_sign,
                     ser_sign_b=b.ser_sign, axes_parallel=a.ser_axis == b.ser_axis,
                     sep_mm=float(np.hypot(a.fp_x_mm - b.fp_x_mm, a.fp_y_mm - b.fp_y_mm)),
                     seg_len=c["seg_len"], overlap_rows=c["overlap_rows"], n_seg=c["n_seg"])
            for q in ("xc", "pxc"):
                for lo, hi in efd_db.GUIDER_STREAK_BANDS[:-1]:
                    d[f"{q}_coh_{lo}_{hi}"] = c[f"{q}_coh_{lo}_{hi}"]
                    d[f"{q}_phase_{lo}_{hi}_deg"] = c[f"{q}_phase_{lo}_{hi}"]
            rows.append(d)
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--day-obs", help="YYYYMMDD, YYYYMMDD-YYYYMMDD or a comma list")
    p.add_argument("--missing", action="store_true",
                   help="guider_streaks nights with no guider_streak rows")
    p.add_argument("--db", default=None, help="database path")
    a = p.parse_args(argv)
    if not a.day_obs and not a.missing:
        p.error("give --day-obs or --missing")
    from lsst.obs.lsst import LsstCam

    have_product = set(gs_reader.nights())
    con = efd_db.open_db(a.db, readonly=False, create=True)
    try:
        efd_db.create_schema(con)
        if a.missing:
            done = {int(r[0]) for r in con.execute(
                "SELECT DISTINCT day_obs FROM guider_streak").fetchall()}
            nights = sorted(have_product - done)
        else:
            nights = [n for n in parse_day_obs(a.day_obs) if n in have_product]
        print(f"guider_streak: {len(nights)} night(s) from guider_streaks "
              f"{gs_reader.PRODUCT_VARIANT}", flush=True)
        if not nights:
            return 0
        camera = LsstCam.getCamera()
        sigma = psf_sigma(nights)
        t0 = time.time()
        n_s = n_p = 0
        for night in nights:
            streaks, ser, _ = streak_rows(night, camera, sigma)
            pairs = pair_rows(night, streaks, ser)
            n_s += efd_db.upsert_guider_streak_night(con, "guider_streak", night, streaks)
            n_p += efd_db.upsert_guider_streak_night(con, "guider_streak_pairs", night, pairs)
            print(f"  {night}: {len(streaks)} streaks, {len(pairs)} pairs; "
                  f"{time.time() - t0:.0f} s", flush=True)
        tot = [con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
               for t in ("guider_streak", "guider_streak_pairs")]
        print(f"wrote {n_s} streaks, {n_p} pairs; tables hold {tot[0]} and {tot[1]}")
    finally:
        con.close()
    write_manifest.finish_build(a.db, build_options={
        "what": "guider_streak", "day_obs": a.day_obs or "missing",
        "guider_streaks_variant": gs_reader.PRODUCT_VARIANT})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
