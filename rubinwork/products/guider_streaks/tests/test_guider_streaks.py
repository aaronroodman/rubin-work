import numpy as np
import pytest

from rubinwork import guider_streak as gs
from rubinwork.products.guider_streaks import reader

CUTS = dict(reader.variant_config()["cuts"], configs=[[200, 50]])
GOOD = dict(roirows=200, roimilli=50, roicols=200, n_corrupt_closed=0, star_row=100,
            star_col=100, peak_med=10000.0, peak_max=12000.0, n_flat=1, n_slow_hi=120,
            n_slow_lo=0, other_peak_frac=0.0)


def test_variant_config():
    cfg = reader.variant_config()
    assert reader.PRODUCT_VARIANT in reader.variants()
    assert reader.configs_for_night(20260615) == [[200, 50], [400, 200]]
    assert reader.configs_for_night(20261127) == [[200, 50], [400, 200]]
    assert cfg["first_night"] == 20260222
    assert reader.plateau("NO_SUCH", "C00") == cfg["saturation_default_adu"]["end"]
    assert reader.plateau("R04_SG1", "C03") == cfg["saturation_adu"]["R04_SG1"]["interior"]
    assert reader.plateau("R04_SG1", "C17") == cfg["saturation_adu"]["R04_SG1"]["end"]


@pytest.mark.parametrize("change,reason", [
    ({}, ""),
    ({"roirows": 400, "roimilli": 100}, "config"),
    ({"n_corrupt_closed": 5000}, "corrupt"),
    ({"peak_med": 100.0}, "faint"),
    ({"n_flat": 6}, "saturated"),
    ({"peak_max": 44000.0}, "saturated"),
    ({"star_col": 3}, "edge"),
    ({"n_slow_hi": 10}, "no_slow_streak"),
    ({"other_peak_frac": 0.5}, "not_isolated"),
])
def test_select(change, reason):
    assert gs.select(dict(GOOD, **change), CUTS, 50000.0) == reason


def test_spectra_recovers_sinusoid_amplitude():
    # A 100 Hz sinusoid of amplitude A mas in x-centroid; white noise elsewhere.
    dt, n_stamps, n_rows, amp_mas, f0 = 0.727e-3, 120, 150, 5.0, 100.0
    rng = np.random.default_rng(1)
    k, j = np.meshgrid(np.arange(n_stamps), np.arange(n_rows), indexing="ij")
    t = k * 0.222 + j * dt + rng.uniform(0, 1, size=(n_stamps, 1))  # random phase per stamp
    xc = amp_mas * 1e-3 * np.sin(2 * np.pi * f0 * t) + 1e-4 * rng.normal(size=t.shape)
    ser = dict(stamp=k.ravel(), row=j.ravel(), side=np.full(k.size, "hi"),
               dwell_s=np.full(k.size, dt), xc_arcsec=xc.ravel(),
               xw_arcsec=np.zeros(k.size), flux_adu=np.full(k.size, 1e4),
               pxc_arcsec=np.zeros(k.size), lvl_adu=np.zeros(k.size))
    rows = [r for r in gs.spectra(ser, (128,)) if r["quantity"] == "xc_arcsec"]
    f = np.array([r["freq_hz"] for r in rows])
    asd = np.array([r["asd"] for r in rows])
    df = f[1] - f[0]
    # Power summed over the line, with the Hann window's equivalent noise bandwidth (1.5
    # bins), is the sinusoid's mean square A^2 / 2.
    band = np.abs(f - f0) < 3 * df
    power = (asd[band] ** 2).sum() * df
    assert np.sqrt(2 * power) == pytest.approx(amp_mas, rel=0.1)
    assert f[np.argmax(asd)] == pytest.approx(f0, abs=df)


def test_stamp_clock_short_files():
    from rubinwork.guider_readout import fit_stamp_clock
    assert np.isnan(fit_stamp_clock([5.0])[1])
    assert np.isnan(fit_stamp_clock([])[0])


def test_zip_url():
    from rubinwork.products.guider_streaks.builders.build_night import zip_url
    assert zip_url("/raw", 20260315, 2026031500521, "R40_SG1") == (
        "file:///raw/20260315/MC_O_20260315_000521.zip"
        "#zip-path=MC_O_20260315_000521_R40_SG1_guider.fits")


def _series(t_signal, rng, n_stamps=100, n_rows=120, dt=0.727e-3, t0=0.0, noise=1e-4):
    """Series of one streak whose x-centroid is t_signal(t) [arcsec] plus white noise."""
    import pandas as pd
    k, j = np.meshgrid(np.arange(n_stamps), np.arange(n_rows), indexing="ij")
    t = t0 + k * 0.222 + j * dt
    xc = t_signal(t) + noise * rng.normal(size=t.shape)
    return pd.DataFrame(dict(stamp=k.ravel(), row=j.ravel(), side="hi",
                             t_mjd=(t / 86400.0).ravel(), dwell_s=dt, xc_arcsec=xc.ravel(),
                             pxc_arcsec=noise * rng.normal(size=t.size),
                             xw_arcsec=0.0, flux_adu=1e4, lvl_adu=0.0))


def test_band_stats_recovers_band_rms():
    import pandas as pd
    rng = np.random.default_rng(2)
    amp = 5e-3   # arcsec
    ser = _series(lambda t: amp * np.sin(2 * np.pi * 50.0 * t + rng.uniform(0, 6.3)), rng)
    spec = pd.DataFrame(gs.spectra({c: ser[c].to_numpy() for c in ser}, (32, 64)))
    st = gs.band_stats(spec)
    # 50 Hz sits in the 40-60 Hz bin of 64-row segments (bins 21.5 Hz apart); the Hann
    # window leaks part of it into the neighbours, so take 20-100 Hz together.
    total = np.sqrt(st["xc_rms_20_40"] ** 2 + st["xc_rms_40_60"] ** 2 + st["xc_rms_60_100"] ** 2)
    assert total == pytest.approx(amp * 1e3 / np.sqrt(2), rel=0.15)
    assert st["xc_excess_100_250"] < 0.1 * total
    assert st["seg_len_max"] == 64


def test_pair_coherence():
    rng = np.random.default_rng(3)
    common = lambda t: 3e-3 * np.sin(2 * np.pi * 50.0 * t)  # noqa: E731
    a = _series(common, rng)
    b = _series(common, rng, n_rows=90)
    c = _series(lambda t: 0 * t, rng)
    ab = gs.pair_coherence(a, b)
    ac = gs.pair_coherence(a, c)
    assert ab["xc_coh_40_60"] > 0.9 and abs(ab["xc_phase_40_60"]) < 10
    assert ac["xc_coh_40_60"] < 0.1
    assert ab["pxc_coh_40_60"] < 0.1
    assert ab["seg_len"] == 64 and ab["overlap_rows"] == 90
