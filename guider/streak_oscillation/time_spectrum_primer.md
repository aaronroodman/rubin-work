# Time-series spectra: PSD, ASD and band RMS

> **Status:** current · **Last updated:** 2026-12-14 · **Kind:** reference (method)

How a time series becomes a power spectral density (PSD) and an amplitude spectral
density (ASD), and how an ASD gives the root-mean-square (RMS) motion in a frequency
band. The examples use the guide-star streak centroid of this study: samples every
Δt = 0.727 ms (one slow line), in milliarcseconds (mas).

## 1. Sampling: what sets the band and the resolution

A series of N samples, Δt apart, lasting T = N Δt:

| quantity | formula | streak value |
|---|---|---|
| Nyquist frequency (top of the band) | f_N = 1 / (2 Δt) | 688 Hz |
| bin width (frequency resolution) | Δf = 1 / T | 10.7 Hz for 128 samples (93 ms) |
| lowest useful frequency | about 1-2 Δf | about 10-20 Hz for 128 samples |

The sampling interval fixes how high the spectrum reaches; the length of the stretch
analysed together fixes how finely it is resolved. For streaks the length is limited by
one stamp's slow run, at most about 180 rows (130 ms).

## 2. The PSD

The one-sided PSD S(f), in mas²/Hz, is defined so that its integral over positive
frequencies is the variance of the series (Parseval's theorem):

    σ² = ∫₀^{f_N} S(f) df

From N samples x_n with a taper (window) w_n, the discrete Fourier transform is

    X_k = Σ_n w_n x_n exp(−2πi k n / N),   f_k = k / (N Δt)

and the one-sided PSD estimate is

    S_k = 2 Δt |X_k|² / Σ_n w_n²     (0 < k < N/2)

The factor 2 folds the negative frequencies onto the positive ones (the frequency-zero
and Nyquist bins are not doubled). Dividing by Σ w_n² instead of N keeps the noise power
right whatever the taper. Then Σ_k S_k Δf equals the variance of the tapered series,
which is the variance of x for stationary noise.

**Why taper.** A finite stretch has hard edges, which leak power from strong
frequencies, such as slow drifts, into every bin. A Hann window,
w_n = sin²(π n / N), brings the edges smoothly to zero and cuts the leakage by orders of
magnitude. The cost is a wider peak. A Hann window's equivalent noise bandwidth (ENBW),
N Σw² / (Σw)², is 1.5 bins.

**Welch averaging.** One periodogram has a 100 % scatter per bin. Welch's method cuts the
series into segments of L samples (50 % overlap), removes each segment's mean, tapers,
computes S_k per segment and averages. M segments give a relative scatter of about
1/√M per bin. Bins are 1 / (L Δt) wide:

| L (rows) | segment (ms) | Δf (Hz) |
|---|---|---|
| 32 | 23 | 43.0 |
| 64 | 47 | 21.5 |
| 128 | 93 | 10.7 |

`rubinwork.guider_streak.spectra` does this per stamp, within each stamp's slow run, and
averages over all segments of all stamps, after removing the per-row median over stamps
(the fixed pattern locked to the readout).

## 3. The ASD

    ASD(f) = √S(f)     in mas/√Hz

The ASD carries the signal's own unit per root bandwidth, and white noise is flat in it.
Power adds and amplitude does not, so **never add or average ASDs**. Square them, add or
average the PSDs, then take the root. A combined spectrum over many streaks is
√(mean of S), not the mean of the ASDs.

## 4. From ASD to RMS

The variance in a band is the PSD integrated over the band:

    σ_band² = ∫_{f1}^{f2} S(f) df ≈ Σ_{f1 ≤ f_k < f2} ASD_k² Δf

and σ_band, in mas, is the band RMS. Over all frequencies, 0 to f_N, it is the total RMS.
Bands add in quadrature: σ_total² = Σ σ_band².

Quick rule: a flat ASD of A over a bandwidth B gives σ = A √B.

- Streak plateau: about 2 mas/√Hz over 10-40 Hz, so σ ≈ 2 × √30 ≈ 11 mas.
- Streak floor: 0.25 mas/√Hz over 250-688 Hz, so σ ≈ 0.25 × √438 ≈ 5 mas, all noise.

`rubinwork.guider_streak.band_stats` sums ASD_k² Δf over the bins centred in each band,
using the longest segment with a bin there. That gives the `value_added` columns
`xc_rms_<lo>_<hi>_mas`.

## 5. White noise and the floor

Uncorrelated noise of variance σ_n² per sample has a flat one-sided PSD:

    S_white = 2 σ_n² Δt

A streak floor of 0.1 mas/√Hz therefore means σ_n = 0.1 / √(2 × 0.727e-3 s) = 2.6 mas
per row: the photon and read noise of one row's centroid. A brighter star has a lower
floor, as 1/√flux.

Signal above the floor: subtract the floor power, S − S_floor, before integrating. That
gives the `xc_excess_<lo>_<hi>_mas` columns, with the floor taken as the median ASD over
250-400 Hz. In a single bin the difference is noisy and can go negative; the band sum is
what is meaningful.

## 6. A sinusoid in the spectrum

x(t) = A sin(2π f₀ t) has variance A²/2, all of it at f₀. In a PSD estimate that power
lands in the few bins around f₀: about 1.5 bins for a Hann window, plus its neighbours.
To recover the amplitude, sum the line's bins:

    A ≈ √(2 Σ_line S_k Δf)

The *height* of a line in an ASD is not a physical amplitude. It is about
A / √(2 × ENBW × Δf), so it rises as the resolution gets finer. That is why the
narrow-line search reports a line-to-continuum ratio, and fits the amplitude separately
by least squares.

## 7. Gaps: the whole gapped series

The streak series of one guider file is gapped: about 125 ms of samples every 222.02 ms,
for about 30 s. A Lomb-Scargle periodogram (a least-squares fit of sinusoids at each
frequency, valid for uneven sampling) uses all of it, with 1/30 s = 0.03 Hz resolution.
Two costs:

- **Aliasing.** The spectrum of the sampling pattern (the spectral window) has peaks at
  multiples of the stamp rate, 4.504 Hz (0.70 of the main peak's power at the first
  one). A line at f shows copies at f ± 4.504 k Hz. A 125 ms run cannot tell frequencies
  4.5 Hz apart, so the true one is the tallest only on average.
- **Leakage.** Each stamp's run has to be de-meaned and tapered, or the large slow
  centroid wander leaks into every frequency.

For a broadband spectrum, the gapped periodogram averaged into Welch-width bins gives the
Welch result. It adds information for narrow lines and below about 10 Hz. The line search
(`code/line_search.py`) uses it this way.

## 8. From jitter RMS to ellipticity

A one-dimensional jitter of RMS σ_j on a round Gaussian PSF of width σ_PSF adds σ_j² to
the second moment along one axis. The resulting ellipticity is

    e ≈ σ_j² / (2 σ_PSF²)      (dimensionless; both σ in the same unit)

For σ_j = 10 mas and σ_PSF = 0.4 arcsec = 400 mas, e ≈ 100 / 320000 = 3e-4. This is the
`xc_e_equiv` column, computed from the 20-150 Hz band above the floor.
