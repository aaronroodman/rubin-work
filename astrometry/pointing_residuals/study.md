---
study: pointing_residuals
topic: astrometry
status: active
question: What patterns in elevation, camera rotator angle and azimuth do the per-exposure pointing-model errors (encoder-derived minus plate-solved boresight) show since the MTAOS pointing correction started on 2026-06-01?
answer: 'The 2026-02-17 TPOINT model fits its own epoch except AW, which is about 6 arcsec too large in every epoch since (AW change -6.6 to -4.3 arcsec, Huber fits). Since the MTAOS collimation offset began, TF needs about -10.4 arcsec (it had absorbed the uncorrected Trim pointing), and after the shutdown the constants moved (IE +9.0, CA -15.2 arcsec). Fit residuals are 2.3 to 3.3 arcsec nMAD per axis; the signed rotation error reaches -100 arcsec at rotator -70 deg. With the v24 LUT, TPOINT terms alone leave 23.7 arcsec nMAD cross-elevation; adding the TCSpk rotator terms PSR1, PSR2, PZR1, PZR2 brings epoch C + v24 to 2.8 and 2.9 arcsec (proposed models in epoch_c_tpoint.pdf).'
uses:
  lut_astrometry: v24-cells-extrap140@20261217
  rubintv_metadata: lsstcam@live
  value_added: v1@snapshots/20261217
started: 2026-12-17
---

# `pointing_residuals`

## Question

What patterns in elevation, camera rotator angle and azimuth do the per-exposure pointing-model errors (encoder-derived minus plate-solved boresight) show since the MTAOS pointing correction started on 2026-06-01?

## Current answer

The 2026-02-17 TPOINT model fits its own epoch except AW, which is about 6 arcsec too large in every epoch since (AW change -6.6 to -4.3 arcsec, Huber fits). Since the MTAOS collimation offset began, TF needs about -10.4 arcsec (it had absorbed the uncorrected Trim pointing), and after the shutdown the constants moved (IE +9.0, CA -15.2 arcsec). Fit residuals are 2.3 to 3.3 arcsec nMAD per axis; the signed rotation error reaches -100 arcsec at rotator -70 deg. With the v24 LUT, TPOINT terms alone leave 23.7 arcsec nMAD cross-elevation; adding the TCSpk rotator terms PSR1, PSR2, PZR1, PZR2 brings epoch C + v24 to 2.8 and 2.9 arcsec (proposed models in epoch_c_tpoint.pdf).

## Log

### 2026-12-17 — started

Study created.

### 2026-12-17 — first heat maps, from 2026-06-01

Data: RubinTV's per-exposure pointing offsets, copied from the Summit as product
`rubintv_metadata lsstcam@live` (439 nights, 20241003 to 20261217) and stored in the
value-added database as the new `pointing` group (snapshot `20261217`). Elevation, azimuth
and camera rotator angle from ConsDB. Sign: encoder-derived (TPOINT model plus the MTAOS
collimation offset) minus plate-solved. RubinTV published no offsets on 23 of the 76 nights
since 2026-06-01, among them 20261209 to 20261212.

Run `20261217_heatmaps_from_20260601` (`code/pointing_heatmaps.py`): 28,635 exposures,
4 dropped with a total offset above 300 arcsec.

| quantity [arcsec] | median | nMAD |
|---|---|---|
| cross-elevation ΔA cos E | −11.6 | 5.4 |
| elevation ΔE | −11.2 | 7.0 |
| ΔRA cos Dec | −12.4 | 9.4 |
| ΔDec | −0.1 | 9.6 |
| ΔRot (unsigned) | 23.7 | 21.6 |

- Nightly medians drift: about −5 to −10 arcsec in both axes in June and July, −13 to
  −18 arcsec from late October on (no nights in August and September).
- Against azimuth: the cross-elevation error is most negative at azimuth 0 to 120 deg
  (about −15 to −20 arcsec) and near −5 arcsec at 150 to 200 deg; the elevation error is
  near 0 at azimuth 50 to 180 deg and −10 to −20 arcsec at 200 to 360 deg. Both look like
  azimuth-axis tilt terms (AN, AW) that have moved since the 2026-02-17 fit.
- |ΔRot| grows toward negative rotator angle, to about 140 arcsec at −75 deg and low
  elevation, and is about 10 to 20 arcsec at positive rotator angle.
- The maps mix epochs: the sky and rotator coverage differ between June to July and
  October to December, so part of a pattern can be the drift.

![Pointing error vs elevation and azimuth](figures/el_az_maps.png)

### 2026-12-17 — epochs, sign test, TPOINT fits, signed rotation

The value-added `pointing` group now covers 326 nights, 20250415 to 20261216 (snapshot
`20261217b`). Run `20261217_epoch_report` (`code/epoch_report.py`, PDF `pointing_epochs.pdf`,
13 pages); fits in run `20261217_tpoint_fit` (`code/tpoint_fit.py`).

Epochs: A1 20260217–20260418 (the model in force, no MTAOS collimation offset); A2
20260420–20260520 (as A1, after the 2026-04-19 S-matrix normalization change); B
20260601–20260714 and C 20261026–20261217 (offset on, signs fixed). Before 2026-02-17 the
nightly medians swing by up to about 100 arcsec (earlier models and LUTs).

**Sign test.** In A2 the elevation error falls to about −80 arcsec: nothing corrected the
Trim's pointing. Against the collimation offset MTAOS would have sent for each visit's Trim
(deployed matrix), Huber slopes are +0.79 ± 0.01 for r_xel on ca and −0.92 ± 0.003 for
r_el on ce (predicted +1 and −1, dimensionless; Pearson r +0.31 and −0.64, Spearman rho
+0.45 and −0.66, n = 11,434). So the residual's sign, the collOffset-to-term relation and
the MTAOS matrix agree on sky. The 2026-06-11 3-hour IA/IE model window is consistent in
sign (elevation error +82 arcsec inside, −3 just after) but not in size (predicted +41);
it has only 6 exposures.

![Sign test](figures/sign_test.png)

**TPOINT fits** (term changes that zero the error; joint Huber fit; statistical errors):

| term [arcsec] | loaded | Δ A1 | Δ A2 | Δ B | Δ C |
|---|---|---|---|---|---|
| IA | −4.62 | +17.71 ± 0.54 | −4.71 ± 6.89 | −0.91 ± 0.56 | −4.98 ± 0.60 |
| CA | +41.26 | −35.26 ± 0.90 | +7.37 ± 11.84 | −13.15 ± 0.95 | −15.22 ± 1.01 |
| NPAE | 0 | +29.10 ± 0.76 | −23.76 ± 10.04 | +6.31 ± 0.80 | +4.30 ± 0.86 |
| AN | +2.40 | −0.37 ± 0.02 | −0.85 ± 0.28 | −0.70 ± 0.03 | −0.90 ± 0.03 |
| AW | +31.13 | −6.63 ± 0.02 | −6.55 ± 0.28 | −6.72 ± 0.03 | −4.25 ± 0.03 |
| IE | −171.13 | +0.63 ± 0.06 | +55.84 ± 0.88 | −0.37 ± 0.08 | +8.97 ± 0.09 |
| TF | −46.13 | −0.31 ± 0.12 | −13.52 ± 1.85 | −10.47 ± 0.14 | −10.28 ± 0.16 |

nMAD before → after [arcsec], cross-elevation / elevation: A1 6.3 → 3.1 / 4.9 → 3.1;
A2 21.2 → 20.3 / 24.6 → 22.9; B 5.4 → 3.3 / 6.2 → 2.3; C 4.7 → 3.0 / 4.3 → 2.6. Adding
rotator shapes (cos R, sin R, cos 2R, sin 2R per axis) brings cross-elevation to 2.1 (B) and
2.2 (C).

- CA, IA and NPAE are degenerate over E = 20–85 deg: A1's large values nearly cancel at
  typical elevations. AN and AW are well determined; AW is about 6 arcsec too large in A1,
  A2 and B and 4 in C, the azimuth pattern in the maps.
- TF: about −10.4 arcsec in B and C, not in A1. The 2026-02-17 fit absorbed the then
  uncorrected Trim pointing in TF; with the collimation offset it double-counts. The v24
  LUT moves that pointing back into the model (`astrometry/lut_v24_pointing`: ΔTF +12.0),
  so after v24 TF should return near its loaded value. Two separate fits; not yet checked
  on v24 data.
- C against B: IE +9.0 vs −0.4, CA −15.2 vs −13.2 arcsec; the constants moved across the
  shutdown.

![Elevation error vs azimuth by epoch](figures/el_error_az_epochs.png)

**Signed rotation** (`code/signed_rotation.py`, run `20261217_signed_rotation`, batch):
RubinTV's offsets recomputed from each `visit_summary` (raw WCS from `createInitialSkyWcs`,
flipX False, on R22_S11). On 20261215 it reproduces RubinTV's ΔRA and ΔDec within 0.03
arcsec (16th–84th percentile). Visit summaries exist only from 20261029 (embargo retention;
none in `/repo/main`), so 9,666 exposures, all in C. Median signed ΔRot −8.1 arcsec; about
−100 arcsec at rotator −80 to −60 deg (largest at low elevation), 0 to +20 arcsec for
|R| < 30 deg, about −30 arcsec at +60 to +80 deg.

Batch: the first signed-rotation jobs died on a `run.json` race (parallel `study_run`) and a
missing-collection error; fixed (`--out`, collection fallback) and resubmitted.

### 2026-12-17 — epoch C before and after; drift over time

`pointing_epochs.pdf` rebuilt (run `20261217_epoch_report`, 19 pages;
`code/epoch_c_and_trends.py`).

**Epoch C before and after** (9,666 exposures with signed ΔRot), median and nMAD [arcsec]:
cross-elevation −14.5, 4.6 → +0.0, 3.1 (TPOINT fit); elevation −15.2, 4.1 → +0.1, 2.5;
signed ΔRot −8.1, 33.2 → −0.0, 14.3 after a rotator fit, (1, cos R, sin R, cos 2R, sin 2R)
× (1, cos E), which is not a TPOINT term. Maps against (El, Az) and (El, Rot) and
histograms are in the PDF.

**Drift.** The error is split into an optics part, the Trim's pointing (20 arcsec/mm ×
Mᵀ·Trim; corrected by MTAOS in B and C, not in A1), and a mount-and-model part, the error
with the optics part corrected in every epoch. Nightly medians over A1, B and C (104
nights), Huber slopes [arcsec per 100 days]:

| quantity | slope | Pearson r | Spearman rho |
|---|---|---|---|
| cross-elevation, as measured | −4.10 ± 0.31 | −0.81 | −0.82 |
| elevation, as measured | −5.15 ± 0.28 | −0.87 | −0.81 |
| cross-elevation, mount part | −3.52 ± 0.26 | −0.80 | −0.80 |
| elevation, mount part | −3.79 ± 0.33 | −0.74 | −0.61 |

- Within each epoch the mount-part cross-elevation slope is −3.11 ± 2.70 (A1),
  −5.32 ± 3.32 (B), −3.08 ± 3.00 (C): consistent with a steady drift. Elevation gives
  +3.49 ± 3.28, −7.18 ± 4.90, +3.91 ± 2.94: steps between epochs, not a steady drift.
- Per-night TPOINT fits of the mount part (NPAE fixed at 0, nights with ≥ 150 exposures,
  94 nights) put the drift in the constants: ΔCA −3.93 ± 0.37 and ΔIE +4.21 ± 0.32 arcsec
  per 100 days; ΔAW +0.65 ± 0.14, ΔIA, ΔAN and ΔTF consistent with no trend.
- Not temperature: nightly mount-part error against TMA truss temperature, Pearson r +0.08
  (cross-elevation) and −0.03 (elevation), n = 103 nights.
- The optics part's elevation "slope" (−28.0 ± 1.3 arcsec per 100 days) is the step at the
  2026-04-19 normalization change, not a trend.
- So a slow drift in CA (cross-elevation), steady within epochs, fits a mount settling;
  IE moves in steps across the shutdowns. Three epochs with gaps cannot separate a drift
  from steps cleanly.

![Pointing error vs date](figures/trend_vs_date.png)

### 2026-12-18 — TPOINT plus TCSpk rotator terms, epoch C with the v24 LUT

Rubin's TCSpk (lsst-ts/tcspk_source_lsst_161203, PR #1, 2025-12-04; clone in
`/sdf/group/rubin/u/roodman/LSST/packages/`) adds R, the rotator angle (auxiliary reading 1,
the MTPtg rotator demand), as an input to polynomial (P) and harmonic (H) terms. **Bug:**
`ptermg.c` converts R with `DPI2/180` (π/2 = 1.5708 rad over 180), so R is half the angle in
radians. The fit keeps the bug, as the deployed code would: PSR1 is per half-radian, and
HSSR2 is sin(rotator angle). TCSpk applies S like CA, E like IE and Z like TF
(`pterms.c`, `ptappl.c`), giving r_xel += c f for S terms and r_el += c f for Z terms.

`code/rotator_terms_fit.py`, run
[20261218_rotator_terms_fit](output/20261218_rotator_terms_fit/): epoch C exposures inside
the v24 grid (12,790 of 12,915), error after v24 = r_C + (ca_v24, −ce_v24), joint Huber fit.
nMAD after the fit [arcsec]:

| term set | epoch C cross-el | epoch C el | C + v24 cross-el | C + v24 el |
|---|---|---|---|---|
| TPOINT only | 3.0 | 2.6 | 23.7 | 6.9 |
| + PSR1, PSR2, PZR1, PZR2 | 3.0 | 2.9 | 2.8 | 2.9 |
| + PSR3, PZR3 | 2.2 | 2.7 | 2.8 | 2.7 |
| + harmonics in R, 1 and 2 cycles | 2.2 | 2.4 | 2.7 | 2.6 |

Four polynomial R terms take up the v24 change. The harmonic sets trade CA and IE against
the cos R terms (the rotator spans only ±90 deg; ΔIE −40 arcsec), so the polynomial set is
the one to use. Its model, 2026-02-17 values plus the fitted change [arcsec]: IA +5.40,
CA +24.54, NPAE +1.71, AN +1.14, AW +26.80, IE −157.83, TF −45.06, PSR1 −61.62 ± 0.08,
PSR2 +4.84 ± 0.25, PZR1 −0.74 ± 0.08, PZR2 +65.91 ± 0.25. PSR1 is −0.54 arcsec per deg
of rotator, the cross-elevation rotator slope Batoid gives for v24 (lut_v24_pointing,
about −0.55 arcsec/deg). With the bug fixed, PSR1 and PZR1 halve and PSR2 and PZR2
quarter.

Checked against TCSpk itself: `code/tcspk_check/run_check.py` compiles the pointing-model
sources with `pmodel_check.c` (tcsIntpm, then tcsPup's term loop) and evaluates one-term
models at 16 (Az, El, Rot) points. All 23 terms used land in the expected summary-model
slot (S in CA, E in IE, Z with TF) with the expected basis function, half-angle R
included, to 5e-7 arcsec per arcsec of coefficient. The proposed model,
`model_epochC_v24_polyR.mod` in the run directory, loads through tcsIntpm. Not checked:
the IE versus TF sign inside tcsPmt, which needs SLALIB; the fit uses the TPOINT
definitions (ΔE = +IE, ΔZD = +TF sin ZD).

### 2026-12-18 — epoch C TPOINT report and standalone notebook

`code/epoch_c_tpoint_report.py`, run
[20261218_epoch_c_tpoint](output/20261218_epoch_c_tpoint/): `epoch_c_tpoint.pdf` (12 pages)
for the pointing-model team, with the per-exposure table it is made from,
`epoch_c_pointing.parquet` (`code/epoch_c_data.py`: 11,434 A2 and 12,915 C exposures, the
Trim, the MTAOS offsets, the v24 change; the MTAOS matrix, v24 grid and loaded model in the
file metadata), and the two model files. Pages: method; term tables; model files; sign
test (slopes +0.79 and −0.92); epoch C before and after the refit, maps against azimuth
and rotator angle and histograms; the v24 change next to the applied MTAOS offset; epoch
C + v24 before, after TPOINT only and after TPOINT + R terms. ΔRot is left out: our
rotator fit of it is not a TPOINT term. Both model files load through tcsIntpm.

Proposed models [arcsec]:

| model | IA | CA | NPAE | AN | AW | IE | TF | PSR1 | PSR2 | PZR1 | PZR2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| epoch C refit, current LUT | −9.60 | +26.04 | +4.30 | +1.50 | +26.87 | −162.15 | −56.42 | | | | |
| epoch C + v24, R terms | +5.40 | +24.54 | +1.71 | +1.14 | +26.80 | −157.83 | −45.06 | −61.62 | +4.84 | −0.74 | +65.91 |

`notebooks/epoch_c_tpoint_check_v1.ipynb` reproduces the sign test, both fits, the maps
and histograms from the parquet alone (numpy, pandas, pyarrow, scipy, statsmodels,
matplotlib; no rubin-work code); its term values match the report to 0.0000 arcsec. The
value-added database has no Trim for 2026-12-13 to 12-16 (1,435 C exposures), which only
blanks their MTAOS offset columns.
