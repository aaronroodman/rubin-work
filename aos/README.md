# AOS

Analysis and Development for the Rubin Observatory Active Optics System (AOS). This
directory contains multiple studies of AOS engineering data and development of
calibrations and methods for AOS operation. These include the construction of the
Measured Intrinsic Wavefront (MIW) from Full Array Mode (FAM) data, study of
correlations between Double Zernike (DZ), v-modes and Rubin telemetry, analysis of
bounce test data for Look-Up-Tables (LUT), and comparisons between FAM and Corner
Wavefront Sensor (CWFS) data.

## Processing

Every study draws on a common set of tables built from the Full Array Mode (FAM)
observations, in date-range **chunks** keyed by a `param_set` — a Butler collection paired
with a processing variant. Because the studies all consume these tables and none of them
owns the code that makes them, the processing is described here rather than as a study of
its own.

### The code lives in an external package

The build steps run from **`ts_intrinsic_wavefront`** (`lsst.ts.intrinsic.wavefront`), a
separate LSST-TS repository, not from `aos/code/`. The Snakefile locates it through the
environment:

```python
_WF_DIR = os.environ["TS_INTRINSIC_WAVEFRONT_DIR"]
WF_BIN  = f"{_WF_DIR}/bin"            # scons-built shims of bin.src/
WF_LIB  = f"{_WF_DIR}/python/lsst/ts/intrinsic/wavefront"
```

So a fix to build, fit or split *logic* usually belongs in that package. After editing it,
`scons` must be re-run: it generates the gitignored `version.py` and the `bin/` shims.

### The chain

| rule | script | produces |
|---|---|---|
| `mktable` | `{WF_BIN}/run_mktable.py` | `output/fam_processing/<P>/chunks/<dmin>_<dmax>/{donuts,visits}.parquet` |
| `fit` | `{WF_BIN}/run_dz_fit.py` | `chunks/<dmin>_<dmax>/fits.parquet` |
| `combine_donuts` / `combine_fits` / `combine_visits` | `{WF_BIN}/combine_parquets.py` | `output/fam_processing/<P>/{donuts,fits,visits}.parquet` |

`mktable` queries the Butler for donut Zernikes per visit and **fetches the telemetry in
the same step** — it takes `--no-thermal`, `--temp-time-window` and `--consdb-url`, and
passes `include_thermal` down to `intrinsics_lib.run_mktable`. It is the expensive step and
is *deliberately* not re-triggered by code edits; see the Snakefile comments.

`combine_parquets.py` unifies chunk schemas as their intersection, so a 0-row sentinel
chunk would silently drop columns. It now skips empty inputs instead.

### Telemetry

Per-visit telescope state comes from the Engineering Facility Database (EFD) and the
Consolidated Database (ConsDB): air and structural temperatures, wind and airflow,
commanded degrees of freedom (DOF), and hexapod and mirror look-up-table (LUT) values.

`mktable` merges the thermal columns as it builds a chunk.
`rubinwork.products.fam_tables.builders.run_attach_telemetry` attaches the full set in one pass, reading
ConsDB where it carries a quantity for Full Array Mode (FAM) exposures and the EFD
otherwise:

| group | columns | source |
|---|---|---|
| thermal | ESS air temperatures, their differences, TMA truss | ConsDB |
| gradients | M1M3 spatial temperature gradients | EFD |
| wind | inside and outside wind speed and direction, sonic temperature | ConsDB |
| camera | 24 camera-body, housing, lens and shutter temperatures | EFD |
| lut | M1M3 elevation and M2 gravity axial forces | ConsDB |
| hexlut | the camera and M2 hexapod look-up-table baseline | EFD |
| trim | the 50 accumulated DOF offsets | EFD |
| tweak | the per-iteration DOF correction, differenced from Trim | derived |

Each chunk gets a `telemetry.parquet` holding every fetched column; `--merge` joins it
into the per-chunk and combined `visits.parquet`.

The optical-state helpers are the library `rubinwork.aos_state`. The telemetry fetchers
are shared across topics and live in `rubinwork/common/` —
[`dof_telemetry.py`](../rubinwork/common/dof_telemetry.py) for Trim and the LUT,
[`consdb_efd.py`](../rubinwork/common/consdb_efd.py) for the bulk ConsDB path, and
[`visit_telemetry.py`](../rubinwork/common/visit_telemetry.py) for wind and camera-body
temperatures. EFD and ConsDB clients come from
[`../common/telemetry_clients.py`](../common/telemetry_clients.py).

[`docs/telemetry.md`](docs/telemetry.md) inventories every quantity with its ConsDB or
EFD name, measured coverage on FAM exposures, and units. Trim and the hexapod LUT are read
from the EFD by time — the ConsDB copy of Trim is absent on FAM exposures, and its hexapod
LUT reaches only a few percent — while the mirror LUT comes from ConsDB;
[`docs/status/dof_telemetry_availability.md`](docs/status/dof_telemetry_availability.md)
holds that measurement.

### Reviewing the processed chunks

The [`fam_processing`](../rubinwork/products/fam_tables/qa/fam_processing.md) study holds the tools for checking a
chunk before and after it is built — pre-flight surveys, Butler provenance consistency,
coverage maps, and an all-chunks status roll-up.

### Terminology — do not interchange

`optical_state`, **Tweak** and **Trim** are different quantities:
`optical_state` is recovered from the measured wavefront, `Tweak = PID(optical_state)` is
the per-iteration correction, and `Trim` is the accumulated offset the EFD reports as
`aggregatedDoF0..49`. See `../notes/claude-memory/aos-dof-terminology.md`. The 22-DOF
reduced set has **specific indices** and is not the first 22 — use `aos_state.DOF22`.

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [aos_byvisit](aos_byvisit/study.md) | answered | 2026-12-04 | Reproduced. The Tweak in effect during 20261108 seq 468 came from seq 466, which had Zernikes on only two corners (199, 203); MTAOS logged 4/4 measurements, because ts_mtaos counts non-empty tables and never checks for NaN Zernikes; its "fewer than 3" skip is only a log message, and the 2-corner solve gave camera dx -1380 um and dz -1153 um of state. With kp = 0.3 and ki = kd = 0 (dimensionless gains) the Tweak is kp times the unclipped error (camera dx -414 um); the +-100/+-500 um clip acts only on the unused integral term. The summit ts_ofc v4.8.1 and config v13 reproduce the logged PID error to 8.0e-4 relative for the seq 466 step (dimensionless; max abs difference over max abs logged). |
| [astro_state](astro_state/study.md) | active | 2026-12-25 | Do measured image-position terms (ΔZ2, ΔZ3) added to the Zernike deviations constrain the physical hexapod and mirror DOF better than the wavefront alone, so that the optical state and the astrometric pointing can be corrected together? |
| [bending_mode_test](bending_mode_test/study.md) | parked | 2026-09-18 | In the bending-mode test blocks T377-T380, which hexapod LUT and Trim values were commanded at each corner-sensor exposure? |
| [blitz_vs_danish12](blitz_vs_danish12/study.md) | done | 2026-09-22 | Same convention; the DZ offsets Z7 +0.1388 and Z6 -0.1116 um of wavefront (mean offsets) come from unpairing, not from the code version. |
| [bounce](bounce/study.md) | answered | 2026-12-19 | Yes in trend for camera dx, rx, ry and M2 dz + camera dz; camera dy not yet measured. Elevation bounce 30 against 70 deg (d14s, 22/12): Cam_dx −379 ± 42 µm. Rotator bounce (T724, cam_5_5): Cam_dx −1,206 ± 58 to +1,054 ± 20 µm from −60 to +60 deg; from the corner sensors 1.24–1.31 times larger, matching the rotator pairs. |
| [closed_loop](closed_loop/study.md) | parked | 2026-12-22 | What delivered PSF does AOS closed-loop control give over a FAM visit sequence, given the corner-sensor recovery and a proportional controller? |
| [correlations](correlations/study.md) | parked | 2026-09-23 | What do the residual Double Zernike coefficients left after the MIW is subtracted correlate with: each other, the OFC v-modes, or telescope telemetry? |
| [cwfs](cwfs/study.md) | active | 2026-12-06 | Danish 1.3 blitz unpaired agrees well (median Pearson r 0.69-0.86 per corner sensor, dimensionless), against 0.26-0.42 for Danish 1.2 refitWcs. Z11 and Z14 still carry equal and opposite intra/extra offsets (Z14 about +0.26 um SW0, -0.26 um SW1); that split belongs to aos/intra_extra. |
| [cwfs_blur_intra_extra](cwfs_blur_intra_extra/study.md) | done | 2026-12-22 | Thermal telemetry drives the intra - extra blur difference: a 3-quantity Huber fit led by camera body - M1M3 air cuts the held-out nMAD from 0.196 to 0.0875 arcsec, and boosted trees reach 0.0759 arcsec. The 2026-04-06 cover drop of 0.126 arcsec is explained by the telemetry. |
| [cwfs_covariance](cwfs_covariance/study.md) | active | 2026-12-23 | 'Per-triplet CWFS noise-plus-jitter, d2, median over corners, CCS (d14s): Z5 0.114, Z6 0.107, Z4 0.051, Z7 0.040, Z11 0.010 µm of wavefront; dense d13 is 1.4-1.7 times that for Z5-Z10, Z14, Z15. CWFS-FAM and second differences agree (sigma_cf / sqrt(sigma_d2^2 + sigma_d2_fam^2) = 0.9-1.1) except Z4 (1.8). 0.4-0.7 of each Z_j's variance (power) is common to the four corners. AIDonut (paired, dense) has 0.75 times the Danish 1.3 d2 noise (√var, dimensionless) but recovers only 0.88 of the FAM-measured wavefront change (median over terms; Danish 1.3 1.01; trefoil Z9, Z10 and Z18 0.72-0.76), so its offset from the FAM tracks the wavefront.' |
| [cwfs_lut](cwfs_lut/study.md) | active | 2026-10-12 | One term dominates: M2 hexapod dx against rotator angle, +20.39 um/deg (Pearson r = +0.718, Spearman rho = +0.759, n = 96,278 visits). Agreement with the bounce tests is cosine +0.829 (dimensionless) on the six hexapod translations. |
| [dlut_direct](dlut_direct/study.md) | answered | 2026-12-17 | In Camera 5/5, the binned per-visit ΔLUT matches the v23post-cells ΔLUT to 0.155 arcsec median AOS FWHM, one free constant per DOF (direct alone 0.278); in 22/12, 0.218 against 0.692, with the rotator dependence on M2 dx. Thermal correction takes focus scatter from about 310 to 45 µm. |
| [dlut_fit_method](dlut_fit_method/study.md) | answered | 2026-12-18 | Adopted the polynomial fit to binned cell slopes, cells of 140 pairs or fewer filled by extrapolation (visit_pairs_lut v23post-cells-extrap140): median AOS FWHM left 0.041 arcsec (elevation pairs) and 0.119 (rotator pairs). |
| [dzfit](dzfit/study.md) | done | 2026-09-22 | Yes: the recomputed residual nMAD matches the stored Huber scale, Pearson r = +0.999665 and median ratio 0.9974 (both dimensionless), n = 1050 visits. |
| [elevation_pairs](elevation_pairs/study.md) | answered | 2026-12-18 | With DOF correction required = R(Dev) + Π(Trim + ΔLUT), the v23 pair chain 70 → 30 deg gives Cam_dx −503 ± 23 against −379 ± 41 µm (bounce), M2_dy +69 ± 4 against +80 ± 9 µm, Cam_dy +152 ± 20 against +268 ± 50 µm; 66–69 of 79 bounce points above 3 sigma share the sign. v23pre/v23post Cam_dy differ (+270 ± 31 against +68 ± 21 µm). Input of visit_pairs_lut (LUT v24). |
| [fam_covariance](fam_covariance/study.md) | active | 2026-12-03 | Is the per-FAM-triplet DZ noise-plus-jitter covariance from intra-minus-extra fits consistent with the one from second differences of consecutive triplets, for the d14s T614 sample? |
| [fam_dz_sparse_vs_dense](fam_dz_sparse_vs_dense/study.md) | active | 2026-11-17 | Do the per-visit FAM double-Zernike coefficients DZ(k,j) from the Danish 1.3 sparse fit (d13-sparse) agree with the Danish 1.3 dense fit (danish_1_3) on the same visits, for every (k,j) both fit? |
| [giant_donut_pupil](giant_donut_pupil/study.md) | active | 2026-11-22 | v4_speed (Josh Meyers' Batoid model and danish mask, pairs review 2026-11-22) fits the giant donuts as well as v4.02s and no better (fit c chi2/dof median ratio 0.9997-1.0008, dimensionless). Every pupil-edge result of the v4.02 pairs review holds, to 0.3 pixels on M1Baffle1, M3 outer and M1 inner and 0.6 pixels on M2 inner and CameraBody: the donut is thinner than the model at both edges on every pair; the CameraBody inner-edge miss follows the camera dy decenter; the spider translation (dy −0.6 to −2.0 pixels) and the wide vane shadows (61-120 mm) are unchanged; the outer-band chi2/dof excess (5.9 at 1.68-1.725 deg against 3.0 below 0.8 deg) remains. v4.02 also fits better than v1000 (median residual RMS ratio 0.94, dimensionless). |
| [hexapod_lut_check](hexapod_lut_check/study.md) | answered | 2026-12-15 | Yes: on 77,208 v23 science visits our evaluation matches the applied LUT (Camera exact on 99.8%, M2 nMAD ≤ 0.15 µm) and ts_mthexapod Compensation exactly; at ConsDB inputs the difference has nMAD ≤ 2.5 µm and ≤ 3.6e-5 deg. |
| [infra](infra/study.md) | dropped | 2026-10-10 | Dropped: tooling, not a study. The scripts moved to rubinwork/common/scripts/. |
| [intra_extra](intra_extra/study.md) | active | 2026-10-23 | Not a static pupil or model mismatch: the blur difference (median +0.3440 arcsec, n 873 FAM triplets) tracks camera-body minus M1M3 air temperature (Spearman rho -0.7828), v1000 cuts the giant-donut Z11 split from 0.81 to 0.37 um of wavefront, and diffraction gives about one third of it. A phase that flips sign with focus (a thermal strip or a turned-down M1 edge) is the open candidate. |
| [joint_recovery_sim](joint_recovery_sim/study.md) | answered | 2026-12-24 | 22/12 does not identify single hexapod decenter or tilt steps (500 µm M2 dx recovered as 0.43 of itself, 5.9 of 11.3 arcsec pointing left); 22/14 with pointing recovers every hexapod step exactly (wavefront left at most 0.3 percent), at 1-sigma noise of about 118 µm in M2 dx, dy and 37 µm in camera dx, dy (OGK covariance, sigma_B 0.1 arcsec). |
| [lut](lut/study.md) | dropped | 2026-10-13 | Dropped as a study: the LUT is the dof_lut product. The open question, plain against post-MIW input, stays with the product; the switch to post-MIW did not make the recovered DOF plausible. |
| [m1m3_forces](m1m3_forces/study.md) | active | 2026-12-15 | No robust effect of the high-moment state: high sessions differ from gradient-matched normal neighbours in 0 of 52 open-loop quantities at p < 0.01 (16 pairs), and are not worse in coadd-minus-MIW residual (4 of 5 lower). Within a session, lateral balance force fx and IMS rz move field-constant coma: open loop (deviation - Trim) Z7 changes 0.024-0.037 um per typical swing, about 15 % of its in-session spread, through M2 rx, camera ry and v5. FAM DZ shows nothing; a balance fz focus term does not survive the truss-temperature control. Between raise sessions, IMS x, y, z track temperature (per-visit Spearman rho -0.82 to -0.94 with truss and M1M3 air) and so follow open-loop focus (session rho +0.85 to +0.93); temperatures predict that focus better (held-out session nMAD 0.67 against 1.52 um of Z4) and IMS adds nothing to them. |
| [map_state_recovery](map_state_recovery/study.md) | parked | 2026-12-18 | Partly: MAP at c = 0.5 gives good states (0.051 of DoF values out of range, 4 of 40 bending DoF bimodal against RBR's 35) but a worse MIW (9-bin Z4 scatter 0.153 against RBR's 0.056 um), because a slow night-level signal lands in the bins. Parked while Aaron weighs the options. |
| [mirror_edge_rolloff](mirror_edge_rolloff/study.md) | active | 2026-11-19 | What M1 inner-edge roll-off (depth A, e-folding width w) and M3 outer-edge turn-up do the giant-donut rim profiles require, compared with the mirror-lab figure maps? |
| [miw_compare_rbr](miw_compare_rbr/study.md) | active | 2026-12-19 | On Danish 1.3, RBR cuts the fraction of (visit, DOF) pairs out of range from 0.4625 to 0.0800 (dimensionless) but grows the MIW RMS from 0.2594 to 0.3148 um of wavefront. |
| [miw_hull](miw_hull/study.md) | answered | 2026-10-14 | No MIW value inside the 1.725 deg of field angle selection limit depends on a continued ring — the builder continues exactly ONE ring, at r = 1.7500 deg, the last fitted ring is r = 1.7286 deg, and 0 of the 3,833 map cells at r <= 1.725 deg lie outside it by either consumer route. Whether that one rim ring carries signal or artifact was NOT pursued: no consumer inside 1.725 deg depends on it, and both builds continue the same ring so analysis 3's two-build contrast is empty. |
| [miw_origin](miw_origin/study.md) | parked | 2026-12-25 | Retrieval bias leads: the per-visit L test gives leave-night-out CV R2 = +0.408 (dimensionless) against a null of +0.014, n = 1126 visits. No physically plausible static figure explains more than about 0.11 of the MIW (dimensionless, explained variance), and 83 % of MIW power sits at focal orders above the k <= 6 the fit uses. |
| [miw_smatrix_consistency](miw_smatrix_consistency/study.md) | answered | 2026-12-09 | Yes for sparse_no22: on the pair-cut fam_tables, sparse 50/34 is the most consistent MIW over the nine bins (Z8 scatter 0.019 um against 0.068 um for dense21) and the closest to Batoid on Z5-Z8 (Z5 0.045 um RMS); dense21 is no better than v13, and 50/50 RBR bounds the DoF but doubles Z5 against Batoid. |
| [miw_version_comparisons](miw_version_comparisons/study.md) | done | 2026-10-27 | Danish 1.2 and 1.3 builds agree in Z5-Z8 to about 9 % of amplitude RMS. v1000 moves the MIW by 0.1027 of amplitude (dimensionless, difference RMS over build-A RMS) with no pupil-rim signature. |
| [ogk_covariance](ogk_covariance/study.md) | active | 2026-12-09 | OGK, run for 5 passes, gives a positive-definite, robust covariance whose shape is calibrated: whitened T614 samples have a white spectrum. Its amplitude is not fixed: the per-night noise power varies about 4x (10th-90th pct), so a fit must scale it from its own residuals, per night or per ladder. |
| [processing_compare](processing_compare/study.md) | dropped | 2026-10-12 | Dropped as a study: it is a regression harness. compare_donuts.py became the library rubinwork.compare_donuts; the TARTS notebook belongs to todo item 1. |
| [psf_fp_maps](psf_fp_maps/study.md) | parked | 2026-09-20 | What focal-plane PSF FWHM, ellipticity and shape does a given optical wavefront deliver, measured the way the survey measures them? |
| [rbr_dof_bimodality](rbr_dof_bimodality/study.md) | active | 2026-12-19 | The two values are made by the RBR barrier, not by two optical states: each weakly constrained bending DoF is pushed to about +-0.5 of its range, its sign set by the data; pure-noise input gives the same peaks (35 of 40 bending DoF), p = 1 removes them (4 of 40), and solving RBR exactly with the corrected IRLS weight keeps them (30 of 40). |
| [rotator_pairs](rotator_pairs/study.md) | answered | 2026-12-18 | Yes in sign; in size once the bounce is recovered from the same corner sensors. v23 cam_5_5 pairs (88,793) give Cam_dx −2,111 ± 79 µm at −60 deg against −1,206 ± 58 (FAM bounce) and about −1,750 (CWFS bounce). The Cam_dx elevation slope rises from +2 to +25 µm/deg across rotator angle; a harmonic elevation × rotator model fits both pair kinds. |
| [slew_iq](slew_iq/study.md) | answered | 2026-12-18 | Median AOS FWHM of the LUT error per slew 0.012 arcsec (v23post), 90th percentile 0.035, 2% above 0.1; about 0.005 arcsec per deg of sqrt(ΔEl² + ΔRot²); delivered-FWHM cost median 0.0001 arcsec. Beyond prediction and time-matched noise, a fudge factor of 0.0056 arcsec/deg × \|ΔEl\| describes elevation pairs; one linear in elevation fits worse. |
| [unpaired_intra_vs_extra](unpaired_intra_vs_extra/study.md) | active | 2026-10-23 | Yes to both, with a split. Z14 carries the largest difference (-0.5221 um of wavefront, 8.6x its own two-side mean) but only Z11 tracks the blur difference within a night and only Z11 responds to the pupil model. Z4 is the surprise: a modest median difference with the second-largest robust scatter over visit pairs (0.1710 um of wavefront), 25.3 per cent of which the thermal model removes. |
| [v4speed_cwfs_visit_bias](v4speed_cwfs_visit_bias/study.md) | answered | 2026-11-23 | With perfect alignment, shot noise and a 3% elliptical von Karman kernel leave the CWFS corner (extra+intra) mean within 0.011 um of the intrinsic, and noise adds no bias. A fixed intra - extra blur difference breaks the cancellation: at the measured Danish difference (0.35 arcsec fitted, blur50) the corner Z5 bias is +-0.030-0.034 um (RMS 0.032 um), anticorrelated with Z13 (slope -0.24, dimensionless), alternating sign by corner so the 4-corner mean stays at +0.002 um; Z14 shifts -0.008 um on every corner. Modelling the spider halves it. |
| [v4speed_danish_closure](v4speed_danish_closure/study.md) | active | 2026-11-22 | When the donuts, the reference wavefront and the obscuration file all come from the v4_speed model, how well do Danish fits match the donuts, and how far are the fitted Zernikes from the Batoid wavefront, by defocus configuration, side and field position? |
| [v4speed_dof_fits](v4speed_dof_fits/study.md) | active | 2026-11-22 | At +2 sparse_fit steps (about 0.34 µm of expected Zernike deviation) sparse fits recover rigid body to 0.01-0.08 µm but only 27% of M1M3 B6 and B7 (error 0.25 µm, FAM), from leakage of unfitted terms (Z12, Z13, Z16); dense production fits recover the change to 0.007-0.03 µm except B6, B7 (0.12 µm), on top of a constant 0.2-0.8 µm no-spider bias. |
| [v4speed_mask_vs_batoid](v4speed_mask_vs_batoid/study.md) | answered | 2026-11-21 | With the v4_speed obscuration file (spider_angle 0 deg) Danish at the batoid TA wavefront misplaces a median 0.20% of the flux on FAM, 0.22-0.24% on CWFS and 0.15% on giant donuts, at most 0.27% within 1.725 deg; the giant residual is the +-4 mm M2 and camera shift (edges off 3-8 mm on the stop plane, sign reversing with side). Pass 1 used ts_wep's shipped mask by mistake. |
| [v4speed_spiderbias](v4speed_spiderbias/study.md) | answered | 2026-11-23 | Omitting the spider (production) biases each side but the bias is odd in defocus: CWFS per CCD Z5 +-0.13-0.15 um and Z14 +-0.16 um, sign flipping with side, corner extra/intra mean <= 0.010 um; FAM even part <= 0.006 um RMS. Giant donuts keep an even Z6 part, 0.088 um RMS. |
| [wavefront_outliers](wavefront_outliers/study.md) | parked | 2026-09-22 | A robust z-score above 20 (dimensionless) against the per-CCD median flags 1.535e-02 of donuts on danish_1_3_test; which threshold to adopt, and whether it belongs in the fam_tables build, is a product decision. |
| [wfs_mimic](wfs_mimic/study.md) | parked | 2026-09-20 | A covariance product only (84 by 84 cross-corner, 21 by 21 single-corner); no conclusion of its own. |

<!-- END generated -->

Several studies project onto the Optical Feedback Control (OFC) sensitivity matrix; its
singular value decomposition and v-mode structure are the `vmode` study in `smatrix`
([`../smatrix/vmode/vmode.md`](../smatrix/vmode/vmode.md)). The focus prediction from
thermal telemetry is the `thermal_focus` topic. The MIW build is the `miw` product; its
write-up is [`docs/studies/miw.md`](docs/studies/miw.md). The FAM chunk QA is with the
`fam_tables` product
([`../rubinwork/products/fam_tables/qa/fam_processing.md`](../rubinwork/products/fam_tables/qa/fam_processing.md)).

## Pipeline

A Snakemake pipeline builds the donut tables, the Double Zernike fits and the MIW for
each `param_set` — a Butler collection paired with a processing variant. Run it from
this directory:

```bash
cd ~/notebooks/rubin-work/aos
./run_snake.sh                       # detached run; logs to logs/
./run_snake.sh -n                    # dry run: report what is stale
./run_snake.sh --until combine_donuts
```

[`docs/miw_pipeline.md`](docs/miw_pipeline.md) documents every rule, the four
configuration files, the memory throttling, and the `ts_intrinsic_wavefront` package
setup the pipeline requires.

## Data dependencies

- **Butler and ConsDB/EFD, RSP only:** the donut and corner-WFS table builds
  (`mktable`, `wfs_mktable`) and the telemetry attachment.
- **`lsst.ts.ofc`, `lsst.ts.wep`, `$TS_CONFIG_MTTCS_DIR`, batoid height maps:** the MIW
  build and anything projecting onto the OFC sensitivity matrix. These packages are not
  part of `lsst_distrib` and need the AOS/CWFS environment.
- **Parquet only:** the DZ fits, combines, validation plots, aberration pairs and
  processing comparisons need no Butler or AOS packages — they run wherever the tables
  exist.

## Output layout

Study outermost, then one directory naming the data the study was run against. The two
data axes are `param_set` — a Butler collection paired with a processing variant — and
`mi_name`, which MIW build was used; a product depending on both carries the two joined
into a single name:

```
output/
  fam_processing/<P>/               # phase-1 tables, input to every study
    {donuts,fits,visits}.parquet  chunk_status.parquet  visits_check.pdf
    chunks/<dmin>_<dmax>/           # per-chunk tables
  miw/<P>_<M>/                      # the MIW build itself
    intrinsic_split_{maps,decomp,rms}.parquet  intrinsic_split.pdf
    fits.parquet                    # DZ refit against the MIW
    zk_intrinsic.parquet            # per-donut intrinsic, row-aligned to donuts
    study_radialbins.pdf  build/rot_<lo>_<hi>/intrinsic_grid.parquet
  dzfit/<P>/  processing_compare/<P>/  coadd/<P>/{50_34,50_34_v2}/
  correlations/<P>/                 # aberration pairs, truss: no MIW dependence
  correlations/<P>_<M>/             # DZ, thermal and v-mode correlations
  bounce/<P>_<M>/  lut/<P>_<M>/  psf/<P>_<M>/  closed_loop/<P>_<M>/
  wfs_mimic/<P>_<M>/
  wfs_ingest/<P>/<cwfs>/            # CWFS tables, one directory per variant
  wfs_corner_compare/<P>/<cwfs>/    # CWFS against FAM; now the wfs_corner_compare product
  wfs_fam_compare/<P>/
  wfs_dof_compare/<P>_<M>/<cwfs>/   # recovered optical state, needs the MIW
  camera_gravity/                   # static_optics, no data dependence
  archive/                          # superseded param_sets, old layout
```

`<P>` and `<M>` are short directory names — `danish_1_2`, `A_50_34_i_5rot` — set by
`dir_name` in `param_sets.yaml` and `mi_config.yaml`. The long keys stay the identity that
`--param-set`, the value-added database rows and the frozen provenance resolve against; the
short forms appear only in paths. A study directory therefore lists exactly the data sets it
was run against, which is what distinguishes "not run" from "not applicable".

The corner wavefront sensor (CWFS) variant nests one level below the data directory rather
than joining as a third axis, which would make the name unreadable.

`fits.parquet` appears twice by design: the phase-1 per-visit DZ fit under
`fam_processing/`, and the DZ refit referenced to the MIW under `miw/`. They are different
products and the directory is what distinguishes them.

Outputs are gitignored, and symlinked to
`/sdf/group/rubin/u/roodman/LSST/notebooks/rubin-work/aos/output/` on the USDF RSP.
`calibration/` holds frozen, version-controlled calibration products — see
[`calibration/README.md`](calibration/README.md).

## Notebooks

Each notebook is in its study's `notebooks/`.

Closed-loop AOS performance notebooks live in the `nightlyiq/` topic, not here.

## Other docs

Reference docs in `docs/`; transient working state in `docs/status/`. Each carries a
status + last-updated line under its title.

| doc | what it holds |
|---|---|
| [`docs/miw_pipeline.md`](docs/miw_pipeline.md) | Snakemake pipeline reference: every rule, config, output path |
| [`docs/frame_conventions.md`](docs/frame_conventions.md) | the CCS, OCS and DVCS frames, which camera rotator angle to read (`rotTelPos`, not ConsDB alone, never `boresightRotAngle`), and why static optics follow OCS |
| [`docs/telemetry.md`](docs/telemetry.md) | **telemetry inventory** — every quantity, its ConsDB/EFD name, measured coverage on FAM exposures, units, and which source to prefer |
| [`docs/miw_coadd_equations.md`](docs/miw_coadd_equations.md) | MIW notation and the coadd-vs-MIW residual, derived at equation level |
| [`miw_origin/camera_gravity.md`](miw_origin/camera_gravity.md) | whether camera-lens gravitational flexure can produce the MIW astig/coma excess |
| [`docs/ts_wep_zernike_intrinsics.md`](docs/ts_wep_zernike_intrinsics.md) | how ts_wep + Danish compute the off-axis intrinsic; what the `zk_*` columns mean |
| [`docs/double_zernike_convention_validation.md`](docs/double_zernike_convention_validation.md) | validation of the DZ index/normalization conventions, vs GalSim and `ts_ofc` |
| [`miw_origin/miw_investigation_handoff.md`](miw_origin/miw_investigation_handoff.md) | portable state of the MIW investigation, with an explicit list of retracted claims |
| [`docs/status/miw_danish_1_3_proposal.md`](docs/status/miw_danish_1_3_proposal.md) | what the Danish 1.3 MIW build needs, which columns its narrow visits table does and does not carry, and the rotator-bin visit counts against Danish 1.2 |
| [`docs/status/rerun_needed.md`](docs/status/rerun_needed.md) | outputs that predate a code change and need regenerating |
| [`docs/status/corner_recovery_route_comparison.md`](docs/status/corner_recovery_route_comparison.md) | the three routes from measured corner Zernikes to DOF, the measurements between them, and the hybrid that was adopted |
| [`docs/status/code_review_backlog.md`](docs/status/code_review_backlog.md) | the one review backlog: open defects with current anchors, closed items, resolved helpers |
| [`docs/status/code_review_findings.md`](docs/status/code_review_findings.md) | the 2026-06-27 review, superseded by `code_review_backlog.md` |
| [`CLAUDE.md`](CLAUDE.md) | conventions and known pitfalls for this directory: frames, units, and which code lives in the external `ts_intrinsic_wavefront` package |

Related, in sibling topics: [`../smatrix/docs/conventions.md`](../smatrix/docs/conventions.md)
(DZ sensitivity-matrix sign/unit conventions) and
[`miw_origin/miw_astig_coma_investigation.md`](miw_origin/miw_astig_coma_investigation.md).
