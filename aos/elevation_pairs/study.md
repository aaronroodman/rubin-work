---
study: elevation_pairs
topic: aos
status: answered
question: How many same-night science visit pairs change elevation by at least 10 deg with azimuth and camera rotator angle each within 5 deg and the band unchanged, and do they give an elevation LUT sample to compare with the bounce tests?
answer: With DOF correction required = R(Dev) + Π(Trim + ΔLUT), the v23 pair chain 70 → 30 deg gives Cam_dx −503 ± 23 against −379 ± 41 µm (bounce), M2_dy +69 ± 4 against +80 ± 9 µm, Cam_dy +152 ± 20 against +268 ± 50 µm; 66–69 of 79 bounce points above 3 sigma share the sign. v23pre/v23post Cam_dy differ (+270 ± 31 against +68 ± 21 µm). Input of visit_pairs_lut (LUT v24).
uses:
  bounce_aba: d13-batoid-22_12@20261121, d14s-batoid-22_12@20261206, d14s-cwfs-22_12@20261213
  cwfs_science: d13-blitz_rso1071@20261026, d14-sparse_rso1224@20261202
  fitted_smatrix: sparse_with22@20261114
  value_added: v1@snapshots/20261118, v1@snapshots/20261204, v1@snapshots/20261206
started: 2026-10-29
---

# `elevation_pairs`

## Question

How many same-night science visit pairs change elevation by at least 10 deg with azimuth and camera rotator angle each within 5 deg and the band unchanged, and do they give an elevation LUT sample to compare with the bounce tests?

## Current answer

The pair quantity is the DOF correction required beyond the nominal LUT, R(Dev) + Π(Trim + ΔLUT) (`elevation_pairs_equations.md`; stored S = −(true S)). With that, five midpoint bins from 25 to 75 deg and no azimuth cut, the v23 chain from 70 to 30 deg gives Cam_dx −503 ± 23 against −379 ± 41 µm (bounce), M2_dy +69 ± 4 against +80 ± 9 µm and Cam_dy +152 ± 20 against +268 ± 50 µm. 66–69 of 79 (leg, quantity) points with the bounce above 3σ share its sign. Cam_dy differs between v23pre and v23post (+270 ± 31 against +68 ± 21 µm), still unexplained. These pairs, split by epoch, are the input of `visit_pairs_lut` (LUT v24).

Earlier result, deviation − Trim (superseded sign):

On the Danish 1.4 sparse fit (d14s), the elevation pairs and the BLOCK-T720 bounce agree in the camera hexapod. Write-ups: `notes/20261122-aos-elevation-pairs/note.md` (Danish 1.3) and `notes/20261206-aos-bounce-aba-d14s/note.md` (the d14s bounce).

The sample: 66,335 pairs within 5 min with |dEl| >= 2.5 deg, 107 nights from 20251209 to 20260713. Deviation − Trim is recovered in 22/12 from the `cwfs_science d14-sparse_rso1224` corners on the fitted `sparse_with22` matrix, and compared with `bounce_aba d14s-batoid-22_12`.

- Pair slopes summed from 70 to 30 deg, against the 30 deg bounce leg:
  - Cam_dx −395 ± 38 against −379 ± 41 µm;
  - Cam_dy +239 ± 37 against +268 ± 50 µm;
  - Cam_rx −0.00210 ± 0.00018 against −0.00204 ± 0.00015 deg;
  - Cam_dz −72 ± 12 against −67 ± 12 µm;
  - M2_dz +70 ± 13 against +45 ± 12 µm.
- Cam_ry (+0.00097 ± 0.00015 against +0.00192 ± 0.00010 deg) and M2_dy (+56 ± 7 against +80 ± 9 µm) have the bounce sign at 50–70% of its size. v1 disagrees: +0.003 ± 0.002 against +0.021 ± 0.002 (dimensionless).
- On Danish 1.3, camera dy disagreed: −194 ± 64 against −900 ± 99 µm. The sparse fit changes both measurements the same way. They use different visits and different sensors (corner sensors against full-focal-plane FAM), but they share the fit, so a common fit bias is not ruled out.
- Over the 12 v-modes and 22 DOF, 32 of the 38 bounce secants above 3 sigma have the pair slope's sign. The median pair/bounce slope ratio is 0.18 (dimensionless).
- DZ(1,4) slope of deviation − Trim, in µm of wavefront per deg, unchanged from Danish 1.3: −0.0100 ± 0.0031 at midpoint elevations 25–40 deg, +0.0033 ± 0.0011 at 40–55 deg and −0.0002 ± 0.0007 at 55–75 deg (night-clustered errors).

## Log

### 2026-12-18 — sign settled, proj, five bins, by epoch

From `aos/docs/status/elevation_pairs_dlut_handoff.md` (2026-12-09) and later commits.

- **Sign settled** (`b336dbc` to `80da412`, `elevation_pairs_equations.md`): stored S =
  −(true S); the pair quantity is the DOF correction required beyond the nominal LUT,
  R(Dev) + Π(Trim + ΔLUT) (`proj`, Aaron's choice, equations section 2.3). Rejected: R(Dev) −
  Trim (all earlier runs), Trim + ΔLUT − R(Dev), `raw` R(Dev) + Trim + ΔLUT (the unmeasured
  ΔLUT part enters unseen), the deviation-jump test, zero-Trim visits.
- **Script** (`aa43fad`, `6539ad7`): `code/elevation_pairs_bins.py` with epochs and the
  shared `rubinwork/visit_pairs.py`; five midpoint bins 25–75 deg; no azimuth cut (2.3 times
  more pairs). Runs `20261209_bins5_d14s_22_12_dt5min_del2p5_noaz_{old,v23,v23pre,v23post,all}_proj`,
  `20261209_bounce_compare_bins5`.
- **Results**, chain 70 → 30 deg, v23: Cam_dx −503 ± 23 against −379 ± 41 µm (bounce); M2_dy
  +69 ± 4 against +80 ± 9 µm; Cam_dy +152 ± 20 against +268 ± 50 µm. Sign agreement 66–69 of
  79 (leg, quantity) points above 3σ; median chain/bounce ratio 0.62–0.85 (dimensionless).
  v23pre/v23post (split at the 2026-04-19 normalization switch): Cam_dy +270 ± 31 against
  +68 ± 21 µm, open.
- Figures by epoch: [hexapods](figures/20261209_elevation_hexapods_by_epoch.png), M1M3 and M2
  modes (`f4f7fae`); FAM against CWFS bounce (`3790fb9`,
  `figures/20261213_elevation_hexapods_v23post_fam_cwfs.png`); thermal-LUT change across pairs
  (`e38dbd3`).

The pairs are the input of `visit_pairs_lut` and LUT v24 (`aos/dlut_fit_method`).

### 2026-12-06 — Danish 1.4 sparse: pairs against the d14s bounce

Moved to Danish 1.4 sparse: `notebooks/elevation_pairs_bins_v2.ipynb` (`af18e3a`), run `20261206_bins_d14s_22_12_dt5min_del2p5_lut20251209`.

- Corners from `cwfs_science d14-sparse_rso1224` on the 15 sparse Noll j, 22/12 on the fitted `sparse_with22@20261114` matrix, bounce points from `bounce_aba d14s-batoid-22_12@20261206`. Trim from `value_added` snapshot 20261204.
- Nights are capped at 20260713, the last night of the Danish 1.3 run, so the comparison isolates the processing. The d14s corners reach 20261114, and extending the sample needs a check for hexapod LUT changes after July.
- Sample: 66,335 pairs with a state, 107 nights, 42,349 visits; Danish 1.3 had 66,306, 107 and 42,321. Median subspace residual 0.086 µm of wavefront.
- 70 to 30 deg, pairs against bounce:
  - Cam_dx −395 ± 38 against −379 ± 41 µm; Cam_dy +239 ± 37 against +268 ± 50 µm;
  - Cam_rx −0.00210 ± 0.00018 against −0.00204 ± 0.00015 deg; Cam_dz −72 ± 12 against −67 ± 12 µm;
  - M2_dz +70 ± 13 against +45 ± 12 µm; M2_dy +56 ± 7 against +80 ± 9 µm;
  - Cam_ry +0.00097 ± 0.00015 against +0.00192 ± 0.00010 deg; v1 +0.003 ± 0.002 against +0.021 ± 0.002 (dimensionless).
- Danish 1.3 had Cam_dy −194 ± 64 against −900 ± 99 µm and Cam_rx −0.00306 against −0.00437 deg. With the sparse fit, camera dy now agrees between the two measurements.
- 32 of 38 bounce secants above 3 sigma have the pair slope's sign (Danish 1.3: 31 of 38). Median pair/bounce slope ratio 0.18, against 0.14 (dimensionless).
- DZ(1,4) bin slopes are unchanged to 0.0001 µm per deg.
- The pairs note's `make_figures.py` was run on this run, with its output in the run's `note_figures/`. The note itself is not updated.

Next:
- extend past 20260713 once the LUT history after July is checked;
- the v1 disagreement.

![Hexapod DOF, pairs against the d14s bounce](figures/fig05_hexapods_bounce_d14s.png)

### 2026-11-22 — note: elevation pairs against the 22/12 bounce

Write-up as a note, `notes/20261122-aos-elevation-pairs/note.md` (`c35f266`), Markdown with `convert_to_latex.sh` for an `lsstdoc` body. `make_figures.py` there reads run `20261121_bins_d13_22_12_dt5min_del2p5_lut20251209` and `bounce_aba` `d13-batoid-22_12@20261121`, and writes six figures (PNG and PDF) and `figures/numbers.json`.

- Sections: the pair method and sample statistics; Deviation - Trim, with Trim from EFD `MTAOS.logevent_degreeOfFreedom` through `value_added` and the deviation from Danish 1.3 blitz unpaired, bin 2x2, v3.14 pupil model, RSO-1071 corner Zernikes; camera dx and rx per midpoint bin; the 12 v-modes and 22 DOF against the 22/12 bounce.
- Sample: 66,306 pairs, 107 nights (20251209 to 20260713), 42,321 distinct visits, 3.1 pairs per visit (mean). Median dt 1.9 min, median |dEl| 4.7 deg.
- Camera dx slope +12.0 +- 3.2, +10.2 +- 2.0 and +9.9 +- 2.1 um per deg; camera rx +7.7 +- 1.4, +7.0 +- 0.7 and +8.3 +- 0.5 x 1e-5 deg per deg (25-40, 40-55, 55-75 deg).
- Over the 12 v-modes and 22 DOF, 31 of the 38 bounce secants above 3 sigma have the pair slope's sign (36 of 43 when DZ(1,4..8) is included). Median pair/bounce slope ratio 0.14 (dimensionless).
- Log reordered newest first, entries unchanged.
- `code/bounce_points_20261102.csv` and `code/extract_bounce_points.py` deleted; `bounce_aba` replaces them.

Next:
- fit the bounce against elevation within 20260713 alone (30 and 75 deg legs), to separate elevation from night-to-night change;
- look at the 55-75 deg small-|dEl| departure in DZ(1,4) and v1;

### 2026-11-21: 22/12 bounce points from `bounce_aba`, |dEl| >= 2.5 deg

Rerun of `elevation_pairs_bins_v1.ipynb`, run `output/20261121_bins_d13_22_12_dt5min_del2p5_lut20251209/`. The bounce points now come from `bounce_aba` variant `d13-batoid-22_12` (22/12, batoid intrinsic, as the pairs), not from `code/bounce_points_20261102.csv` (RBR 50/50). Bounce DZ(1,j) is the 22/12 subspace `fit`, to match the pairs' S(1,j) x DOF; it differs from the raw delta by under 0.001 um of wavefront. v2..v12 now have bounce pages. Figures: `figures/bounce22_12_v1_dz14_dz15_dz16.png`, `figures/bounce22_12_v12_m2dz_m2dx_m2dy.png`.

- Cut |dEl| >= 2.5 deg: 66,306 pairs with a state (of 174,761), 107 nights. Clustered slope errors barely change, so the dropped pairs carried almost no slope information. At 55-75 deg, DZ(1,4) is still -0.0020 +- 0.0007 um per deg at |dEl| 2.5-5 deg against +0.0004 +- 0.0007 at 5-10 deg, so the cut does not remove the small-dEl anomaly there.
- DZ(1,4) slope [um of wavefront per deg]: 25-40 deg -0.0100 +- 0.0032, 40-55 deg +0.0033 +- 0.0011, 55-75 deg -0.0002 +- 0.0007. v1 and DZ(1,4) bounce points are within 0.0004 of the RBR ones (v1 dimensionless, DZ in um), so the v1 and DZ(1,4) comparison is unchanged: same signs, pair slopes 4-7 times smaller.
- Same-basis DOF: 36 of the 43 bounce secants above 3 sigma (30-40, 40-50, 60-70 deg) have the pair slope's sign. Median pair/bounce slope ratio 0.14 (dimensionless).
- Chained from 0 at 70 deg to 30 deg, pairs against bounce: camera dx -421 +- 54 against -525 +- 110 um; camera rx -0.0031 +- 0.0002 against -0.0044 +- 0.0002 deg; M2 dy +32 +- 5 against +58 +- 5 um; camera ry +0.0010 +- 0.0002 against +0.0023 +- 0.0002 deg. M2 dy, which disagreed by up to 10 times against RBR 50/50, now agrees in sign and to a factor 2. Camera dy (-194 +- 64 against -900 +- 99 um), v1 (-0.002 +- 0.002 against +0.019 +- 0.002, dimensionless) and DZ(1,4) (+0.05 +- 0.04 against +0.37 +- 0.03 um) disagree.
- Caveat: the bounce 40 deg legs are three April-May nights, the 50 and 60 deg legs single July nights, and only 20260713 has two legs (30 and 75 deg). A secant between legs mixes elevation with night-to-night differences; the zigzag at 40 deg in v1, DZ(1,4) and several DOF looks like that.
- `code/bounce_points_20261102.csv` and `code/extract_bounce_points.py` are now unused; kept pending Aaron's call.
- Rerun 2026-11-22 into the same run directory: bounce pages and per-quantity pages are grouped DZ, then v-modes, then DOF, each group on its own pages. Numbers unchanged.
- Rerun 2026-11-22, same run directory: DZ(1,j) for all 21 bounce terms (j = 4..19, 22..26) and DZ(2,j), DZ(3,j) for j = 4..8, 31 DZ terms in all, each S(k,j) x 22 DOF on the pairs side and the 22/12 `fit` on the bounce side. DZ(1,j) and DZ(2,j)/DZ(3,j) are separate page groups. 87 pages.

### 2026-11-21: night-clustered errors, two more LUT nights dropped

Rerun of `elevation_pairs_bins_v1.ipynb`, run `output/20261121_bins_d13_22_12_dt5min_lut20251209/` (`value_added` v1@20261118), 3.6 min in all.

- 20251214 and 20251216 dropped: 174,761 pairs with a state, 124 nights.
- Errors are night-clustered sandwich errors (0.48 s). A 200-resample night bootstrap of v1 and DZ(1,4) agrees to within 10% in all four samples. Clustered errors are 3-8 times the formal Huber errors (dimensionless ratio).
- DZ(1,4) slope of deviation - Trim [um of wavefront per deg]: 25-40 deg -0.0103 +- 0.0030, 40-55 deg +0.0032 +- 0.0010, 55-75 deg -0.0001 +- 0.0007. Between 30, 40 and 50 deg the bounce points imply -0.043 and +0.024: same signs, 4 and 7 times larger than the pair slopes.
- Linearity, DZ(1,4) refit by |dEl| range: in each bin the 0-5, 5-10 and >= 10 deg slopes agree within 2 sigma, except 55-75 deg, where |dEl| < 5 deg gives -0.0020 +- 0.0007 against +0.0004 +- 0.0007 at 5-10 deg.
- 109,000 of the 175,000 pairs are at 55-75 deg with |dEl| < 5 deg, so the all-pairs slope (DZ(1,4) +0.0002 +- 0.0007) mostly reflects that corner.
- The 22 DOF disagree with the bounce DOF by up to 10 times (M2 dy +500 to +900 um at 30-50 deg in the bounce, under 50 um implied here): the bases differ, 22/12 against RBR 50/50.
- Camera dx and rx agree with the bounce. Camera dx slopes are +9.7 to +12.2 um per deg in all three bins, against bounce secants of +9.7 to +13.8 um per deg. Chained from 0 at 70 deg, the pairs give camera dx -420 +- 53 um at 30 deg; the bounce gives -586 +- 110 um. Camera rx chained gives -0.0031 +- 0.0002 deg, against bounce -0.0040 +- 0.0003 deg. Camera ry has the right sign at 40% of the bounce (+0.0010 against +0.0025 deg). Camera dy and DZ(1,4) disagree; DZ(1,4) at 30 deg is +0.06 +- 0.04 um against bounce +0.37 +- 0.03 um.

### 2026-11-20: midpoint-elevation bins, any dEl, night bootstrap, bounce comparison

`elevation_pairs_bins_v1.ipynb`, run `output/20261120_bins_d13_22_12_dt5min_lut20251209/`. Pairs within 5 min at any dEl, day_obs >= 20251209 (the last LUT change, `thermal_focus.md`) less the `LUT_EPOCH_OFFSET_NIGHTS`: 175,399 pairs with a state, 126 nights. 87,888 of them have |dEl| < 1 deg. Bounce points are copied into `code/bounce_points_20261102.csv` by `code/extract_bounce_points.py`.

- The 1000-resample night bootstrap took 1,471 s. Bootstrap errors are 3-7 times the formal Huber errors (dimensionless ratio).
- A night-clustered sandwich error matches that bootstrap to within 5% for all 39 quantities and 4 samples, in 0.55 s. It replaces the bootstrap from the next run.
- The LUT page shows two more nights on a different M2 LUT, about +1,300 um in M2 dz: 20251214 and 20251216 (566 visits). The camera dz branches are per-band focus offsets.
- DZ(1,4) slope of deviation - Trim per midpoint bin [um of wavefront per deg]: 25-40 deg -0.0103 +- 0.0030, 40-55 deg +0.0032 +- 0.0010, 55-75 deg -0.0001 +- 0.0007. The signs follow the bounce points between 30, 40, 50 and 70 deg, but the slopes are 4-8 times smaller.

### 2026-10-29: hexbin plots of deviation - Trim

`elevation_pairs_state_v2.ipynb` now plots deviation - Trim, the bounce-test sign, as
hexbin heatmaps with medians per 2 deg bin and the Huber line, four panels per page. The x
range is |dEl| <= 30 deg, and the y range spans the 0.1% to 99.9% quantiles. The
`dmt_*` rows of `slopes.csv` hold these fits. The v1 slope is +2.47e-4 +- 0.28e-4 per deg
of elevation (dimensionless v1), as before. Run `output/20261029_state_d13_22_12_dt5min_all/`,
rewritten.

### 2026-10-29 — deviation - Trim, the bounce-test sign

The bounce test reports the optical state as deviation - Trim, the negative of Trim - deviation used above. Huber fits of DZ(1,4) against elevation change, in um of wavefront per deg of elevation, 5 min sample (n = 4,291). "v1" uses +17.418 um per unit v1; "22 DOF" is the 22 DOF through the ts_ofc v13 DZ row (k=1, j=4).

| quantity | v1 slope | 22 DOF slope | v1, dEl = -30 deg | 22 DOF, dEl = -30 deg |
|---|---|---|---|---|
| deviation | +4.64e-3 +- 0.38e-3 | +3.01e-3 +- 0.29e-3 | -0.139 +- 0.011 | -0.090 +- 0.009 |
| Trim | +0.30e-3 +- 0.17e-3 | +0.54e-3 +- 0.14e-3 | -0.009 +- 0.005 | -0.016 +- 0.004 |
| deviation - Trim | +4.31e-3 +- 0.49e-3 | +2.34e-3 +- 0.36e-3 | -0.129 +- 0.015 | -0.070 +- 0.011 |

The 2 min sample (n = 62) gives deviation - Trim -0.170 +- 0.091 (v1) and -0.134 +- 0.066 (22 DOF) um over dEl = -30 deg.

### 2026-10-29 — v1 as DZ(1,4)

Converted with the ts_ofc v13 `lsst_sensitivity_dz_31_29_50.yaml`, which is `(k, j, DOF)`. In 22/12, v1 = 1 back-projects (`get_dofs_from_vmodes`) to M2 dz -463.94 um and camera dz -645.72 um, with every other DOF below 0.009 um. That gives DZ(1,4) = +17.418 um of wavefront per unit v1. The forward entries are -1.534e-2 (M2 dz) and -1.591e-2 (camera dz) um of wavefront per um.

- Optical state (Trim - deviation), 5 min sample: dDZ(1,4)/dEl = -4.31e-3 +- 0.49e-3 um of wavefront per deg of elevation, -0.043 um over a 10 deg pair. The 2 min sample gives -5.7e-3 +- 3.0e-3 um/deg.
- The measured deviation has the opposite sign, +4.64e-3 um/deg (deviation v1 slope +2.664e-4 per deg), since the Trim term is flat.
- DZ(1,4) computed from all 22 state DOF rather than from v1 alone: -2.34e-3 +- 0.36e-3 um/deg (Pearson r = -0.087, Spearman rho = -0.086, n = 4,291). The other v-modes add some DZ(1,4) of their own; that per-pair value correlates with the v1-only value at Pearson r = 0.884.

### 2026-10-29 — widened to dt <= 5 min, non-consecutive pairs

Same notebook, now defaulting to `MAX_DT_MIN = 5.0` and `CONSECUTIVE_ONLY = False`. Run `output/20261029_state_d13_22_12_dt5min_all/`.

- 5,812 pairs over 175 nights; 4,291 pairs over 130 nights have a Danish 1.3 state at both visits. They use 5,394 distinct visits, so few pairs share a visit and the formal errors are only mildly optimistic.
- State v1 against elevation change, Huber fit: slope -2.47e-4 +- 0.28e-4 per deg (dimensionless v1 per deg; 8.8 sigma), Pearson r = -0.132, Spearman rho = -0.126, n = 4,291. nMAD residual 0.0213 (dimensionless v1). This agrees with the 2 min sample (-3.2e-4 +- 1.7e-4 per deg).
- In hexapod dz, at -9.0e-4 v1 per um, that is about +0.27 um of equivalent dz per deg of elevation.
- Within 5 min the Trim sometimes changes (nMAD of its v1 change 0.0075, dimensionless), but its slope against elevation is consistent with zero (+1.7e-5 +- 1.0e-5 per deg). The v1 trend stays in the deviation.
- Largest state slopes per deg of elevation: v5 +1.35e-3 (31 sigma), v3 -0.68e-3 (17 sigma), v8 -1.33e-3 (11 sigma), v11 +1.75e-3 (10 sigma); camera rx -8e-5 deg/deg (35 sigma), M2 dy +1.6 um/deg (29 sigma), M2 rx -3e-5 deg/deg (24 sigma).

### 2026-10-29 — 22/12 optical state from Danish 1.3

Notebook `notebooks/elevation_pairs_state_v2.ipynb`, code `code/pairs_lib.py`, run `output/20261029_state_d13_22_12/` (`pairs_state.parquet`, `pairs_state.csv`, `slopes.csv`, `elevation_pairs_state.pdf`).

- Same 85 pairs (consecutive, dt <= 2 min). 62 pairs over 42 nights have Danish 1.3 Zernikes (`cwfs_science` `d13-blitz_rso1071`) on all four corners at both visits. That product starts on 20251021.
- Per-raft deviation: the mean of the SW0 and SW1 quality-cut medians, total minus intrinsic, in OCS. The per-raft MTAOS mean was not used: it is NaN on 0.449 of raft rows (fraction of all raft rows) in build 20261026, although `n_mtaos` > 0 there. That is a product bug to look at.
- 22/12 recovery with `aos_state.recover_optical_state`, then state = Trim - deviation. The hexapod LUT is not in the state, so its change is what the LUT leaves.
- Huber fit of the change in state v1 against the change in elevation: slope -3.2e-4 +- 1.7e-4 per deg (dimensionless v1 per deg; 1.9 sigma), Pearson r = -0.247, Spearman rho = -0.125, n = 62. Robust residual scatter nMAD 0.0158 (dimensionless v1). The Trim v1 hardly changes across a pair, so the signal is all in the deviation.
- At -9.0e-4 v1 per um of hexapod dz, the slope is about +0.36 um of equivalent dz per deg of elevation, 3.6 um over a 10 deg pair.
- Stronger slopes per deg of elevation: v5 +1.67e-3 (6.2 sigma), v8 -2.21e-3 (4.3 sigma), v3 -0.90e-3 (3.9 sigma); camera rx -1.1e-4 deg/deg (6.7 sigma), M2 dy +2.2 um/deg (5.4 sigma), M2 rx -4e-5 deg/deg (5.3 sigma).
- In 22/12 the recovered M2 dz and camera dz anticorrelate pair by pair, about +-100 um. Camera dx and dy changes reach 1000-2000 um. Both are weakly constrained combinations in 22/12, so read v-modes rather than single hexapod DOF.

### 2026-10-29 — first pair search

Notebook `notebooks/elevation_pairs_v1.ipynb`, run `output/20261029_pairs_dt2min/` (`pairs.parquet`, `pairs.csv`, `hexapod_slopes.csv`, `elevation_pairs.pdf`). Band, image type and pointing come from ConsDB through `value_added.join_consdb`. Elevation is ConsDB `altitude`, rotator is `physical_rotator_angle`.

- Searched 95,938 science visits over 257 nights (20250415 to 20260713).
- Cuts: |dEl| >= 10 deg, |dAz| < 5 deg (wrapped), |dRot| < 5 deg, same band, same night.
- Pair counts by time limit (all pairs / consecutive science visits only):

| max dt [min] | all pairs | consecutive |
|---|---|---|
| 1 | 81 | 81 |
| 2 | 384 | 85 |
| 5 | 5,812 | 87 |
| 60 | 58,740 | 89 |
| none | 124,020 | 89 |

- Default sample, consecutive and dt <= 2 min: 85 pairs, 52 nights. Bands z 26, i 25, r 21, y 9, g 3, u 1. |dEl| is mostly 10–15 deg (74 pairs); only 3 exceed 20 deg.
- 63 of 85 pairs have a `v50_34__miw__consdb_v1` state on both visits. The 18 earliest pairs (before 20250724) have none.
- Open-loop hexapod change per degree of elevation (median over 63 pairs, nMAD in brackets, um/deg): M2 dy -21.7 (29.2), Cam dx +13.6 (39.1), Cam dy +14.6 (36.3). The scatter exceeds the median on every DOF, so a single pair says little; a fit over pairs is the next step.

### 2026-10-29 — started

Study created.
