# Bounce tests with the Danish 1.4 sparse fit: BLOCK-T720 elevation and BLOCK-T724 rotator

> **Status:** draft · **Last updated:** 2026-12-06 · **Kind:** outward-facing note (results; method in [`20261122-aos-bounce-aba`](../20261122-aos-bounce-aba/note.md))

**Summary.** We rerun the A–B–A bounce analysis of
[`20261122-aos-bounce-aba`](../20261122-aos-bounce-aba/note.md) on the Danish 1.4 sparse
Full Array Mode (FAM) fit (d14s). The new fit has 15 pupil Zernikes instead of 21 and
models the spider shadows. Every recovery now uses the fitted `sparse_with22`
sensitivity matrix. The visits, legs, noise model and Monte Carlo (MC) seed are those of
the Danish 1.3 (d13) note. We also reduce the BLOCK-T724 rotator bounce for the first time
by A–B–A, with the camera hexapod 5-DOF, 5-mode scheme (5/5).

- The ΔDZ agree with d13 except in coma. Uniform ΔDZ(1,7) at 30 deg is
  −0.006 ± 0.014 µm in d14s against +0.258 ± 0.020 µm in d13.
- So the 22/12 camera dy changes sign: +268 ± 46 µm at 30 deg against −900 ± 99 µm.
  The Danish 1.3 sparse fit gives the same sign as d14s, so the cause is the sparse
  Zernike set, not Danish 1.4.
- Science-visit elevation pairs on the d14s corner sensors now agree with the bounce in
  camera dy (+239 ± 37 against +268 ± 50 µm, 70 to 30 deg), camera dx and camera rx. On
  d13 they disagreed in camera dy.
- The fitted sensitivity matrix changes M2 dx and M2 ry. Camera dx, rx and ry keep
  their d13 sign at 50–100% of the d13 size.
- The 50/34 problem is worse: 126 of 350 (leg, DOF) values are over range, against
  86 in d13. RBR 50/50 has 1 and 22/12 has 0.
- The three 40 deg nights still disagree beyond their errors: median chi2/dof = 4.5/2
  over the 22 DOF.
- Even with the 40 deg nights, 7 of the 22 DOF are linear in elevation and 9 more
  follow a trend; 6 show none.
- BLOCK-T724, 60 deg against 0 deg of camera rotator, both nights pooled:
  Cam_dx +1050 ± 22 µm, Cam_dy +541 ± 24 µm, Cam_dz −10.1 ± 1.0 µm and
  Cam_ry −0.00345 ± 0.00007 deg. These agree with the Danish 1.2 rotator result to
  within 2.6σ.

**Acronyms.**
- AOS: Active Optics System.
- FAM: Full Array Mode, intra- and extra-focal images over the full focal plane.
- DZ: Double Zernike. DZ(k, j) has focal-plane Zernike k and pupil Zernike j (Noll).
- DOF: degree of freedom.
- MIW: measured intrinsic wavefront.
- RBR: Range-Bounded Recovery.
- MC: Monte Carlo.
- LUT: look-up table.
- d13, d14s: the Danish 1.3 dense fit and the Danish 1.4 sparse fit.

## 1. What changed from the d13 note

| item | d13 note | this note |
|---|---|---|
| FAM fit | Danish 1.3 blitz, unpaired, 21 pupil j (Noll 4–19, 22–26) | Danish 1.4 blitz, unpaired, sparse with Z22: 15 pupil j (Noll 4–11, 14, 15, 20, 21, 22, 27, 28), spider shadows modelled |
| `fam_tables` | `danish_1_3@20261028b` | `d14-sparse@20261203` |
| DZ terms (k = 1–6) | 126 | 90 |
| sensitivity matrix | ts_config_mttcs (batoid) | fitted `sparse_with22@20261114` |
| RBR intrinsic | MIW `d13-A_50_50_i_rbr_5rot` | MIW `d14s-A_50_50_i_rbr_fsm_with22` |
| bounces | BLOCK-T720 | BLOCK-T720 and BLOCK-T724 |

Unfit pupil terms are held at the v3.14 batoid intrinsic in the d14s fit. The batoid
variants subtract that same intrinsic.

The BLOCK-T720 input is unchanged: 104 visits on 6 nights, 95 passing the cut, and the
same 7 (night, leg) points with the same A–B–A counts (5, 9, 7, 3, 5, 5 and 6). The d13
note, sections 1–3, describes the visits, the processing and the A–B–A difference.

## 2. Noise model

![White noise against d13, and the DZ(1,4) red-noise fit](figures/fig01_noise.png)

**Figure 1.** Left: white per-visit σ of each DZ term from the B−A pairs, d14s against
d13, over the 66 terms both fits carry. Right: the d14s DZ(1,4) structure function and its
fit.

- On the common terms the sparse fit is quieter. White σ ratio d14s/d13 (dimensionless):
  median 0.69, range 0.34–1.45.
- DZ(1,4) is unchanged: σ_W = 0.044 µm in both. The red-noise fit gives
  σ_R = 0.088 ± 0.007 µm and α = 1.94 ± 0.15 (dimensionless), chi2/dof = 0.59/3.
  The d13 values were 0.088 µm, 1.92 and 0.61/3.
- Ledoit–Wolf shrinkage is 0.83 (dimensionless), against 0.66 in d13. With fewer
  terms and the same 45 pairs, the sample covariance is shrunk more.

## 3. ΔDZ against d13

![ΔDZ, d14s against d13](figures/fig02_dz_top16.png)

**Figure 2.** A–B–A ΔDZ per leg for the 16 common terms with the largest d14s RMS over
legs. Filled: d14s. Open: d13.

Most terms agree within their errors, for example DZ(1,4), DZ(1,5), DZ(2,4), DZ(3,4) and
DZ(2,5). Uniform coma does not:

| leg | ΔDZ(1,7), d14s (µm) | ΔDZ(1,7), d13 (µm) |
|---|---|---|
| 20260418 Elev=40 | +0.070 ± 0.015 | +0.203 ± 0.020 |
| 20260419 Elev=40 | +0.044 ± 0.011 | +0.228 ± 0.016 |
| 20260713 Elev=30 | −0.006 ± 0.014 | +0.258 ± 0.020 |

The terms that differ most, as RMS over the 7 legs of (d14s − d13) / combined error
(dimensionless), are DZ(6,9) 9.3, DZ(1,7) 7.3, DZ(5,8) 7.1 and DZ(5,10) 4.8. The pull
treats the two fits as independent. They share visits, so it understates the difference.

The d13 ΔDZ(1,7) at 30 deg comes with ΔDZ(1,17) = −0.051 ± 0.004 µm. Z17 is the secondary
coma with the same azimuth as Z7, and the sparse fit does not carry it. Z7 and Z17 are
not orthogonal on the annular pupil, so a correlated pair is a sign of fit crosstalk.
These data do not say which fit is right.

## 4. Recovery schemes

![|ΔDOF| over range per scheme](figures/fig03_dof_over_range.png)

**Figure 3.** |ΔDOF| over allowed range per (leg, DOF), the three schemes on d14s.

| scheme | (leg, DOF) over range, d14s | largest ratio (dimensionless) | d13 |
|---|---|---|---|
| 50/34 | 126 of 350 | 29.5 (B1_16) | 86 of 350, 13.4 |
| RBR 50/50 | 1 of 350 | 1.03 (B1_4) | 6 of 350, 1.12 |
| 22/12 | 0 of 154 | 0.58 (B1_4) | 0 of 154, 0.51 |

Under 50/34, the over-range DOF are B1_4, B1_7–B1_20, B2_6 and B2_8–B2_20.

![M2 dz against camera dz](figures/fig04_hexapod_dz.png)

**Figure 4.** ΔM2_dz against ΔCam_dz per leg with the MC cloud, per scheme.

M2 dz and camera dz stay degenerate: MC r = −0.98 to −0.99 on every leg in every scheme.
Under 22/12 the sum ΔM2_dz + ΔCam_dz is −22.4 to +8.5 µm, with MC error 1.6–2.5 µm, the
same as d13 (−23.0 to +8.7 µm). The split moves: at 30 deg ΔM2_dz is +45 µm against
+21 µm in d13.

![ΔDZ power left](figures/fig05_power_left.png)

**Figure 5.** Fraction of the ΔDZ power the fit leaves per leg (Σ resid² / Σ ΔDZ²,
dimensionless), and over all legs with the d13 value.

Over all legs (dimensionless): 0.009 for 50/34, 0.031 for RBR 50/50 and 0.047 for 22/12.
The d13 values were 0.015, 0.022 and 0.056. The residual is still well above the noise:
the 22/12 residual chi2 per leg is 118–2794 for 78 dof, and RBR 50/50 gives 106–2551 for
40 dof.

## 5. 22/12 results

![22/12 hexapod ΔDOF, d14s and d13](figures/fig06_dof22_hexapods.png)

**Figure 6.** 22/12 ΔDOF of the M2 and camera hexapods per leg. Filled: d14s. Open: d13.

![22/12 bending ΔDOF, d14s and d13](figures/fig07_dof22_bending.png)

**Figure 7.** As Figure 6 for M1M3 B1_1–B1_7 and M2 B2_1–B2_5.

![22/12 v-modes, d14s](figures/fig08_vmode22.png)

**Figure 8.** 22/12 Δv-modes on d14s. The `sparse_with22` matrix has its own v-mode
basis, so these are not compared with d13.

![22/12 ΔDOF significance at 30 deg](figures/fig09_dof30_compare.png)

**Figure 9.** 22/12 ΔDOF at 30 deg (20260713), each over its own MC error.

At 30 deg against 70 deg, and which change causes the difference. The "d14s, batoid S"
column is d14s data on the ts_config_mttcs matrix, computed for this note only:

| DOF | d14s | d14s, batoid S | d13 | cause |
|---|---|---|---|---|
| Cam_dy (µm) | +268 ± 46 | +374 ± 57 | −900 ± 99 | fit |
| Cam_dx (µm) | −379 ± 42 | −467 ± 53 | −525 ± 107 | both, within 2σ |
| Cam_rx (deg) | −0.0020 ± 0.0001 | −0.0018 ± 0.0002 | −0.0044 ± 0.0002 | fit |
| Cam_ry (deg) | +0.0019 ± 0.0001 | +0.0021 ± 0.0001 | +0.0023 ± 0.0002 | agree |
| M2_dx (µm) | −47 ± 8 | +20 ± 3 | +24 ± 5 | S-matrix |
| M2_dy (µm) | +80 ± 8 | +30 ± 3 | +58 ± 5 | S-matrix |
| M2_ry (deg) | +0.0009 ± 0.0001 | +0.0003 ± 0.0001 | +0.0003 ± 0.0001 | S-matrix |
| M2_dz + Cam_dz (µm) | −22.4 ± 2.0 | — | −23.0 ± 2.0 | agree |

The fit effect is the sparse Zernike set, not the Danish version. On the 20260418 and
20260419 40 deg legs, the Danish 1.3 sparse fit (`fam_tables d13-sparse`) gives
ΔCam_dy = +574 ± 73 and +691 ± 59 µm. d14s gives +455 ± 71 and +651 ± 58 µm, and
Danish 1.3 dense gives −340 ± 104 and −236 ± 84 µm. All three are on the 10 pupil j they
share, with the batoid matrix.

Over the 7 legs, a Huber fit of the d14s ΔDOF against the d13 ΔDOF has slope 0.5–1.4
(dimensionless) and Pearson r ≥ 0.81 for 8 of the 10 hexapod DOF (n = 7 each). The
exceptions are camera dy (slope −0.22 ± 0.13, r = −0.58, Spearman rho = −0.36) and M2 dx
(slope +1.14 ± 0.74, r = +0.57, rho = +0.68).

**Elevation pairs.** The `aos/elevation_pairs` study fits the elevation slope of
Deviation − Trim over 66,335 science-visit pairs on 107 nights. It uses the corner sensors
(`cwfs_science d14-sparse_rso1224`), 22/12 on the same `sparse_with22` matrix. Its slopes,
summed from 70 to 30 deg, against the 30 deg bounce leg (pairs against bounce):

| DOF | d14s | d13 |
|---|---|---|
| Cam_dx (µm) | −395 ± 38 against −379 ± 41 | −421 ± 54 against −525 ± 107 |
| Cam_dy (µm) | +239 ± 37 against +268 ± 50 | −194 ± 64 against −900 ± 99 |
| Cam_rx (deg) | −0.00210 ± 0.00018 against −0.00204 ± 0.00015 | −0.00306 ± 0.00019 against −0.00437 ± 0.00023 |
| Cam_ry (deg) | +0.00097 ± 0.00015 against +0.00192 ± 0.00010 | +0.00099 ± 0.00015 against +0.00227 ± 0.00024 |
| Cam_dz (µm) | −72 ± 12 against −67 ± 12 | −75 ± 16 against −44 ± 17 |

The pairs and the bounce use different visits and different sensors, and on d14s they
agree in camera dx, dy, rx and dz. Both use the sparse fit, so a bias common to the sparse
fit would not show here.

**40 deg nights.** chi2/dof of the three nights about their weighted mean (dof = 2):
- over the 22 DOF, median 4.5/2, with 41% above 9.21/2. The largest are Cam_ry 55.2/2,
  M2_ry 34.7/2 and Cam_rx 20.2/2;
- over the 90 DZ terms, median 3.4/2, with 21% above 9.21/2;
- DZ(1,4), 12.5/2;
- over the 12 v-modes, median 10.9/2. This is not comparable with d13's 5.0/2, because
  the basis changed.

The d13 values were 5.1/2 over the 22 DOF, 3.9/2 over 126 DZ terms and 13.3/2 for DZ(1,4).

**Linear in elevation.** Each 22/12 ΔDOF is fit as slope × (elevation − 70 deg), through
zero at the 70 deg A visits, over all 7 legs with the three 40 deg nights included. The
fit is error-weighted Huber, and chi2 uses the MC errors (dof = 6). r (Pearson) and rho
(Spearman) are of ΔDOF against elevation (n = 7). "Linear" means |r| ≥ 0.7, |rho| ≥ 0.7
and slope ≥ 5 times its error. "Trend" means slope ≥ 3 times its error but one
correlation is weaker. Bending modes are mode amplitudes in µm. A positive slope means
the DOF grows with elevation.

| DOF | slope per 10 deg elevation | chi2/dof | r | rho | verdict |
|---|---|---|---|---|---|
| M2_dx | +19.2 ± 3.1 µm | 39.9/6 | +0.85 | +0.74 | linear |
| Cam_dx | +103 ± 11 µm | 20.0/6 | +0.89 | +0.82 | linear |
| Cam_rx | +0.00057 ± 0.00005 deg | 34.1/6 | +0.93 | +0.89 | linear |
| Cam_ry | −0.00036 ± 0.00006 deg | 137/6 | −0.76 | −0.93 | linear |
| B1_4 | +0.0094 ± 0.0012 µm | 13.5/6 | +0.84 | +0.70 | linear |
| B1_6 | −0.000061 ± 0.000007 µm | 20.4/6 | −0.90 | −0.89 | linear |
| B2_4 | −0.0161 ± 0.0021 µm | 14.1/6 | −0.84 | −0.70 | linear |
| Cam_dy | −100 ± 16 µm | 26.3/6 | −0.80 | −0.52 | trend |
| M2_dy | −43.7 ± 1.3 µm | 146/6 | −0.81 | −0.59 | trend |
| M2_dz | −13.2 ± 2.6 µm | 47.1/6 | −0.58 | −0.74 | trend |
| Cam_dz | +14.0 ± 2.0 µm | 36.5/6 | +0.67 | +0.82 | trend |
| M2_rx | +0.00030 ± 0.00006 deg | 118/6 | +0.69 | +0.52 | trend |
| B1_3 | +0.0016 ± 0.0002 µm | 43.5/6 | +0.62 | +0.74 | trend |
| B2_5 | +0.0013 ± 0.0002 µm | 44.8/6 | +0.63 | +0.74 | trend |
| B2_3 | +0.0035 ± 0.0007 µm | 2.5/6 | +0.70 | +0.48 | trend |
| B1_7 | −0.000025 ± 0.000008 µm | 12.8/6 | −0.64 | −0.70 | trend |
| M2_ry | −0.00012 ± 0.00005 deg | 131/6 | −0.25 | −0.22 | none |
| B1_5 | +0.0009 ± 0.0004 µm | 3.3/6 | +0.44 | +0.07 | none |
| B1_1 | −0.0013 ± 0.0046 µm | 38.1/6 | +0.04 | −0.11 | none |
| B1_2 | −0.0002 ± 0.0026 µm | 29.7/6 | −0.04 | +0.26 | none |
| B2_1 | −0.0007 ± 0.0057 µm | 27.9/6 | +0.03 | −0.11 | none |
| B2_2 | +0.0032 ± 0.0086 µm | 39.2/6 | −0.04 | +0.22 | none |

So 7 of 22 DOF are linear, 9 follow a trend and 6 show none. Only B2_3 and B1_5 have
chi2/dof below 1 (dof = 6), so the MC errors are too small or the response is not
purely linear. In M2_dy the 40 deg legs (+132 to +161 µm) sit above the 30 deg leg
(+80 µm). In M2_dz and Cam_dz the 50 deg leg has the opposite sign from the others
(−50 and +38 µm); their sum, −12 µm, follows the other legs, so this is the M2 dz /
camera dz degeneracy.

## 6. BLOCK-T724 rotator bounce

BLOCK-T724 alternates the camera rotator between 0 deg (A) and 60 deg (B) at 70 deg
elevation, about every 3 min. Two nights: 20260420 (12 A, 12 B, 11 A–B–A) and 20260513
(20 A, 19 B, 18 A–B–A). All 63 visits pass the cut. Only the camera hexapod LUT depends on
the rotator, so the recovery is the 5 camera hexapod DOF with all 5 modes kept, on the
`sparse_with22` matrix.

![BLOCK-T724 visits and camera hexapod ΔDOF](figures/fig10_rotator.png)

**Figure 10.** Top: camera rotator angle against time. Bottom: A–B–A ΔDOF (Rot=60 minus
Rot=0) per night, with chi2/dof between the two nights.

| DOF | 20260420 | 20260513 | pooled | chi2/dof |
|---|---|---|---|---|
| Cam_dx (µm) | +1018 ± 37 | +1068 ± 27 | +1050 ± 22 | 1.2/1 |
| Cam_dy (µm) | +497 ± 40 | +568 ± 31 | +541 ± 24 | 2.0/1 |
| Cam_dz (µm) | −13.7 ± 1.7 | −8.0 ± 1.3 | −10.1 ± 1.0 | 7.2/1 |
| Cam_rx (deg) | +0.00049 ± 0.00010 | +0.00021 ± 0.00008 | +0.00031 ± 0.00006 | 4.5/1 |
| Cam_ry (deg) | −0.00347 ± 0.00011 | −0.00344 ± 0.00009 | −0.00345 ± 0.00007 | 0.0/1 |

The Danish 1.2 note (paired difference, both nights, 5/5) gave Cam_dx +998 ± 32 µm,
Cam_dy +649 ± 35 µm, Cam_dz −7.4 ± 0.6 µm, Cam_rx +0.00039 ± 0.00010 deg and
Cam_ry −0.00352 ± 0.00011 deg. All five agree to within 2.6σ (Cam_dy, −108 ± 42 µm);
the two analyses use different errors.
The 5/5 fit leaves 0.13 and 0.19 of the ΔDZ power (dimensionless) on the two nights. The
residual chi2 is 4409 and 7151 for 85 dof, as expected when only 5 DOF are fitted.

![BLOCK-T724 ΔDZ](figures/fig11_rotator_dz.png)

**Figure 11.** BLOCK-T724 ΔDZ for the 8 terms with the largest RMS over the two nights,
with the 5/5 fit (black bar).

![BLOCK-T724 DZ(1,4) red noise](figures/fig12_rotator_noise.png)

**Figure 12.** BLOCK-T724 DZ(1,4) structure function and its power-law fit.

The red-noise model fits BLOCK-T724 poorly: chi2/dof = 32.5/3, with σ_R = 0.218 µm and
α = 1.41 (dimensionless). D(τ) flattens at about 0.7 µm² beyond 20 min. The A–B–A lags,
3–6 min, sit where the fit is close (5.7 min bin), so the errors above are usable. They
are not exact.

The batoid intrinsic is subtracted visit by visit. Any camera-fixed intrinsic it misses
rotates with the camera and does not cancel in A–B–A, unlike at fixed rotator. That
part is not checked here.

## 7. Conclusions

- The Danish 1.4 sparse fit reproduces the d13 bounce ΔDZ except in coma, where the
  dense and sparse fits disagree by up to 0.26 µm in ΔDZ(1,7). That sets the sign of the
  camera dy elevation term. On the sparse fit, the bounce and the science-visit pairs
  agree in camera dy; on the dense fit they did not. That favours the sparse fit, but a
  simulation is needed before setting the camera dy LUT.
- Camera dx, rx and ry and the M2_dz + Cam_dz sum keep their d13 signs, at 50–100% of
  the d13 size. They are the robust part of the elevation result.
- The fitted sensitivity matrix moves M2 dx, dy and ry at 30 deg by up to 67 µm and
  0.0006 deg. These M2 terms depend on which matrix is used.
- 50/34 is not usable on the sparse fit (126 of 350 over range); 22/12 and RBR 50/50 are.
- The night-to-night disagreement at 40 deg remains (median chi2/dof = 4.5/2 over
  22 DOF).
- The rotator bounce is repeatable in Cam_dx, Cam_dy and Cam_ry (chi2/dof ≤ 2.0/1) and
  agrees with Danish 1.2. Its camera hexapod LUT terms at 60 deg are Cam_dx +1050 ± 22 µm,
  Cam_dy +541 ± 24 µm and Cam_ry −0.00345 ± 0.00007 deg.

## Open items

- Which fit is right in coma: simulate donuts with a known ΔZ7 and fit them dense and
  sparse (`sim_donut_fits` has v4_speed sparse variants).
- The 40 deg disagreement between nights.
- BLOCK-T724 with a rotator-binned MIW, to check the camera-fixed intrinsic.
- A better red-noise model for BLOCK-T724.
- The elevation LUT in v-mode or wavefront space.

## Provenance and data

See [`provenance.md`](provenance.md). Figures and `figures/numbers.json` come from
`make_figures.py`.
