# Outline: optics and atmosphere PSF-moment wavefront fitting on Rubin

Status: first outline, 2026-12-19, for Aaron's review. Nothing here is drafted prose.

Sources: the 2026-08-26 Image Quality meeting talk (`talk/`, slides and transcript) and
the `optatmo/science_fit` study Log through 2026-12-13. Items marked **[decide]** need
Aaron's call; **[gap]** marks analysis that does not exist yet.

## Working title

Wavefront-based fitting of point-spread-function moments at the Vera C. Rubin
Observatory: an optics and atmosphere model compared with the corner wavefront sensors

## Thesis **[decide]**

The August talk and the December fits support different one-line claims.

- **August (Danish 1.2 dense CWFS, 50 DOF / 34 v-modes, 926 FAM in-focus visits):** the
  model fits the second, third and fourth moment patterns well with 37 parameters, but
  only Z4 and v-mode 1 agree with the CWFS. So the ellipticity and third-moment patterns
  are not solely optical misalignment.
- **December (Danish 1.4 sparse CWFS, 22 DOF / 12 v-modes, 150-detector cut):** Z4 agrees
  well (Theil-Sen slope 0.93, Pearson r 0.83, dimensionless, fit per CWFS, in µm per µm).
  Z5 to Z8 agree partly (slopes 0.32 to 0.52, r 0.21 to 0.49). Science visits agree on Z4
  (slope 0.94, r 0.61) and not on Z7 (slope 0.11, r 0.06).

Proposed thesis: PSF moments constrain focus as well as the CWFS does, and astigmatism
and coma only weakly; the moment patterns the model reproduces are therefore largely not
the optical state the CWFS measures. The paper reports the method, the size of the
agreement term by term, and what limits it.

## Sections

### 1. Introduction (about 1 page)

- Rubin image quality budget; the active optics system (AOS) sets the optical state from
  four corner wavefront sensors (CWFS).
- The question: do the in-focus science images carry the same optical state? Two uses if
  yes: an independent check of the AOS, and a per-visit optical PSF model.
- Earlier work: the DECam fit (SPIE 2016) and its use in Piff; the moment-based analysis
  of Rubin data by the Italian group **[decide: which paper to cite]**; Rubin studies
  relating corner donuts to ellipticity.
- What is new: a differentiable forward model on the measured intrinsic wavefront (MIW),
  v-mode parameters, about 1,100 visits, and a term-by-term comparison with the CWFS.

### 2. Optical and atmospheric model (about 2 pages)

- Wavefront at a field point: MIW plus the sensitivity matrix times the degrees of
  freedom (DOF), in double Zernikes; Noll 4 to 28.
- MIW: one paragraph and a citation; built from full-array-mode (FAM) triplets.
  **[decide: cite an MIW tech note, or describe it here in an appendix]**
- v-modes: singular value decomposition of the normalized sensitivity matrix. Two bases:
  50 DOF / 34 modes and 22 DOF / 12 modes. Which Zernikes each can produce at the corners
  (Z4 to Z10 fully; Z14, Z15, Z20 to Z28 almost not at all with 22/12).
- Atmosphere: one von Kármán kernel over the focal plane, outer scale 25 m; parameters
  FWHM, g1, g2. It also absorbs tracking error and differential chromatic refraction.
- PSF: Fraunhofer FFT of the pupil, convolved with the kernel and pixel; stamp 24 px,
  oversampling 12.
- Why not analytic moments from Zernike products: accuracy test from `momfit_accuracy`.
  **[decide: keep as a short subsection or drop]**

### 3. Data (about 1.5 pages)

- LSSTCam, 189 science CCDs, CWFS geometry.
- PSF stars from the nightly visit processing; HSM adaptive moments: second (e0, e1, e2),
  third (coma pair M21, M12; trefoil pair M30, M03) and the symmetric fourth (M22).
  Medians in 2 by 2 bins per CCD.
- Visit sets: 926 FAM in-focus visits, 2026-03-15 to 2026-07-13, mostly i band near 70
  deg elevation, taken open loop so with some focus spread; 200 science visits.
- Cut: stars on at least 150 of 189 detectors (removes 47 FAM visits, no science visits).
- CWFS wavefront: Danish fits, version 1.4 sparse and version 1.3 dense; per-corner
  estimate and its error.

### 4. Fit (about 1 page)

- Cost: chi-square over binned moments, 8 moments fitted.
- Two stages: v1 plus atmosphere, then all v-modes. L-BFGS-B with JAX gradients.
- Start from the CWFS projected onto the v-modes **[decide: say how this affects the
  independence of the comparison; a cold-start test is a gap]**.
- Tried and not adopted: MINUIT (same result, slower), regularization on aberrations
  (counter-productive), single-stage fit (same result).
- Cost: median 9 s per visit on one H200 GPU; the August CPU version took about 15
  minutes.

### 5. Results: single visits (about 1.5 pages)

- One representative visit: data, model, difference and scatter for FWHM, ellipticity,
  coma and trefoil whiskers.
- Fit convergence for that visit.
- Corner Zernikes from the fit against the CWFS for the same visit.
- Fit quality over the ensemble: chi-square per degree of freedom, residual scatter per
  moment **[gap: an ensemble residual table per moment]**.

### 6. Results: comparison with the CWFS (about 2.5 pages, the core)

- Corner Zernikes, fit against CWFS, Z4 to Z11, FAM set: Theil-Sen slope, Pearson r,
  Spearman rho, scatter. The gain corrected for CWFS noise.
- Same for science visits.
- v-modes: fit against CWFS per mode; only the first few agree.
- Focus-only fit (v1 plus atmosphere): Z4 at each corner and the atmosphere FWHM against
  the donut blur. Shows the focus agreement comes from FWHM.
- Dependence on choices: 22/12 against 50/34 (cost ratio 2.28, dimensionless, 22/12 over
  50/34); Danish 1.4 sparse against 1.3 dense (final v1 Pearson r 0.42 between the two
  on the same 799 visits, although the starts agree to r 0.95).
- **[gap]** the cross test (swap start and MIW) that separates start dependence from MIW
  dependence; the Z4 and Z7 offsets; the Z16 and Z17 sign.

### 7. Discussion (about 1.5 pages)

- What the moments constrain: focus through FWHM over the focal-plane height map; little
  else independently of the CWFS.
- Degeneracy: many v-mode combinations fit the moments equally well (evidence: start
  dependence, 22/12 against 50/34).
- What else makes the patterns: turbulence that is not common over the field (inside the
  telescope tube, above M3), and the guider result that centroid-motion ellipticity is
  significant. **[decide: how much of the guider study to include; it may be its own
  paper]**
- Time behaviour: patterns persist through a FAM block and change abruptly, with no
  optics change. **[gap: a quantitative version]**
- Limits: one uniform atmosphere kernel; binned medians; MIW errors; CWFS noise.

### 8. Conclusions (half a page)

### Appendices **[decide]**

- A. Moment definitions and the whisker conventions (spin 2, 1 and 3).
- B. Corner response of the 22/12 basis relative to 50/34, by Zernike.
- C. Robust line fits: why Theil-Sen and not Huber for low-correlation ensembles.

## Figures (target 12 to 14)

| # | content | source | exists |
|---|---|---|---|
| 1 | Focal plane with CWFS corners and the 2 by 2 bins | new | no |
| 2 | Model schematic: MIW + v-modes → pupil → FFT → kernel → moments | new | no |
| 3 | v-mode basis: singular values, and corner response 22/12 over 50/34 | `vmode_basis` | partly |
| 4 | One visit, FWHM: data, model, difference, scatter | `fit_vs_cwfs.py` gallery | yes |
| 5 | One visit, ellipticity whiskers, same layout | gallery | yes |
| 6 | One visit, coma and trefoil whiskers | gallery | yes |
| 7 | Convergence of cost and parameters for that visit | talk slide 5 | remake |
| 8 | One visit: corner Zernikes, fit against CWFS | talk slide 11 | remake |
| 9 | Ensemble corner Zernikes Z4 to Z11, FAM, heat maps with Theil-Sen lines | `fit_vs_cwfs.py` | yes |
| 10 | Same for science visits | `fit_vs_cwfs.py` | yes |
| 11 | Slope and r by Zernike: FAM and science, 22/12 and 50/34 | `corner_terms.csv` | new plot |
| 12 | v-modes: fit against CWFS, and r by mode | `fit_vs_cwfs.py` | yes |
| 13 | Focus-only fit: Z4 by corner, v1, atmosphere FWHM against donut blur | talk slide 13 | remake |
| 14 | Danish 1.3 dense against 1.4 sparse: final v1 and cost ratio | study Log | new plot |

Tables: (1) visit sets and cuts; (2) fit parameters and settings; (3) slope, r, rho,
scatter by Zernike and set.

## Decisions for Aaron

1. The thesis above: is the proposed wording right?
2. Headline configuration: 22/12 with Danish 1.4 sparse as the main result, and 50/34 and
   Danish 1.3 dense as comparisons?
3. Run the cross test and settle the Z4/Z7 offsets and Z16/Z17 sign before writing
   section 6, or write around them?
4. Guider and time-dependence material: in this paper, or cited as separate work?
5. Venue: the talk's transcript says the JATIS Rubin image-quality special section had an
   end-of-October 2026 deadline. Is it still open, or is this a regular submission?
6. Authors, and the Rubin publication-board route.
7. How to describe the code's origin (the talk says it was written with an AI agent);
   JATIS/SPIE policy on that needs checking.

## References to collect (unverified)

DECam wavefront PSF fit (SPIE 2016); Piff (Jarvis et al. 2021); HSM (Hirata & Seljak
2003; Mandelbaum et al. 2005); Rubin AOS overview and the SPIE 2026 papers; ts_wep and
Danish; batoid; JAX; the Italian group's Rubin moment paper; Schechter & Levinson 2011 on
misalignment aberration patterns; LSSTCam and Rubin overview papers.
