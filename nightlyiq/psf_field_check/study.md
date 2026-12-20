---
study: psf_field_check
topic: nightlyiq
status: answered
question: Do the psf_field focal-plane fits of PSF shape and size agree with the RubinTV Rapid Analysis per-exposure PSF e1, e2, FWHM and gradient, and with the RubinTV focal-plane maps?
answer: "Yes. Over 141,346 exposures the psf_field model mean e1, e2 matches RubinTV PSF e1, e2 to Spearman rho 0.993, 0.992 with nmad difference 0.003 (dimensionless); FWHM to rho 0.994, nmad 0.009 arcsec; gradient to rho 0.87, nmad 0.023 arcsec. The 20261027 per-CCD Az/El maps match the RubinTV per-star maps."
uses:
  rubintv_metadata: lsstcam@live
  value_added: v1@live
started: 2026-12-19
---

# `psf_field_check`

## Question

Do the value-added `psf_field` focal-plane fits of point-spread function (PSF) shape and
size agree with the RubinTV Rapid Analysis per-exposure `PSF e1`, `PSF e2`, `PSF FWHM`
and `PSF gradient`, and with the RubinTV `psf_shape_azel` focal-plane maps? FWHM is the
full width at half maximum. The `psf_field` definitions are in
`value_added/docs/psf_field.md`.

## Current answer

Yes, for every quantity RubinTV publishes. Over 141,346 exposures held in both
(20250415 to 20261217):

| quantity | units | Pearson r | Spearman rho | median(psf_field − RubinTV) | nmad(psf_field − RubinTV) |
|---|---|---|---|---|---|
| e1, pixel frame | dimensionless | 0.857 | 0.993 | +0.0010 | 0.0028 |
| e2, pixel frame | dimensionless | 0.774 | 0.992 | −0.0005 | 0.0025 |
| FWHM | arcsec | 0.980 | 0.994 | −0.0059 | 0.0086 |
| gradient √(p95² − p05²) | arcsec | 0.873 | 0.869 | −0.0155 | 0.0227 |

The gradient row has n = 110,596, because RubinTV has no `PSF gradient` on the earlier
nights. Pearson r is below Spearman rho because RubinTV takes plain means over all 189
CCDs, and a few bad CCDs pull those means. The `psf_field` fit rejects them with Tukey
weights. Two off-diagonal branches remain. In 0.6% of exposures, mostly 202508 to 202512,
the `psf_field` gradient is much larger than RubinTV's. For the two exposures checked,
20250809 seq 5 and 6, RubinTV's recipe applied to the ConsDB per-CCD rows gives 1.55 and
1.28 arcsec, as `psf_field` does, against 0.67 and 0.47 arcsec in the sidecar. So
there the sidecar used different per-CCD inputs from those now in ConsDB. In 0.3%, 435
of them in 202512, RubinTV's mean FWHM is far above the `psf_field` CCD median.

The four 20261027 exposures (seq 109, 111, 119, 131) show the same e1, e2 and FWHM
patterns in the per-CCD Az/El maps as in the RubinTV per-star panels. The ε model leaves
rms|ε − model| = 0.031 to 0.046 (dimensionless) against mean |ε| = 0.12 to 0.20. The
residual whiskers are tangential along the field edge, which a quadratic cannot follow.

`PSF gradient` follows the size gradient |2·a10| of the T = Ixx + Iyy fit (Spearman rho
0.73) more than its bowl a11 (rho 0.18). It also follows the fit residual rms (rho 0.60)
and overall size a00 (rho 0.49), so it mixes field structure with CCD-to-CCD scatter.

## Log

### 2026-12-19 — psf_field against RubinTV

`code/psf_field_vs_rubintv.py`, run
`output/20261219_psf_field_vs_rubintv/` (`psf_field_vs_rubintv.pdf`, `stats.csv`,
`joined.parquet`). It reads `value_added` `v1@live`, the only build with the `pf_*`
columns, and the `rubintv_metadata` sidecar.

RubinTV definitions, from `rubintv_production` `pipelineRunning.postProcessVisitSummary`:

- `PSF e1`, `PSF e2`: the mean over CCDs of (Ixx − Iyy)/T and 2Ixy/T. These are pixel
  moments from `preliminary_visit_summary`, with no camera Jacobian, no corner cut and no
  rejection.
- `PSF FWHM`: the CCD mean of psfSigma × 2.3548 × the median WCS pixel scale.
- `PSF gradient`: √(p95² − p05²) of the per-CCD FWHM.

The `psf_field` counterparts:

- e1, e2: the ε model averaged over the 181 CCD centres and rotated from Az/El back to
  pixel axes by exp(−2iψ).
- FWHM: `pf_fwhm_p50`.
- gradient: `pf_fwhm_95_05`.

Spearman rho of 0.99 for e1 and e2 also confirms the Az/El rotation sign in the
`psf_field` builder.

The first pass showed Spearman rho 0.62 for e1. The cause was a bug in this script: it
took the `load_night` row index as `seq_num`, which shifts every exposure by one. With
the shift, the RubinTV recipe applied to ConsDB rows reproduces the sidecar exactly on
20260415 (Pearson r = 1.000, n = 619). So on that night ConsDB `ccdvisit1_quicklook` and
RubinTV read the same per-CCD summary statistics. The fix uses the reader's `seq_num` column.

Figures: `figures/psf_field_vs_rubintv_heatmaps.png` (heat maps, all exposures);
`figures/maps_20261027_109.png` (seq 109, per-CCD ε, model, residual, e1, e2 and FWHM
beside the RubinTV page).
