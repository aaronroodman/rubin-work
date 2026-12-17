---
study: lut_v24_pointing
topic: astrometry
status: active
question: What TPOINT pointing-model change absorbs the v23 -> v24 hexapod LUT pointing change, and what pointing error is left?
answer: 'No standard (azimuth-elevation) TPOINT change absorbs it: the v24 pointing change is mostly rotator-dependent, and elevation-only terms leave 20.0 arcsec rms in ca and 5.2 in ce (visit-weighted). Ten rotator-term shapes per axis would leave 0.5 and 0.6 arcsec.'
uses:
  lut_astrometry: v24-cells-extrap140@20261217
started: 2026-12-17
---

# `lut_v24_pointing`

## Question

What TPOINT pointing-model change absorbs the v23 -> v24 hexapod LUT pointing change, and what pointing error is left?

## Current answer

No standard (azimuth-elevation) TPOINT change absorbs it: the v24 pointing change is mostly rotator-dependent, and elevation-only terms leave 20.0 arcsec rms in ca and 5.2 in ce (visit-weighted). Ten rotator-term shapes per axis would leave 0.5 and 0.6 arcsec.

## Log

### 2026-12-17 — started

Study created.

### 2026-12-17 — how closed-loop pointing works, check (b), elevation-only fit

**Closed-loop pointing.** MTAOS (ts_mtaos v0.32.0) sends the Trim's pointing to MTPtg
(ts_pointing_common v3.5.0) after each correction as `collOffset` (ca, ce) = 20 arcsec/mm
× Mᵀ·Trim, with M the 50x2 `pointing_correction_matrix` in ts_config_mttcs `MTAOS/v14/_init.yaml`
and only M2 and Camera dx, dy, Rx, Ry used. It does not use the LUT. Live since 2026-05-21;
signs set on sky 2026-06-01 (the deployed M is the negative of Josh's). The TPOINT model is
IA, IE, CA, AN, AW, TF (IA, IE refit 2026-06-11; the rest 2026-02-17, before collOffset).
So the pointing residual is M·(LUT + sag) + mount terms − TPOINT, whatever the Trim does,
and v24 changes it by M·ΔLUT: that is what the model must absorb.

**Check (b)** (run `20261217_colloffset_check`): 26,797 science visits on the v23 LUT,
2026-06-01 to 2026-12-16. The EFD collOffset equals 20·Mᵀ·Trim exactly (median and nMAD of
the difference 0.000 arcsec, n = 26,796). Binned in (El, Rot), the Trim's collOffset against
the ΔLUT pointing: ca Pearson r = +0.939, Spearman rho = +0.941, residual nMAD 12.3 arcsec
after a −6.9 arcsec constant; ce Pearson r = +0.124, Spearman rho = +0.108, nMAD 7.4 arcsec
after +72.4 arcsec (n = 151 bins). The ce constant is the Camera dy Trim (about −3.5 mm);
the Trim carries the rest of ce in Camera dy and M2 dy, Rx, which are nearly degenerate in the
wavefront but not in pointing, so the ΔLUT's ce need not match it.

![Trim collOffset vs ΔLUT pointing](figures/colloffset_check.png)

**Elevation-only fit** (run `20261217_el_only_fit`), weighted least squares (the ΔLUT is a
model, not data), rms before -> after [arcsec], visit weights:

| shapes | ca | ce |
|---|---|---|
| (1, cos E): CA, IA; IE, TF | 20.9 -> 20.0 | 9.7 -> 5.2 |
| + sin E (NPAE) | 20.9 -> 20.0 | 9.7 -> 5.2 |
| + cos nE, sin nE, n = 2, 3 | 20.9 -> 19.9 | 9.7 -> 5.2 |
| (1, cos E) x (1, sin R, cos R, sin 2R, cos 2R) | 20.9 -> 0.5 | 9.7 -> 0.6 |

![ΔLUT pointing and what is left](figures/el_only_fit.png)

Options: (1) rotator terms in the TPOINT model, if MTPtg passes the rotator angle to them;
(2) MTAOS adds the ΔLUT to the DOF it sends as collOffset, Mᵀ·(Trim + LUT − LUT_v23), which
is exact and needs no model refit but changes ts_mtaos; (3) a TPOINT refit on sky after v24.

The `pointing_model_delta` product waits for the TPOINT term definitions and the sign
relation between `collOffset` and the terms (Aaron is asking for the manual); without them
the fitted shapes cannot be written as term values. Next: with the manual, build it for the
term set chosen, with a candidate model file.
