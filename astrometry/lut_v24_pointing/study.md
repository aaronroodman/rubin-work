---
study: lut_v24_pointing
topic: astrometry
status: active
question: What TPOINT pointing-model change absorbs the v23 -> v24 hexapod LUT pointing change, and what pointing error is left?
answer: 'Without rotator terms, the best change is ΔIA +14.4, ΔIE −2.1, ΔCA −1.2, ΔTF +12.0 arcsec (visit-weighted; collOffset ca acts as +CA, ce as +IE, measured on sky), but it leaves 20.1 arcsec rms in ca and 5.6 in ce: the v24 change is mostly rotator-dependent. Rotator terms would leave about 0.5.'
uses:
  lut_astrometry: v24-cells-extrap140@20261217
started: 2026-12-17
---

# `lut_v24_pointing`

## Question

What TPOINT pointing-model change absorbs the v23 -> v24 hexapod LUT pointing change, and what pointing error is left?

## Current answer

Without rotator terms, the best change is ΔIA +14.4, ΔIE −2.1, ΔCA −1.2, ΔTF +12.0 arcsec (visit-weighted; collOffset ca acts as +CA, ce as +IE, measured on sky), but it leaves 20.1 arcsec rms in ca and 5.6 in ce: the v24 change is mostly rotator-dependent. Rotator terms would leave about 0.5.

## Log

### 2026-12-19 — collOffset match used TAI as UTC: answer unaffected

`code/colloffset_check.py` read the value-added `obs_start`, which is TAI, as UTC, so each
visit was matched to the `collOffset` in force 37 s after its start. Fixed in `d4398f0`
(TAI → UTC, and the EFD window starts 2 h early); run `20261219_colloffset_check`.

What it changed: only the per-visit EFD `collOffset` match (`ca_efd`, `ce_efd`). The
match moved on 7,623 of 28,320 visits (count), by a median 1.7 arcsec (max 34 arcsec in ca,
66 arcsec in ce). With it fixed, the EFD `collOffset` differs from 20·Mᵀ·Trim by more than
0.01 arcsec on 0.42 % of visits, against 26.8 % before (both medians and nMADs 0.000 arcsec).

What it did not change: everything the answer and the reports use. The binned Trim
`collOffset` and the ΔLUT pointing are identical in all 151 bins of the 2026-12-17 run (max
difference 0 arcsec); `el_only_fit` takes only the bin visit counts, `pointing_report` only
the Trim and ΔLUT columns, and `pointing_model_delta` its weights from the value-added
database. The sign scripts and the report read EFD times only. The printed binned fit now
gives ca Pearson r +0.933 over 156 bins against +0.939 over 151, because the value-added
database holds 28,322 visits for 20260601–20261216 against 26,797 on 2026-12-17, not because
of the fix. No rerun of the pointing-model delta or the report is needed.

### 2026-12-17 — started

Study created.

### 2026-12-17 — how closed-loop pointing works, check (b), elevation-only fit

**Closed-loop pointing.** MTAOS (ts_mtaos v0.32.0) sends the Trim's pointing to MTPtg
(ts_pointing_common v3.5.0) after each correction as `collOffset` (ca, ce) = 20 arcsec/mm
× Mᵀ·Trim, with M the 50x2 `pointing_correction_matrix` in ts_config_mttcs `MTAOS/v14/_init.yaml`
and only M2 and Camera dx, dy, Rx, Ry used. It does not use the LUT. Live since 2026-05-21;
signs set on sky 2026-06-01 (the deployed M is the negative of Josh's). The TPOINT model is
IA, IE, CA, AN, AW, TF, fit 2026-02-17, before collOffset (an IA, IE refit loaded
2026-06-11 22:01 UTC was reverted at 2026-06-12 00:52 UTC).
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

The `pointing_model_delta` product waited for the TPOINT term definitions and the sign
relation between `collOffset` and the terms; see the next entry.

### 2026-12-17 — signs and revised TPOINT terms (no rotator terms)

Sources: the TPOINT manual (`astrometry/tpoint.pdf`, section 8) and ts_pointing_common
`fast_process.cpp`. collOffset sets `uca_`, `uce_`; TCSpk gets them as the tcsTrack
guiding adjustments `ga = uca + hca + gca`, `gb = uce + hce + gce`. The fast loop passes
the rotator angle [deg] to the model as auxiliary reading 1 (`aux[0]`), so rotator terms
are possible as auxiliary-reading terms.

Signs, measured on sky:

- collOffset steps during tracking (run `20261217_sign_calibration`, 3 clean events of 250):
  mount demand step per unit Δca +0.998 in Az·cos E, per unit Δce −0.999 in El
  (dimensionless). The model reloads that change only IA or IE happened with the telescope
  stationary, so the term signs cannot come from them.
- MTPtg.mountStatus encoder position minus the observed place of its RA/Dec (FK5 J2000,
  astropy with refraction), 442 tracking samples, 2026-12-15 to 17 (run
  `20261217_sign_from_mountstatus`). Fitted vs predicted for mount offset = −(TPOINT
  correction), with the manual's ΔA in the increasing-azimuth sense: CA +40.1 vs +41.3,
  AW cos A sin E +29.1 vs +31.1, AW sin A in El −26.6 vs −31.1, AN cos A +4.8 vs +2.4,
  ce gain −1.10 vs −1, El constant (−IE) +184.8 vs +171.1 (arcsec; gain dimensionless).
  Residual nMAD 8.0 arcsec (cross-el), 5.7 arcsec (El). TF does not match (cos E −1.7 vs
  −46.1): over El 20–85 deg it is degenerate with the constant and the free refraction
  (cot E) term, and handset and guider offsets are not in the data. The ca gain (+0.48) is degenerate with the CA constant here; the steps fix it.
- So **ca acts as +CA and ce as +IE**. From the TPOINT formulas, a term change acts as the
  collOffset ca = ΔCA + ΔIA cos E + ΔNPAE sin E, ce = ΔIE − ΔTF cos E.

**Rejected:** my first reading of the manual's "left" (ΔA positive toward decreasing azimuth)
gave ca = −CA. The mountStatus fit contradicts it in every azimuth term (CA, AW).

Product `pointing_model_delta` 20261217 (fit to `lut_astrometry v24-cells-extrap140`):

| variant | ΔIA | ΔIE | ΔCA | ΔNPAE | ΔTF | rms ca before -> after | rms ce before -> after |
|---|---|---|---|---|---|---|---|
| `v24-el4-visits` | +14.39 | −2.05 | −1.17 | | +12.04 | 21.1 -> 20.1 | 10.0 -> 5.6 |
| `v24-el4-uniform` | +17.17 | −7.25 | −3.10 | | +8.29 | 25.0 -> 23.7 | 14.7 -> 8.2 |
| `v24-el5-visits` | +15.17 | −2.05 | −2.55 | +1.18 | +12.04 | 21.1 -> 20.1 | 10.0 -> 5.6 |

All in arcsec; rms weighted as the variant. New model (`v24-el4-visits`, file
`pointing_model.mod` in the build): IA +9.77, IE −173.18, CA +40.08, AN +2.40, AW +31.13,
TF −34.09 arcsec (current: IA −4.62, IE −171.13, CA +41.26, TF −46.13). Builds rebuilt in
place after correcting the current model (first taken as the reverted 2026-06-11 one). The constants (ΔIE, ΔCA) depend on the weighting because the rotator-
dependent part is left in; they are also the terms IA/IE refits set each night anyway.

Next: rotator terms through auxiliary reading 1 (manual section 8: auxiliary and
polynomial terms), as a `pointing_model_delta` variant.

### 2026-12-17 — report for the pointing team

Run `20261217_pointing_report` (`code/pointing_report.py`): `lut_v24_pointing_model.pdf`,
12 pages, written for Tiago. It covers the closed-loop pointing scheme, the batoid
pointing change and its check against the MTAOS matrix, the v23 collOffsets, the sign
measurements (with one collOffset step and the mountStatus fit against both sign choices:
cross-el nMAD 14.7 arcsec adopted vs 28.7 reversed, elevation 5.7 vs 23.7), the revised
terms, the residual maps and the rotator-term option.
