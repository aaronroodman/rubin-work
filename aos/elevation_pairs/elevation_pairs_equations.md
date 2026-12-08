# Elevation pairs: the DOF equations

> **Status:** draft for Aaron's review · **Last updated:** 2026-12-08 · **Kind:** derivation:
> Aaron's handwritten page 1 (`elevation_pairs_equations.jpg`), transcribed, with Claude's review

DOF = degree of freedom; LUT = look-up table; OPD = optical path difference; SVD = the
sensitivity-matrix inversion that turns a wavefront into DOF; PID = the MTAOS controller.

## 1. Page 1, transcribed

Indices: `i` = DOF, `j` = Zernike, `m` = image (visit) number.

Definitions:

```
Deviation_j     = OPD_j − Intrinsic_j
δDOF_i          = SVD(−Deviation_j)    the minus sign accounts for the difference between
                                        the measured optical state and the correction
Tweak_i^m       = PID(δDOF_i)
TRIM_i^(m+1)    = TRIM_i^m + Tweak_i^m
DOF_i^m         = LUT_i^m + TRIM_i^m                  (applied)
DOF_i^m         = LUT_i^m + TRIM_i^m + δDOF_i^m       (ideal)
```

Pairs:

- Take two visits `m`, `m+1` at elevations `El^m` and `El^(m+1)`.
- We want the change in `DOF_i` between these visits as it would be with the nominal
  `LUT_i(El^m)` and `LUT_i(El^(m+1))`:

```
ΔDOF_i / ΔEl = [ (DOF_i^(m+1) − DOF_i^m) − (LUT_i^(m+1) − LUT_i^m) ] / (El^(m+1) − El^m)
               (with the LUT here the nominal ones)
```

Formula for `DOF_i^m`:

```
δDOF_i^m = SVD(−Deviation_j^m)
DOF_i^m  = LUT_i^m + TRIM_i^m + δDOF_i^m        and likewise for m+1
```

## 2. Review

### 2.1 What follows directly

Put the ideal DOF into the pair formula. Write `LUT_used` for the LUT applied and `LUT_nom` for
the nominal one (ts_config_mttcs v0.24.2, LUT v23):

```
ΔDOF_i = Δ(LUT_used − LUT_nom)_i + ΔTRIM_i + ΔδDOF_i
       = ΔdLUT_i + ΔTRIM_i + ΔδDOF_i
```

`dLUT` is the value_added `dlut_dof0..9`. It is zero from 2026-01 on, so for those nights
this is `ΔTRIM + ΔδDOF`. I agree with this step. Two remarks:

- The PID does not enter. The ideal DOF uses the Trim that was in place at visit `m`, whatever
  the gain and latency. The Tweak and PID lines are not needed for the pairs.
- `dLUT` is non-zero only in the 10 hexapod DOF. The mirror LUT has not changed since
  LSSTCam began, so its `dLUT` is zero.

### 2.2 The sign inside SVD

`SVD(−Deviation)` is right if SVD inverts the *true* response of the deviation to a DOF
change. Write that response as `Deviation = A · (DOF_applied − DOF_ideal)`. Then
`δDOF = DOF_ideal − DOF_applied = A⁺ · (−Deviation)`, which is page 1 with `SVD = A⁺`.

Our code computes `R(Dev) = S⁺ · Dev` with the sensitivity matrix `S` (`fitted_smatrix
sparse_with22`, 12 modes; the ts_ofc matrix has the same sign). So everything rests on
whether `A = +S` or `A = −S`:

- If `A = +S`, then `δDOF = −R(Dev)` and the ideal DOF is `LUT + Trim − R(Dev)`. This is the
  repo convention: optical state = Trim − Deviation (`rubinwork/open_loop.py`). The bounce
  and pairs plot its negative, `dmt = Deviation − Trim`.
- If `A = −S`, then `δDOF = +R(Dev)` and the ideal DOF is `LUT + Trim + R(Dev)`.

Two direct measurements of `A`:

- **Trim ladders.** In `smatrix/ladder_slopes` the Trim was stepped on purpose on 84
  ladders. In every DOF group, measured slope / S slope = −1 (dimensionless). Camera dz:
  measured DZ(1,4) = +0.0158 µm of wavefront per µm of Trim dof5; S gives −0.0159.
- **BLOCK-T539, 20260513.** This is the check behind `MEASURED_SIGN = −1` in thermal_focus.
  The AOS answered a +3.87 µm focus error (Z4, µm of wavefront) with a −119.7 µm camera dz
  move. S says +dz gives −Z4, so `R(+Z4)` is a negative dz: the move had the *same* sign as
  `R(Dev)`. A −119.7 µm dz move lowers Z4 only if `A = −S` (by about 1.9 µm of
  wavefront). The repo read this as "the command opposes the measured Z4". That is true in
  wavefront sign, but once Z4 is taken through S into DOF, the command has the sign of
  `R(Dev)`.

Both give `A = −S`. With page 1 as written, our code then needs `δDOF = +R(Dev)`:

```
ΔDOF_i = ΔdLUT_i + ΔTRIM_i + ΔR(Dev)_i
```

Whether the cause is the sign of our wavefronts relative to the S convention or the DOF sign
does not matter for the formula: it is what our code must compute.

Effect on past results:

- **Bounce.** The Trim is fixed, so the measured change is `ΔR(Dev)` under either sign.
  Unchanged.
- **Pairs on v23 nights.** These use `R(Dev) − Trim`. The Trim sign is reversed, but over a
  5 min pair `ΔTRIM` is small, at most about 50 µm in Cam_dy over 70→30 deg. Little change.
- **With dLUT.** `dLUT` is mm-level before 2026-01, so here the sign is decisive.

### 2.3 What the 12 modes can see

`R(Dev)` has no component outside the 12-mode subspace. The ideal-DOF formula fills the rest
from the applied DOF, with nothing measured. So the invisible part of `ΔDOF` is the invisible
part of `ΔdLUT + ΔTRIM`, which is set by the LUT and Trim in use and not by the optics:

- **v23 nights.** `dLUT = 0`, and the Tweaks come from the SVD, so the Trim lies nearly in the
  measured subspace. The invisible part is small.
- **Old-LUT nights.** `dLUT` has mm-level x and y terms that vary with elevation and lie
  mostly outside the subspace. They enter `ΔDOF` unmeasured.
- **The bounce.** It sees only `ΔR(Dev)`.

So the two epochs and the bounce compare like for like only in the measured part. Let
`Π = R · S` be the projector onto the DOF combinations the 12 modes see. It does not treat
`dLUT` as a wavefront. It is a projection in DOF space: `Π x` is what the recovery would
report for a hexapod offset `x`. For example, Π of a pure 1 µm Cam_dy is 0.857 µm Cam_dy plus
0.138 µm M2_dy. Since `Π R = R`:

```
Π ΔDOF_i = [Π (ΔdLUT + ΔTRIM)]_i + ΔR(Dev)_i
```

### 2.4 Smaller points

- **Trim timing.** `TRIM^m` must be the Trim in place during visit `m`'s exposure. The T539
  sequence showed an n → n+2 latency between a measurement and its move. I have not checked
  which time the value_added `dof0..49` refer to.
- **Not only elevation.** The nominal LUT also depends on rotator angle, azimuth, temperature
  and filter. `dLUT` uses each visit's own inputs, so this is handled, but the slope in
  elevation absorbs any rotator change within a pair.

## 3. Against what was run

| form computed | in page-1 terms | verdict |
|---|---|---|
| `R(Dev) − Trim` (bounce; pairs, v23 nights only) | −(Trim + δDOF) with `A = +S` | the Trim sign is reversed; the effect is small (2.2) |
| `Trim + dLUT − R(Dev)` (run `dlut_all`) | page 1 with `A = +S`, no Π | wrong sign of `R(Dev)` (2.2), unmeasured part kept (2.3) |
| `Trim − Π dLUT − R(Dev)` (handoff fix 2) | no derivation; picked because it matched the data | drop |
| `R(Dev) + Π (Trim + dLUT)` | page 1 with `A = −S`, plus Π | what 2.2 and 2.3 derive |

The third form is minus the fourth, apart from the sign of the small Trim term. That is why
both matched the data. The fourth stands on the ladders and on T539, not on the pairs.

## 4. Questions for Aaron

1. Does the SVD on page 1 invert the true response, so that its sign is fixed by measurement?
   Or did you mean ts_ofc's matrix as it is?
2. Do the ladders and T539, read through S, settle `A = −S` for you? If so, the repo's
   Trim − Deviation has the Trim sign reversed. That reaches `rubinwork/open_loop.py`, the
   value_added `_olr` columns and thermal_focus `MEASURED_SIGN`. I would not change those
   without your OK.
3. On T539: was the +3.87 µm focus error Z4 of OPD − intrinsic in our sign convention, and
   did the next visits show less defocus? The argument in 2.2 assumes both.
4. Should we compare only the measured part, `Π ΔDOF`? Or keep the full `ΔDOF` and accept that
   old-LUT nights carry an unmeasured term?
5. Should I check the Trim timing (2.4) before the next run?
