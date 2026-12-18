# TPOINT and the Rubin pointing model

> **Status:** current · **Last updated:** 2026-12-18 · **Kind:** reference (pointing model)

How a TPOINT pointing model is defined, how TCSpk applies it, and how the Rubin Simonyi
Telescope's pointing component (MTPtg) and Active Optics System (AOS) use it. Term
formulas are from the TPOINT manual (`astrometry/tpoint.pdf`, section 8). The Rubin
details are from the ts_pointing_common source, the Engineering Facility Database (EFD)
and the measurements in [`../lut_v24_pointing/study.md`](../lut_v24_pointing/study.md).

## Cross-elevation

Cross-elevation is the direction on the sky perpendicular to elevation: horizontal, along
a line of constant elevation. It is the azimuth direction measured as an angle on the
sky, not as a change in the azimuth coordinate.

The two differ by cos E. Lines of azimuth converge at the zenith, so a change ΔA in the
azimuth reading moves the pointing on the sky by ΔA·cos E. At an elevation of 60 deg,
1 arcsec of ΔA is 0.5 arcsec on the sky; near the zenith a large ΔA is a small shift.

TPOINT calls the cross-elevation correction ΔS = ΔA·cos E. It is the quantity that has the
same size on the detector at any elevation. Here, the collimation offset ca is a
cross-elevation offset, ce an elevation offset, and CA a cross-elevation constant
(ΔA = −CA·sec E, so ΔA·cos E = −CA at every elevation).

## TPOINT

TPOINT is Patrick Wallace's package for fitting telescope pointing models. A model is a
short list of named terms. Each term is a coefficient in arcsec times a fixed function of
the telescope position, giving corrections in azimuth (ΔA) and elevation (ΔE). The
coefficients are fit by least squares to a pointing run: stars whose true positions are
known, logged with the encoder readings at which each was centred.

The corrections are added to an imperfect encoder reading to give the true pointing. To
point at a target, the control system subtracts them from the desired position before
commanding the mount.

The core altitude-azimuth terms [arcsec]:

| term | meaning | ΔA | ΔE |
|---|---|---|---|
| IA | azimuth index (encoder zero point) | −IA | |
| IE | elevation index | | +IE |
| CA | left-right collimation: optical axis not perpendicular to the elevation axis | −CA sec E | |
| NPAE | azimuth and elevation axes not perpendicular | −NPAE tan E | |
| AN | azimuth axis tilted north-south | −AN sin A tan E | −AN cos A |
| AW | azimuth axis tilted east-west | −AW cos A tan E | +AW sin A |
| TF | tube flexure, ΔZ = TF sin Z | | −TF cos E |

On the sky, CA is a constant cross-elevation shift, IA a cross-elevation shift
proportional to cos E, IE a constant elevation shift and TF an elevation shift
proportional to cos E. Azimuth A is zero at north and 90 deg at east.

Other term families:

- harmonics, H… (for example HECE: an elevation correction proportional to cos E);
- polynomials, P…;
- auxiliary-reading terms, A…: fit to an external number logged with each observation,
  such as a temperature or a rotator angle;
- POX and POY: an off-axis pointing reference.

## TCSpk

TCSpk is Wallace's telescope-control kernel. It applies the same model TPOINT fits.

- `tcsIntpm` reads a TPOINT model file.
- `tcsPup` evaluates the model every fast cycle, from the mount position and an array of
  auxiliary readings.
- `tcsTrack` turns the target, the pointing origin and two adjustments, `ga`
  (cross-elevation) and `gb` (elevation), into mount demands.

## Rubin's pointing component, MTPtg

MTPtg is ts_pointing_common v3.5.0 (Observatory Sciences Ltd; private repository
`lsst-ts/ts_pointing_common`). The TCSpk and TPOINT libraries are not in the repository.

Model and pointing data:

- `cmd_pointLoadModel` loads a model file, in the format of `src/data/mt.mod`: a caption
  line, a `T` line, then one `TERM value` per line, ending with `END`.
- `logevent_pointingModel` publishes the model in force: term names and values with σ.
  Deduplicate these events by time, not by value, or a reverted model is missed.
- `cmd_pointNewFile`, `cmd_pointAddData` and `cmd_pointCloseFile` write a TPOINT input
  file (for example `MT_point_file_20260217T004016.dat`) for an offline fit.
- A newly loaded model did not change the mount demand while the telescope was
  stationary. A reload during tracking has not been tested.

The model in force is the 2026-02-17 fit [arcsec]:

| IA | IE | CA | AN | AW | TF |
|---|---|---|---|---|---|
| −4.62 | −171.13 | +41.26 | +2.40 | +31.13 | −46.13 |

Earlier models: November 2025 used elevation harmonics (HESE, HECE, HSCE and others);
December 2025 tried rotator terms, then reverted them; a 2026-06-11 refit of IA and IE was
reverted after 3 hours.

The December 2025 rotator terms are TPOINT polynomials with R, the rotator angle, as a
variable: PSR1 and PSR2 (left-right shift proportional to R and R²), PZR1 and PZR2 (zenith
distance), PER1 to PER3, PEE1R1 to PEE3R3 (elevation in E^i R^j), PAR1, PAR2 and PAE1R1
(azimuth). R is not among the polynomial variables in the v21.8 (2016) manual, but the
kernel accepted the models: MTPtg posts `logevent_pointingModel` only after `tcsIntpm`
succeeds. Loads [UTC]:

- 2025-12-09 01:36 and 03:30, a 22-term model, about 4 minutes each;
- 2025-12-10 06:27 to 06:46, an 11-term model (IA, IE, NPAE, CA, PSR1, PSR2, AN, AW, TF,
  PZR1, PZR2) loaded three times with the signs of PSR1 (±96.35) and PZR1 (±63.12)
  flipped.

No plate-solved exposure was taken while any of them was loaded, so their effect is
unmeasured.

R is a Rubin addition to TCSpk, not part of Wallace's TPOINT: lsst-ts/tcspk_source_lsst_161203
(private) PR #1, "Add rotator term in the pointing model", merged 2025-12-04, changes
`trmgen.c` (R accepted as an input variable of P and H terms) and `ptermg.c` (its value).
`ptermg.c` sets `w = auxil[0]*DPI2/180.0` with `DPI2` = π/2, so R is the rotator angle in
degrees times π/360: half the angle in radians. For a polynomial that only rescales the
coefficient (PSR1 per half-radian); for a harmonic, HSSR is sin(R/2), not sin(R). Check
with the author before fitting R terms. The EFD truncates `pointingModelTermValues` at 127 characters, so the
22-term coefficients are not recoverable from it.

Offsets on top of the model (`src/c++/kernel/fast_process.cpp`):

- `ga = uca + hca + gca` and `gb = uce + hce + gce` [arcsec, converted to rad] go to
  `tcsTrack`:
  - `uca`, `uce`: `cmd_collOffset` with `num` = 0, absolute; MTAOS sets these;
  - `hca`, `hce`: `cmd_collOffset` with `num` = 1, handset offsets, cumulative;
  - `gca`, `gce`: guider corrections.
- `cmd_poriginOffset` sets the pointing origin [mm on the focal plane]. MTAOS sends it, but
  always as (0, 0).
- `aux[0]`, the rotator angle [deg] (the fixed position when the rotator is fixed), goes
  to `tcsPup` as auxiliary reading 1, so model terms can depend on the rotator angle with
  no code change. MTPtg never reads the term names: `cmd_pointLoadModel` passes the file
  to `tcsIntpm` (`src/c++/kernel/pointLoadModel_command.cpp`), and TCSpk evaluates every
  term.

Signs, measured on sky (2026-12-17):

- a collimation offset ca acts exactly as an increase of CA, and ce as an increase of IE;
- in TMA mount coordinates (azimuth north through east), every azimuth term acts with ΔA
  as an increase in azimuth.

From the term formulas, term changes act as the collimation offset
ca = ΔCA + ΔIA cos E + ΔNPAE sin E and ce = ΔIE − ΔTF cos E.

## The AOS pointing correction

After each correction, MTAOS sends MTPtg the collimation offset
(ca, ce) = 20 arcsec/mm × Mᵀ·Trim:

- M is the 50 × 2 `pointing_correction_matrix` in ts_config_mttcs
  `MTAOS/v14/_init.yaml`; only the M2 and Camera hexapod dx, dy, Rx and Ry degrees of
  freedom (DOF) enter;
- it uses the AOS Trim only, not the hexapod look-up table (LUT);
- it has run since 2026-05-21, with signs set on sky on 2026-06-01.

The TPOINT model therefore absorbs the pointing effect of the LUT and of unmodelled
flexure. A LUT change ΔLUT moves the pointing by Mᵀ·ΔLUT, which only the model can take
up. A LUT that depends on rotator angle gives pointing that depends on rotator angle,
which the altitude-azimuth terms cannot fit. It can be carried by auxiliary-reading terms
on the rotator angle, or by MTAOS sending the collimation offset from
Trim + (LUT − LUT_v23) instead of the Trim alone.

Not yet verified: the TPOINT syntax for rotator-angle terms, the definitions of the
December 2025 R-terms, and whether the handset offsets are used in normal operation.
