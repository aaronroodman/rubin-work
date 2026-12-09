# smatrix — AOS double-Zernike sensitivity matrix

Compute the Rubin AOS **double-Zernike (DZ) sensitivity matrix** with
`batoid_rubin`, and compare it to the matrix shipped in `ts_ofc`.

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [full_modes](full_modes/study.md) | done | 2026-09-07 | M1M3 modes stay active well past 20: cumulative wavefront variance reaches 90% (dimensionless) only by mode about 99; M2 reaches it by about 36. B52 is 96% m=0 (dimensionless, power fraction) and drives Z4, Z11 and Z22, and is not in the AOS set. |
| [ladder_slopes](ladder_slopes/study.md) | active | 2026-12-09 | Yes for the hexapods and most bending modes, in both d14s (vs sparse_with22) and d13 (vs dense21): median full-covariance gain 1.07 and 1.02, with a per-ladder noise model (T614 OGK shape, ladder amplitude, drift modes) giving median chi2/dof 1.3 and 1.2. M1M3 B3, B6, B7 respond 1.5-1.85x the prediction in both processings, so it is not a fit-set effect. A Trim step d changes the wavefront by -S d. |
| [normalization](normalization/study.md) | done | 2026-09-07 | Yes: rebuilt weights match v13 to < 0.1% (relative), but only with f_j computed over Noll Z4 to Z22. The canonical weights are the ones stored in the v13 OFC config; read them, do not recompute. |
| [ofc_reproduction](ofc_reproduction/study.md) | active | 2026-11-09 | Yes: 50 of 50 DOF agree with \|corr\| > 0.999 (dimensionless), RMS ratio 1.000 and the same sign; max residual 0.11 µm of wavefront, relative residual < 0.2% for every DOF. It needs ZCS, both bending-mode flips, degree angle units and a sign patch on dy and Ry. |
| [regularized_inversion](regularized_inversion/study.md) | active | 2026-10-19 | The range penalty B makes the recovery feasible for 0.0012 to 0.0052 arcsec of FWHM on 5 of 6 bounce legs (3% to 9% of the truncated residual); the OIC needs about 2.24 times more wavefront residual (dimensionless, OIC over RBR; median inflation 2.77 against 1.31) for the same range compliance. |
| [sparse_fit](sparse_fit/study.md) | answered | 2026-11-20 | Piece 1: primary-only observability loses nothing for 22 DOF / 12 v-modes (min 0.99, dimensionless). Piece 2: the sparse Smatrix must come from Danish-fitted ray-traced responses (in-focus rows miss by 0.07 rigid body to 1.0-1.8 for B11-B20, relative); a side-averaged field model at kmax 30 predicts held-out FAM and CWFS responses to 0.016-0.035 relative (prod), and matches v13 rigid-body columns to cosine 0.971-1.000 after the dy/Ry sign fix. The matrices are the fitted_smatrix product; piece 3 continues in aos/miw_smatrix_consistency. |
| [vmode](vmode/study.md) | done | 2026-11-13 | Reference diagnostics: StateEstimator and build_ofc_svd agree exactly on the matched full slab (max \|delta\| 0 for weights, singular values and N·V; \|cos\| = 1.0000000000 per mode, dimensionless) for both the 22/12 and 50/34 schemes. |

<!-- END generated -->

## Matrix definition
Shape `(31, 29, 50)` = (field-Zernike k, pupil-Zernike j, DOF), units
**µm wavefront per µm or deg of DOF**. Field radius 1.75°, pupil ε=0.61,
`jmax=28`, `kmax=30`. This reproduces the ts_ofc generator
`lsst.ts.ofc.scripts.generate_sensitivity_matrix` (same `double_zernike`
helper and sampling), except for the tilt units: the ts_ofc generator leaves
batoid_rubin's `dof_angle_units` at its arcsec default, while the shipped
matrix, and this build, are per deg.

## DOF ordering (length 50)
| idx | DOF | unit |
|----|----|----|
| 0-2 | M2 dz, dx, dy | µm |
| 3-4 | M2 Rx, Ry | deg |
| 5-7 | Cam dz, dx, dy | µm |
| 8-9 | Cam Rx, Ry | deg |
| 10-29 | M1M3 bending modes 0..19 | µm |
| 30-49 | M2 bending modes 0..19 | µm |

## Convention
`LSSTBuilder` is configured to reproduce the OFC-shipped matrix **exactly**
(see `docs/conventions.md`): **ZCS**, `flip_m1m3_bending_modes=True`,
`flip_m2_bending_modes=True`, `dof_angle_units="degree"`, `use_*_modes=None`
(bend.yaml AOS mode set). One extra convention detail: batoid_rubin's ZCS
differs from the OFC matrix by a sign on the **y-translation (dy) and y-tip/tilt
(Ry)** of M2 and camera, so those 4 DOF columns are sign-flipped
(`OFC_Y_SIGN_FLIP`) — an open question for Josh/Guillem (see docs/conventions.md).

## Data
Uses the pre-downloaded batoid_rubin data at
`/sdf/group/rubin/u/roodman/LSST/packages/batoid_rubin_data/`
(subdirs `fea_legacy/` and `bend/`). Override with `--data-dir` or
`$BATOID_RUBIN_DATA_DIR`. The `bend` dataset ships 20 M1M3 + 20 M2 modes,
so this is already the "full mirror" set at the standard 50 DOF; expanding
to more modes is just widening `use_m1m3_modes` / `use_m2_modes` and `NDOF`.

## Run
```bash
cd code
python compute_smatrix.py --band r      # -> ../output/smatrix_dz_31_29_50_r_ocs_flipfalse.{npy,fits}
python compare_ofc.py     --band r      # compares against ts_ofc matrix
```
`compare_ofc.py` finds the OFC matrix from an installed `lsst.ts.ofc`, or
falls back to fetching it from the ts_ofc GitHub repo.
`plot_comparison.py` writes `output/smatrix_ofc_comparison_<band>.png`.

## Results (band r, vs ts_ofc `develop`)
Report `output/compare_ofc_r.txt`; plots:
- `smatrix_ofc_comparison_r.png` — per-DOF corr + rms ratio
- `smatrix_ofc_fieldconst_r.png` — field-constant pupil-Zernike × DOF heatmaps
- `smatrix_ofc_examples_r.png`   — full 31×29 DZ maps ours/OFC/diff, sample DOF
- `smatrix_ofc_residual_r.png`   — per-DOF residual after global sign

**All 50/50 DOF agree with OFC to |corr| > 0.999, rms ratio 1.000, and the same
sign (ours = +OFC).** Max residual **0.11 µm**, confined to the very-high-leverage
tip/tilt DOF (M2/Cam Rx,Ry, ~300 µm/deg → ~3×10⁻⁴ relative); **relative residual
is < 0.2% for every DOF.** Getting the sign right required ZCS (hexapod),
bending-mode flips, and the y-axis (dy, Ry) sign patch — see `docs/conventions.md`.

### Three gotchas that had to be matched
1. **Mode selection.** The `bend` dataset stores **30** raw SVD modes per mirror;
   the AOS uses a curated 20 given by `bend.yaml`: M1M3 = [0..18, **26**], M2 =
   [0..16, **25, 26, 27**]. Passing `use_*_modes=None` reads this (what OFC does).
   Forcing `range(20)` instead put the *wrong* physical modes at the top and was
   the sole cause of an initial 4-DOF mismatch (M1M3 B20, M2 B18/B19/B20).
2. **Angle-DOF units.** The OFC matrix's Rx,Ry columns are effectively
   **per-degree** (~3600× the per-arcsec values) despite the header saying
   "arcsec". We use `dof_angle_units="degree"`.
3. **Angle-DOF step.** A unit (=1°) tilt vignettes the telescope → rank-0 Zernike
   fit. We perturb angle DOF by 1e-3° and divide it out (see `STEP`).

## Mode galleries
`code/mode_gallery.py` → `output/mode_gallery_M1M3.png`, `output/mode_gallery_M2.png`:
the 20 AOS bending-mode surfaces per mirror (unit 1 µm coefficient; µm surface),
reconstructed as `Zernike(mode.zk) + grid_residual` on the true mirror footprint
(M1M3 = M1 outer annulus + M3 inner annulus), labeled B1..B20 with the raw SVD
index annotated — for comparison with Megias-Homar et al. 2024 (arXiv:2406.04656).

## Full bending-mode set (all actuator modes)
The `bend` dataset ships only 30 modes/mirror, but the FEA influence data in
`fea_legacy` (`M1M3_1um_156_grid`, `M2_1um_grid`) provides the complete
orthonormal mode sets: **156 M1M3 + 72 M2** modes (SVD of each surface matrix
gives all singular values = 1). The M1M3 modes are verified identical to the
batoid/OFC modes (corr +1.000); M2 matches up to rotations within degenerate
pairs.

```bash
python build_full_modes.py         # -> $BATOID_RUBIN_DATA_DIR/bend_full/ (156+72 modes)
python compute_smatrix.py --band r --bend-dir bend_full --jobs 8
# -> output/smatrix_dz_31_29_238_r_bend_full.npy   (31, 29, 238)  [10 rigid + 156 M1M3 + 72 M2]
python full_mode_analysis.py --band r
```
`compute_smatrix.py` is mode-count-aware (reads the target bend dir's bend.yaml),
so the same OFC convention (ZCS, flips, degree, y-sign) applies to all 238 DOF.
Regenerating `bend_full/` (291 M, ~2 min, needs only `fea_legacy/`):

```bash
cd ~/notebooks/rubin-work/smatrix
python code/build_full_modes.py          # writes $BATOID_RUBIN_DATA_DIR/bend_full
```

`build_full_modes.py` replicates the batoid_rubin `decompose_sag` pipeline
(Zernike Noll≤28 + gridded residual) from the FEA node data; M2 is zero-padded
to 156 stored modes so `load_bend` can index all mirrors uniformly
(`use_m2_modes` stays 72).

**Result (`full_mode_analysis.py`):** the controllability spectrum
(`fullmode_controllability_r.png`) shows wavefront leverage vs mode number.
M1M3 modes stay optically active well past the AOS-used 20 (variance reaches
90% only by mode ~99); M2 falls off faster (90% by ~36). The pupil heatmap
(`fullmode_pupil_heatmap_r.png`) shows the diagonal coupling — mode N drives
progressively higher pupil Noll.

## Studies

| study | content |
|---|---|
| [`vmode`](vmode/vmode.md) | the singular value decomposition (SVD) of the Optical Feedback Control (OFC) sensitivity matrix and its mode structure: v-mode composition in degree-of-freedom (DOF) space, the singular-value spectrum, which DOF are observable and how badly they mix, and whether a sparse donut fit still constrains the optical state. Code in `code/vmode/`, notebooks in `notebooks/vmode/`, output in `output/vmode/` |
| [`regularized_inversion`](regularized_inversion/regularized_inversion.md) | recovering the optical state without exceeding what the telescope can actually apply. The truncated SVD inversion used by the OFC returns mirror bending-mode amplitudes several times their allowed stroke; two regularizers that bound them — a damped SVD and a superlinear per-DOF range penalty — are compared on the full-array-mode (FAM) bounce data for the image quality (IQ) each gives up in exchange for a physically reachable solution. The range penalty is also compared against the motion penalty the Optimal Integral Controller (OIC) in `ts_ofc` already carries. The solvers are shared code at `code/regularized_inversion.py`, drawn on by the `aos` bounce study; the runners are in `code/regularized_inversion/`, output in `output/regularized_inversion/` |

The matrix construction described above is not yet split into a study of its own; doing so
is outstanding work.

## Docs

Reference docs in `docs/`; transient working state in `docs/status/`; per-study detail in
`docs/studies/`. Each carries a status + last-updated line under its title.

| doc | what it holds |
|---|---|
| [`docs/conventions.md`](docs/conventions.md) | the convention choices (ZCS, bending-mode flips, degree angle units, the y-sign patch) — prepared for review by Josh Meyers / Guillem Megias-Homar |
| [`docs/vmode_normalization.md`](docs/vmode_normalization.md) | the per-DOF SVD normalization weights `w_j = r_j^0.5 f_j^-0.5`, how the range `r_j` and PSF-width sensitivity `f_j` are defined, and why the weight choice changes which mode is v1 |
| [`../aos/miw_origin/miw_astig_coma_investigation.md`](../aos/miw_origin/miw_astig_coma_investigation.md) | what can produce the observed high-field-order Z5–Z8 in the MIW that the batoid design model does not predict |
| [`docs/plots.md`](docs/plots.md) | index of the plots/outputs in `output/` and how to regenerate each |
| [`docs/status/future_issues.md`](docs/status/future_issues.md) | running list of open issues and follow-ups |
| [`docs/status/data_provenance.md`](docs/status/data_provenance.md) | where the four batoid_rubin datasets come from and which are recoverable — `bend_zemax` has no recovery path |
| [`vmode/vmode.md`](vmode/vmode.md) | the `vmode` study in detail: what each page of the SVD diagnostic shows, the reachability derivation, and the engine-equivalence record |
| [`regularized_inversion/regularized_inversion.md`](regularized_inversion/regularized_inversion.md) | the `regularized_inversion` study in detail: the two regularizers and their solvers, the achieved-residual IQ metric, the measured FWHM cost of a feasible solution on each bounce leg, the relation to the `ts_ofc` OIC motion penalty, the scan showing that the OIC reaches feasibility only at a penalty weight that also suppresses the recovered rigid-body amplitudes by 14 to 22 times, and the rigid-body degeneracy caveat |
