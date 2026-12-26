# smatrix — plots & outputs index

> **Status:** current · **Last updated:** 2026-10-18 · **Kind:** reference (output index)

All outputs live in `output/` (gitignored; rsync-synced). Regenerate from `code/`,
except the `vmode` study in [section 10](#10-vmode-study--svd-mode-structure-and-the-sparse-fit-question),
which is run from the topic root. The scripts read `$BATOID_RUBIN_DATA_DIR` and fall
back to the `/sdf/group` path below, so setting it is only needed to override:

```bash
cd code
export BATOID_RUBIN_DATA_DIR=/sdf/group/rubin/u/roodman/LSST/packages/batoid_rubin_data
```

Data dirs under `$BATOID_RUBIN_DATA_DIR`: `fea_legacy/`, `bend/` (OFC 30-mode),
`bend_full/` (influence-matrix basis, 156 M1M3 + 72 M2 modes), `bend_zemax/`
(ZEMAX/OFC basis, 153 + 69). See
[`status/data_provenance.md`](status/data_provenance.md) for where each comes from.

---

## 1. Sensitivity matrices (the base products)
`compute_smatrix.py` — DZ sensitivity (31 field × 29 pupil × N DOF), OFC
convention (ZCS, flips, degree, y-sign). Mode-count-aware via `--bend-dir`.

| output | what | regenerate |
|---|---|---|
| `smatrix_dz_31_29_50_r_ofc_zcs.{npy,fits}` | nominal 50 DOF, reproduces OFC v13 | `python compute_smatrix.py --band r` |
| `full_smatrix` `bend_zemax`: `smatrix_dz_31_29_232_r.{npy,fits}` | full ZEMAX basis, 153 M1M3 + 69 M2 | `python -m rubinwork.products.full_smatrix.builders.build --variant bend_zemax` (sensitivity stage in batch) |
| `full_smatrix` `bend_full`: `smatrix_dz_31_29_238_r.{npy,fits}` | full IM basis, 156 M1M3 + 72 M2 | `python -m rubinwork.products.full_smatrix.builders.build --variant bend_full` (sensitivity stage in batch) |

Full-mode bend dirs are the `bend/` of each `full_smatrix` build: the IM decomposition
(`builders/modes_im.py`, `bend_full`) and the ZEMAX
`match_forces→decompose_sag→format_for_batoid` pipeline (`builders/zemax/`, `bend_zemax`).
`full_sensitivity_matrix.png` — single large-format DZ-vs-DOF view (232 DOF):
`python plot_full_sensitivity.py`.

## 2. OFC comparison (50 DOF)
Confirms our matrix reproduces the ts_ofc-shipped `lsst_sensitivity_dz_31_29_50`
(50/50 DOF, same sign). `compare_ofc.py` writes `compare_ofc_r.txt`.

| output | what | regenerate |
|---|---|---|
| `smatrix_ofc_comparison_r.png` | per-DOF corr + rms ratio | `python plot_comparison.py --band r` |
| `smatrix_ofc_fieldconst_r.png` | field-constant pupil-Z × DOF, ours/OFC/resid | `python detailed_comparison.py --band r` |
| `smatrix_ofc_examples_r.png` | full 31×29 DZ maps, sample DOF | (same) |
| `smatrix_ofc_residual_r.png` | per-DOF residual after global sign | (same) |

## 3. Mode galleries
| output | what | regenerate |
|---|---|---|
| `mode_gallery_M1M3.png`, `mode_gallery_M2.png` | AOS-20 modes/mirror (cf. Megias-Homar 2024) | `python mode_gallery.py` |
| `mode_gallery_full.pdf` | ALL modes, 20/page, both mirrors (bend_zemax) | `python mode_gallery_full.py` |

## 4. Controllability / wavefront leverage
| output | what | regenerate |
|---|---|---|
| `fullmode_controllability_r.png` | wavefront-RMS leverage vs mode number | `python full_mode_analysis.py --band r` |
| `fullmode_pupil_heatmap_r.png` | field-constant pupil-Noll × mode | (same) |

Caveat: sensitivity is `jmax=28`, so high modes are under-captured (status/future_issues.md #2).

## 5. Normalization weights (f, r, geometric w = sqrt(r/f))
`normalization_weights.py` — standalone `convertZernikesToPsfWidth` + f
(field-averaged quadrature, **Noll Z4–Z22**) + r (force-per-µm) + geometric w.

| output | what | regenerate |
|---|---|---|
| `normalization_50dof.npz` | 50-DOF f, r, w; validates vs v13 to <0.1% | `python validate_normalization.py` |
| `normalization_all.npz` | 4 sets: {50dof,full}×{im,zemax} f/r/w | `python make_normalization.py` |
| `normalization_compare.png` | r_ZEMAX/r_IM (50 DOF) + full-set w (IM vs ZEMAX) | (same) |
| `normalization_full.npz`, `fullmode_normalization.png` | full 232-DOF f/r/w vs mode | `python full_normalization.py` |
| `full_rf.png` | r (ZEMAX & IM) and f for all modes | `python plot_full_rf.py` |

Baseline: `50dof_im` reproduces official v13 (`range0.5_fwhm-0.15.yaml`, α=0.5,
β=−0.5). Force sources via `load_force("im"|"zemax")`; M2 needs lbf→N (×4.4482).

## 6. SVD / v-modes (full_zemax, geom-normalized)
| output | what | regenerate |
|---|---|---|
| `full_svd_spectrum.png` | v-mode principal-value spectrum | `python plot_full_svd.py` |
| `full_svd_dz_vmode.png` | pupil-Noll content of each v-mode | (same) |
| `full_svd.npz` | U, S, Vt, w | (same) |

Normalization = OFC convention `A·diag(w)`; standalone (not the LSST-stack
`StateEstimator`), so faithful but not bit-identical to `build_geom_svd`. This is
the full 222-mirror-mode basis; for the 22-DOF and 50-DOF control schemes, whose
SVD is checked against `StateEstimator` itself, see [section 10](#10-vmode-study--svd-mode-structure-and-the-sparse-fit-question).

## 7. M1M3 B52 — axisymmetric spherical-aberration mode
| output | what | regenerate |
|---|---|---|
| `m1m3_B52.png` | surface + Zernike content + wavefront (primary spherical Z11) | `python plot_b52.py` |

B52 (raw 51) is 96% m=0; drives Z4/Z11/Z22; **not in the AOS-used 20**.

## 7b. Field order vs distance from focus
`demo_field_order.py` — the same mid-spatial-frequency figure error (a Noll-12
surface Zernike) is placed on each of several surfaces from near-pupil (M2) to
near-focus (L3, detector), and the induced pupil astigmatism Z5 is mapped across
the focal plane. Takes no arguments.

| output | what | regenerate |
|---|---|---|
| `aos/miw_origin/output/20260907_demo_field_order/demo_field_order.png` | Z5 field maps, one per perturbed surface, near-pupil to near-focus | `python demo_field_order.py` |

Near the pupil the Z5 field pattern is smooth (low field order); near focus it
becomes high field order — the signature seen in the Measured Intrinsic
Wavefront (MIW). See
[`status/future_issues.md`](status/future_issues.md) for a correction to the
conclusion originally drawn from this demo.

## 9. Thermal-gradient wavefront sensitivity (force-free)
`thermal_sensitivity.py` → `thermal_sensitivity.npz` — DZ sensitivity (µm WF
per unit gradient) to 7 thermal DOF: M1M3 {TBulk (C), TxGrad, TyGrad, TzGrad,
TrGrad (C/m)}, M2 {TzGrad, TrGrad}.
`thermal_study.py` → `thermal_study.pdf` (coupling heatmap; per-DOF field maps;
astig/coma Z5-Z8 + gradient needed for MIW scale).

| output | what | regenerate |
|---|---|---|
| `thermal_sensitivity.npz` | (31,29,7) thermal DZ sensitivity | `python thermal_sensitivity.py` |
| `thermal_study.pdf` | coupling + field maps + MIW astig/coma | `python thermal_study.py` |

Findings: TBulk→Z4; **TxGrad→Z8 coma, TyGrad→Z7 coma**; TzGrad→Z4(17µm/[C/m])+Z11
spherical; **TrGrad→Z4+Z11+Z22** (0.0185µm Z22 per C/m, so ~1.1 C/m gives the
observed 0.02µm Z22). That 0.02µm Z22 would need **~700 N** via bending (≈5× the
~134N AOS budget) — thermal produces it force-free. Coma at MIW scale (0.05µm)
needs ~0.3 C/m x/y gradient; axisymmetric gradients make astig/coma only with
huge accompanying defocus. This first pass suggested thermal gradients as the MIW
Z5-Z8 source; `miw_astig_coma_investigation.md` later ruled thermal out for Z5-Z8.

## 8. Pupil-Zernike slice: which modes drive astigmatism/coma (Z5-Z8)
`pupil_zernike_study.py` — for each pupil Noll j, the per-mode peak |Zj| over
the field (µm per 1µm mode) and focal-plane maps of the top contributors.
For the MIW investigation (do higher-order mode offsets explain the observed
Z5-Z8 excess over batoid).

**Force-weighted** (the physical version): each mode is dialed to
`range_fraction × its force-limited range r` (full_zemax ZEMAX-force r), so the
contribution is `peak|Zj sens| × range_fraction × r_mode` (µm WF).

| output | what | regenerate |
|---|---|---|
| `pupil_zernike_study.pdf` | 1 page per pupil Noll **Z4-Z26** (incl. Z20,Z21): contribution bar chart (all 222 mirror modes, AOS-20 marked, y 1e-4..0.5) + top-contributor field maps | `python pupil_zernike_study.py --threshold 0.02 --range-fraction 1.0` |

Finding (rf=1.0, thr=0.02µm WF): only **13 modes drive Z5/Z6, 5 drive Z7, 4
drive Z8 — all AOS-20, zero higher-order**. Across Z4-Z26 the count is small
(0-13) and always AOS-20; **Z11 (primary spherical) has 0 modes** above
threshold at rf=1 (B52 is force-limited). Within their force budget the higher
modes can't reach 0.02µm. Scan: Z5 has 13 modes at rf=1, 19 at rf=3, and the
first higher-order modes only enter at **rf≈10** (34 modes, 4 higher-order). So
a MIW-scale Z5-Z8 from a higher-order mode needs an offset ~10× the AOS
force-limited range — i.e. a real figure error well beyond control authority.
Params: `--range-fraction`, `--threshold`, `--n-maps`, `--pupil`.

(The earlier per-µm version — unweighted by force — is the `range_fraction`→
"1 µm regardless of force" limit; it selected ~200 modes and is misleading for
the force-constrained question.)

## 10. `vmode` study — SVD mode structure and the sparse-fit question
The products of the `vmode` study, documented in
[`studies/vmode.md`](studies/vmode.md). These go under `output/vmode/`, with no
data level: nothing here depends on Full Array Mode (FAM) data, only on the
sensitivity matrix and the Optical Feedback Control (OFC) normalization weights.

Unlike the sections above, these two scripts are run from the **topic root**, not
from `code/`, because their default `--output-root` is `output` relative to it:

```bash
cd ~/notebooks/rubin-work/smatrix
```

| output | what | regenerate |
|---|---|---|
| `vmode/<date>_svd_22_12/vmode_dof_matrix_22_12.pdf` | 7 pages for the 22-DOF / 12-v-mode scheme; page list in [`../vmode/vmode.md`](../vmode/vmode.md) | `cd vmode && python code/plot_vmode_dof_matrix.py --scheme 22_12` |
| `vmode/<date>_svd_50_34/vmode_dof_matrix_50_34.pdf` | the same 7 pages for the 50-DOF / 34-v-mode scheme | `cd vmode && python code/plot_vmode_dof_matrix.py --scheme 50_34` |
| `vmode/<date>_svd_50_50/vmode_dof_matrix_50_50.pdf` | the same 7 pages for 50 DOF with no truncation | `cd vmode && python code/plot_vmode_dof_matrix.py --scheme 50_50` |
| `vmode/<date>_svd_<scheme>/dof_normalization_<scheme>.pdf` | one-page table by DOF: index, name, unit, range r_i [unit], f_i [arcsec of PSF FWHM / unit], weight w_i [unit / arcsec^0.5]; written by each run above | as above |
| `sparse_fit/output/20260908_sparse_fit_study/sparse_fit_study.pdf` | 10 pages: sensitivity population per pupil Noll, then 1 page per azimuthal family (astigmatism m=2, coma m=1, trefoil m=3, tetrafoil m=4, spherical m=0) giving per-DOF field response by radial order and the primary↔secondary field correlation; then 4 observability pages (22/12 and 50/34 schemes × 4-corner-WFS and field-complete sampling) comparing the primary-only singular values, per-v-mode and per-DOF observability against the full matrix | `python code/vmode/analyze_sparse_fit.py` |

Two predecessor PDFs sit alongside them, from before the two driver scripts were
combined into `analyze_sparse_fit.py`:

| output | what | regenerate |
|---|---|---|
| `<data root>/archive/old_topic_output/smatrix/sensitivity_sparse_analysis.pdf` | the 6 sensitivity pages, as `sparse_fit_study.pdf` pages 1-6 | not regenerable — producing script no longer exists |
| `<data root>/archive/old_topic_output/smatrix/sparse_observability.pdf` | the 4 observability pages, as `sparse_fit_study.pdf` pages 7-10 | not regenerable — producing script no longer exists |

`sparse_fit_study.pdf` reproduces both: the retained-v-mode observability
(dimensionless, primary-only over full matrix) is 0.44/0.96 and 0.36/0.97 for the
50-DOF / 34-v-mode scheme and 0.99/1.00 and 0.99/1.00 for 22-DOF / 12-v-mode, the
same values the predecessors gave. They are kept only as a record of the earlier
split form; the combined PDF is the live product.

`plot_vmode_dof_matrix.py --check` plots nothing; it asserts that
`ofc_svd.build_ofc_svd` reproduces `ts_ofc`'s
`StateEstimator.get_dofs_from_vmodes` and exits 0=PASS / 1=FAIL.
`analyze_sparse_fit.py --part sensitivity|observability` is for a quick look and
requires its own `--out`, so a partial run cannot overwrite the full PDF.

`plot_vmode_dof_matrix.py --param-set <name>` reads the pupil-Zernike set from
that `param_set`'s `visits.parquet`; the `param_set`s live under the `aos` topic,
so that lookup is rooted at `--param-set-root` (default `aos/output`) while the
plot still goes to this topic's `--output-root`.

Both need `lsst.ts.ofc` and `$TS_CONFIG_MTTCS_DIR`. `ts_ofc` is **not** in
`lsst_distrib`, so they need the AOS/CWFS environment rather than the plain
stack the sections above run under.
