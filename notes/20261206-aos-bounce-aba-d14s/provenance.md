# Provenance: d14s A–B–A bounce note

> **Status:** current · **Last updated:** 2026-12-06 · **Kind:** provenance for `note.md`

**Products read** (through `rubinwork.products.catalog`):

| product | variant | build | used for |
|---|---|---|---|
| `bounce_aba` | `d14s-batoid-22_12` | 20261206 | 22/12 ΔDZ, ΔDOF, v-modes and errors (sections 3, 5) |
| `bounce_aba` | `d14s-A_50_50_i_rbr_fsm_with22-rbr_50_50` | 20261206 | RBR 50/50 residual chi2 (section 4) |
| `bounce_aba` | `d14s-batoid-T724-cam_5_5` | 20261206 | BLOCK-T724 camera hexapod ΔDOF (section 6) |
| `bounce_aba` | `d13-batoid-22_12` | 20261121 | d13 comparison |
| `fam_tables` | `d14-sparse` | 20261203 | per-visit DZ, batoid intrinsic subtracted |
| `miw` | `d14s-A_50_50_i_rbr_fsm_with22` | 20261203 | input of the RBR `bounce_aba` variant |
| `fitted_smatrix` | `sparse_with22` | 20261114 | sensitivity matrix of every d14s recovery |

The d13 out-of-range counts and power fractions quoted beside the d14s ones come from
`../20261122-aos-bounce-aba/figures/numbers.json`.

**Recomputed in `make_figures.py`.** It reruns `rubinwork.bounce.aba` on the
`fam_tables d14-sparse` DZ table for the noise model, the 50/34 truncated recovery, which
no product holds, and the per-leg MC draws (Figure 4). It asserts that its 22/12 ΔDOF
match the `bounce_aba` product (relative tolerance 1e-9, dimensionless).

**Diagnostics not in the script.** Section 5's "d14s, batoid S" column and the
three-fit comparison on the 40 deg legs were one-off in-memory runs of
`rubinwork.bounce.aba` (200 MC draws, seed 20261102):
- d14s data on the ts_config_mttcs matrix, full sparse j set;
- `fam_tables danish_1_3@20261028b`, `d13-sparse@20261106` and `d14-sparse@20261203` on
  the 10 pupil j all three carry (Noll 4–11, 14, 15), on the ts_config_mttcs matrix.

**Settings.**
- Bounce legs: `aos/analysis_config.yaml`, param_set `danish_1_4_sparse` (the
  `danish_1_2` sweep with the d14s pupil j). BLOCK-T720 `T720_elevation`, nights
  20260418, 20260419, 20260513, 20260709, 20260711, 20260713. BLOCK-T724
  `T724_rotator`, nights 20260420 and 20260513.
- Quality cut: `min_detectors` 160.
- Noise model: lag bins 0, 4, 8, 15, 30, 60 and 120 min; T0 = 10 min.
- MC: 1000 draws per leg, seed 20261102.
- RBR: kappa 4, power 3, penalty weight 1.0 µm², full DOF.
- 50/34: n_keep 34. 22/12: n_keep_reduced 12. Camera hexapod 5/5: DOF 5–9, 5 modes.

**Code.**
- rubin-work at `62fb590` for the builds, which added the fitted S-matrix and the 5/5
  scheme to `rubinwork.bounce.aba`.
- ts_intrinsic_wavefront `tickets/RSO-809` at `181a51e`.
- ts_ofc `tickets/RSO-1007` at `fb2bb26`.
- Stack `w_2026_47`.

**Regenerate.**

```bash
cd ~/notebooks/rubin-work/notes/20261206-aos-bounce-aba-d14s && \
    python make_figures.py
```

The whole script takes about 1.5 min.
