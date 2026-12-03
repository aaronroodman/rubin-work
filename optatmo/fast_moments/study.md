---
study: fast_moments
topic: optatmo
status: active
question: What is the fastest moment calculation accurate enough that the fitted v-modes and atmosphere do not change beyond their errors?
answer: ''
uses: {}
started: 2026-12-02
---

# `fast_moments`

## Question

What is the fastest moment calculation accurate enough that the fitted v-modes and atmosphere do not change beyond their errors?

## Current answer

None yet.

## Log

### 2026-12-02 — started

Study created. Prior work: `momfit_accuracy` (done) found the geometric phase-gradient
moments adequate only at 2nd order (e0 slope 0.52, R^2 0.93, dimensionless), with 3rd
and 4th-order moments dominated by diffraction; it judged accuracy against per-star noise
(S/N about 300), not by the effect on fitted parameters. Its code is in git at
`fc407bc` (`optatmo/code/moments_analytic.py`, `render_geometric.py`, `evaluate.py`,
`moments_fixedweight.py`, `psf_model.py`).

Plan, in order:

1. Re-evaluate the Zernike-integral (phase-gradient) formula against the JAX Fraunhofer
   model (`rubinwork.optatmo.jax_optatmo`) at the fitted wavefronts and per-cell errors of
   `optatmo_fits` `se50_34-ftf`; criterion: shift of fitted v1 and atmosphere FWHM
   against their errors. Includes 2nd order only and use as an initializer.
2. Exact weighted moments as an integral of the optical transfer function times the
   analytic Hermite-Gaussian transform of the HSM weight, with the atmosphere as a
   multiplicative transfer function; keeps diffraction, needs only low frequencies.
3. Speedups of the Fraunhofer model: matrix DFT onto detector pixels, lower
   oversampling, coarser bins, float32, JAX on GPU (S3DF A100, H200, L40S, B200
   partitions). Baseline: about 14 s per cost-and-gradient evaluation for 742 bins on
   4 CPU cores (famcwfs_prod rerun, Slurm 48352752).
