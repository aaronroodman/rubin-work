# optatmo

Optics plus atmosphere fits to stellar Point Spread Function (PSF) moments: a
differentiable rebuild of the ideas in the PIFF `optatmo` branch. The optical
wavefront is the Measured Intrinsic Wavefront (MIW) plus v-mode amplitudes of the
Active Optics System (AOS) sensitivity matrix; the atmosphere is a von Kármán kernel.
Both are fitted to 2nd to 4th-order HSM moments of PSF stars, and the fitted wavefront
is compared with the Corner Wavefront Sensors (CWFS).

> **Status:** current · **Last updated:** 2026-12-02 · **Kind:** topic index

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [fast_moments](fast_moments/study.md) | active | 2026-12-03 | What is the fastest moment calculation accurate enough that the fitted v-modes and atmosphere do not change beyond their errors? |
| [miw_radial_correlations](miw_radial_correlations/study.md) | done | 2026-10-24 | Yes: MIW radial orders of one family correlate across the field (Z5/6 with Z12/13, Z7/8 with Z16/17). This feeds the smatrix sparse_fit study. |
| [momfit_accuracy](momfit_accuracy/study.md) | done | 2026-10-24 | Only at 2nd order, with a calibration slope (e0 slope 0.52, R^2 0.93, dimensionless). 3rd and 4th-order moments are dominated by diffraction (trefoil skew is 100% diffractive), so no geometric model reproduces them; a JAX Fraunhofer forward model was built instead. |
| [psf_vs_cwfs](psf_vs_cwfs/study.md) | parked | 2026-12-04 | Only focus agrees: the PSF-fit v1 (Z4) against CWFS has a robust slope 0.81 (dimensionless, PSF fit per CWFS), intercept +0.074, over about 924 FAM in-focus visits; v-modes above focus sit at noise level. |
| [science_fit](science_fit/study.md) | active | 2026-12-13 | What wavefront does the optics plus atmosphere PSF-moment fit recover on science visits, and how does it compare with the science corner wavefront sensors? |

<!-- END generated -->

## Code and data

| piece | where | what |
|---|---|---|
| library | `rubinwork/optatmo/` | JAX forward model (`jax_optatmo`, `jax_hsm`), v-mode basis from the OFC `StateEstimator` (`vmode_basis`), the staged fit (`staged_fit`), frames, MIW loader, star binning; default `config.yaml` |
| product | `rubinwork/products/psf_star_moments/` | per-visit PSF-star HSM moments from a Butler collection, with the camera rotator angle |
| product | `rubinwork/products/optatmo_fits/` | per-visit fits: v-mode amplitudes, atmosphere, binned data and model moments |
| studies | `momfit_accuracy/`, `psf_vs_cwfs/`, `miw_radial_correlations/`, `science_fit/` | see the table above |

The `psf_vs_cwfs` campaign `famcwfs_prod` (2026-08, the old SVD basis) is the study run
`psf_vs_cwfs/output/20260910_famcwfs_prod/`. Its star moments are in `psf_star_moments`, and
its corner tables and SVD basis in the run `psf_vs_cwfs/output/20260815_famcwfs_inputs/`.

## Conventions

Rubin D = 8.36 m, obscuration 0.612, wavelength 750 nm, 0.2 arcsec/pix. Annular Noll
Zernikes in µm of wavefront. Moments named as in PIFF: `e0, e1, e2`, then `M21 M12 M30
M03`, `M22 M31 M13 M40 M04`. Star positions and moments are measured in the DVCS
frame, swapped to CCS and rotated by the camera rotator angle to OCS, where the fit
runs. v-mode amplitudes are in `StateEstimator` units (v1 of the `all_50` set is
17.4 µm of wavefront per unit amplitude over the 30 focal and 21 AOS pupil terms).

## Quick start

```python
import jax.numpy as jnp
from rubinwork.optatmo.jax_optatmo import JaxOptAtmoPSF
m = JaxOptAtmoPSF(jmax=22, stamp=32, oversample=16, annular=True)
z = jnp.zeros(23).at[4].set(0.2)          # 0.2 µm defocus (Noll, µm)
atm = jnp.array([0.8, 0.0, 0.0])          # [fwhm_arcsec, g1, g2]
mom = m.moments_adaptive(z, atm)          # 12 HSM moments (arcsec**n)
```

Fit one visit into the product (about 48 min). A visit needs its `psf_star_moments`
partition first (Butler and ConsDB):

```bash
python -m rubinwork.products.psf_star_moments.builders.build --visits 2026051300025
python -m rubinwork.products.optatmo_fits.builders.build --visits 2026051300025
```

Many visits: `rubinwork/products/optatmo_fits/run_build.sbatch`, one array task per slice of
a visit file.

## Docs

| doc | what it holds |
|---|---|
| [`momfit_accuracy/findings.md`](momfit_accuracy/findings.md) | whether momfit analytic moments can replace GalSim/HSM weighted moments inside the fit, including the 3rd/4th-order moments needed to break degeneracies |
