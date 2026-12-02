"""Optics plus atmosphere PSF-moment fit: a differentiable rebuild of PIFF ``optatmo``.

Fits an optical wavefront, the measured intrinsic wavefront (MIW) plus v-mode
amplitudes, and a von Kármán atmosphere to stellar HSM moments (2nd to 4th
order). Library only: it writes no data. The per-visit inputs and fits are the
products `rubinwork.products.psf_star_moments` and
`rubinwork.products.optatmo_fits`.

Forward model (JAX):

- `jax_optatmo` -- `JaxOptAtmoPSF`: pupil to Fraunhofer PSF from Zernike
  coefficients, atmospheric MTF, HSM-matching adaptive moments, autodiff.
- `jax_hsm` -- pure-JAX adaptive (HSM) moments.

Fit:

- `vmode_basis` -- the v-mode wavefront basis from the OFC `StateEstimator`.
- `vmode_fit` -- v-mode design tensor, wavefront and model moments at field
  points, CWFS-corner initial amplitudes.
- `staged_fit` -- the staged fit of one visit (plans, L-BFGS-B or MIGRAD).
- `data_fit` -- star clipping, DVCS to CCS to OCS, per-detector binning.
- `miw` -- MIW from the Butler ``intrinsicZernikes`` calibration.
- `frames` -- DVCS, CCS and OCS field and moment transforms.
- `config` (with ``config.yaml``), `model`, `fit`, `dz`, `fit_monitor`.

Conventions: Rubin D = 8.36 m, obscuration 0.612, annular Noll Zernikes in µm
of wavefront, 0.2 arcsec/pix. Moments as in PIFF (``e0, e1, e2``, then
``M21 M12 M30 M03``, ``M22 M31 M13 M40 M04``). Field angles in deg; the fit
runs in the OCS frame.
"""
