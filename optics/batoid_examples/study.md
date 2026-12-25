---
study: batoid_examples
topic: optics
status: active
question: How does a ray, and the spot, wavefront and PSF, respond to the Rubin optics and their perturbations in batoid?
answer: ''
uses: {}
started: 2026-12-25
---

# `batoid_examples`: batoid examples: a single-ray trace and the optics perturbation demo

## Question

How does a ray, and the spot, wavefront and PSF, respond to the Rubin optics and their perturbations in batoid?

## Current answer

None yet.

## Log

### 2026-12-25 — started from two loose optics files

- `code/batoid_single_ray.py` (was `optics/code/`, 2026-11-14) traces one ray, field angle
  theta_x 1.5 deg, entering the pupil at x = +3.0 m, 620 nm, from M1 to the detector, and
  writes a two-page side-view PDF, now into a `single_ray` run. The printed trace and the
  PDF page content are the same before and after the move; the ray lands at detector x =
  270.147 mm (run `20261225_single_ray`).
- `notebooks/lsst_perturbations_v1.ipynb` (was `optics/notebooks/`) is an ipywidgets demo:
  sliders shift (dx, dy in mm; dz in um) and tilt (arcmin) one optic of the r-band design
  and redraw the spot diagram, wavefront, FFT PSF and Huygens PSF. It gained a header and
  reran with no errors; the saved widget output holds the unperturbed state at theta_x
  -1.4 deg, 625 nm.
