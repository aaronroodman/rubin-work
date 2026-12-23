---
study: default_camera_wcs
topic: wcs
status: parked
question: What camera-geometry file gives a default WCS that matches the typical on-sky plate scale, with fixed offsets for the guider CCDs?
answer: ''
uses: {}
started: 2026-12-22
---

# `default_camera_wcs`

## Question

What camera-geometry file gives a default WCS that matches the typical on-sky plate scale, with fixed offsets for the guider CCDs?

## Current answer

None yet; the work was started and not finished. The starting points:

- `code/lsstCam.yaml`: the stock `obs_lsst` camera geometry (w_2026_47), which already has
  the e2v serial-number corrections made after May 2025. Edit this file, or build from it in
  code, to change the plate scale, the radial field-angle transform and per-CCD offsets.
- `notebooks/testCamDistortion_forARoodmanCLage.ipynb`: rebuilds the LSSTCam camera from
  the yaml, checks it matches the Butler camera, then makes a new camera with a different
  plate scale, radial transform and per-detector offsets and rotation. Its markdown says
  where an arbitrary detector-to-focal-plane or focal-plane-to-field-angle transform goes.
- The measured corrections are in `wcs/guider_wcs_platescale`: a per-CCD offset plus a
  radial plate-scale term, 20.006 and 20.012 arcsec/mm on two nights, with its own
  `mk_new_camera` in `code/wcs_geom.py`.

## Log

### 2026-12-22 — started

Study created from the unfinished default-WCS work in `~/notebooks/Commissioning/WCS/`.
The private `lsstCam.yaml` there (2025-05-30) differed from today's stock file only in 19
e2v CCD serial numbers, so `code/lsstCam.yaml` is the stock file; the private copy is in
`~/notebooks/Obsolete/wcs/`. The notebook now reads `../code/lsstCam.yaml`; it was not
rerun. Follow-up is item 15 in `notes/todos/todo-ideas.md`.
