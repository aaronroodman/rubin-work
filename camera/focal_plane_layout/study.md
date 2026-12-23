---
study: focal_plane_layout
topic: camera
status: done
question: How are the LSSTCam CCDs, amplifiers and pixels laid out on the focal plane, and how do I convert between pixel, amplifier and focal-plane coordinates?
answer: Reference notebooks and figures for the LSSTCam focal-plane layout and pixel/amplifier/focal-plane coordinate conversion, using the camera from lsst.obs.lsst.
uses: {}
started: 2026-12-22
---

# `focal_plane_layout`

## Question

How are the LSSTCam CCDs, amplifiers and pixels laid out on the focal plane, and how do I convert between pixel, amplifier and focal-plane coordinates?

## Current answer

A reference set, not a measurement.

| notebook | what it does | figures |
|---|---|---|
| `focal-plane-newlayout.ipynb` | draws the focal plane: rafts, CCDs and amplifiers with names | `LSST_focal_plane.png` |
| `FocalPlaneCoord-example.ipynb` | short examples: get the camera, convert CCD pixels to and from focal-plane mm, offset of each CCD centre | |
| `FocalPlaneCoord-testcode.ipynb` | fuller worked examples with `LsstCameraTransforms`: pixel, amplifier and focal-plane conversions, single-raft plots | `raft_amppixel_check_R00/R04/R40/R44.png` |

`figures/LSSTCam_FocalPlane.jpg` and `figures/LSST_focal_plane_as_seen_through_L1.jpg` are
reference pictures of the focal plane, kept with the layout.

## Log

### 2026-12-22 — started

Study created from `~/notebooks/Camera/CCDImages/` (notebooks from March–May 2025) and two
pictures from `~/notebooks/Commissioning/WCS/`. `FocalPlaneCoord-testcode` now imports
`LsstCameraTransforms` from `lsst.obs.lsst` instead of a local copy that differed only in
docstrings, and the notebooks save figures to `../figures/`. All three ran end to end on
w_2026_47.

Rerun check against today's Butler: todo item 16 in `notes/todos/todo-ideas.md`.
