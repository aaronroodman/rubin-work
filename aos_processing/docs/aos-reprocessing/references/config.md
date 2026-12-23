# Configuring a reprocessing run

## Environment

Nothing runs without an AOS setup script. They live in
`$WORK/aos_packages/setup_aos_*.sh` and look like:

```bash
source /sdf/group/rubin/sw/w_latest/loadLSST.bash
setup lsst_distrib
setup lsst_sitcom
setup -kr $WORK/aos_packages/ts_wep_<checkout>
setup -kr $WORK/aos_packages/donut_viz_<checkout>
# conditional editable install of danish, then:
setup -kr $WORK/aos_packages/danish_<checkout>
export LSST_ALLOW_IMPLICIT_THREADS=True
```

Two things to check after sourcing:

- `$DONUT_VIZ_DIR` **non-empty** — an empty one produces
  `No proxy ResourcePath available for eups://donut_viz/...` and breaks
  `getenv=True` restarts.
- `danish.__file__` resolves **inside your checkout**, not the stack's bundled
  copy. The shared stack now ships its own danish; a version check alone will
  not catch using the wrong one, because the bundled copy may report the same
  version while lacking your data files.

**`w_latest` is a moving target.** Record the weekly that actually ran from
`submit/**/*.env.info.yaml` (`SETUP_LSST_DISTRIB`) and put it in the collection
name. AOS results do not generally break across weeklies, but the record
matters.

### danish and mask data files

Obscuration files are **data inside the danish package**
(`danish/data/RubinObsc_*.yaml`) — there is no external path. A new mask means
a new danish checkout, so prefer a branch that contains both the release and
the masks over hand-copying files into a versioned tree. Never mutate an
existing checkout that a completed run is reproducible against.

**Reinstall race:** the editable install rewrites `danish/_version.py` and
`danish/_danish*.so` in place, so sourcing a setup script while jobs run can
kill them mid-import. Keep the PYTHONPATH-pinned guard:

```bash
if [[ "${DANISH_FORCE_INSTALL:-0}" == "1" ]] || \
   ! PYTHONPATH="$_danish_want" python -c "import danish, danish._danish" >/dev/null 2>&1; then
    python -m pip install -e "$_danish_want"/ --no-deps
fi
```
It deliberately does not compare `__version__`: vcs-versioning derives that
from `git describe`, so a directory named for one version can report another.

### Branch direction differs per package — do not generalise

- **ts_wep**: `origin/blitz` is typically ahead of ticket branches and carries
  needed fixes.
- **donut_viz**: the reverse has been true — a ticket branch was 96 commits
  *ahead* of `origin/blitz` and was the only place `FormatBlitzUnpairedTask`
  and the `lsstCam*UnpairedBlitz.yaml` pipelines existed. Switching it to
  `origin/blitz` would have deleted the pipelines.

**Always check which branch actually contains the task and pipelines you need**
before switching a checkout.

## Intrinsic Zernikes — pin them

Three products ship; they are **not the same quantity**:

| | v1.0 | v2 / v2.1 |
|---|---|---|
| CCS points | 10,000 | 49 |
| OCS points | 0 (empty) | ~3,900 |
| on-axis Z4 / Z5 / Z6 (µm) | 0.1016 / −4e-6 / −0.0012 | 0.0591 / 0.0486 / −0.1583 |
| interpretation | **Batoid design optics** | as-built metrology folded in |

v1 is axisymmetric on axis — defocus plus crumbs — which is what design optics
must look like. v2.x carries 49–160 nm of on-axis astigmatism/coma, i.e.
misalignment. **For a Danish reference wavefront use v1**: danish already traces
the design optics, so v2.x would double-count as-built error.

```yaml
inCollection: "LSSTCam/calib/DM-55048/intrinsicZernikes.v1.0/intrinsics.20260528a,LSSTCam/defaults"
```

- The bare `.../intrinsicZernikes.v1.0` is **not** a collection; only the
  `/intrinsics.<date>` CALIBRATION one is.
- `LSSTCam/defaults` alone resolves **v2.1**. Omitting the pin silently gives
  the opposite of what you want.
- v1's empty OCS table does **not** break rotation:
  `getIntrinsicZernikes(0, 0, rotTelPos=..., noll_indices=np.arange(4,67))`
  returns 63 values off the CCS table; `noll_indices` is length 75.
- **No product records its normalization radius** — metadata is only
  `OBSTYPE`, `INTRINSIC_ZERNIKES_SCHEMA`, `INTRINSIC_ZERNIKES_VERSION`.

## Zernike sets

The config field is `wavefrontFit.nollIndices`. The validator
(`WavefrontFittingConfig.validate`) requires **both halves of every ±m
doublet**, because rotating CCS→OCS mixes (n,+m) with (n,−m). Terms with m=0
(e.g. Z22, secondary spherical) are exempt and legal alone.

| set | indices | n | max | `zk_deviation_*` width |
|---|---|---|---|---|
| sparse (14) | 4-11, 14, 15, 20, 21, 27, 28 | 14 | 28 | 29 |
| sparse + Z22 | above + 22 | 15 | 28 | 29 |
| **dense** | contiguous 4..28 | 25 | 28 | **29** |
| full | 4.._ZK_JMAX (66) | 63 | 66 | 67 |

`zk_deviation_*` arrays are dense and Noll-indexed, sized `max+1`. Prefer
**dense = 4..28** over 4..66 for a sparse/dense comparison: it keeps width 29 so
the two are directly differenceable without reindexing, and 63 free parameters
per donut is far slower and poorly constrained. Un-fit terms are held at the
reference wavefront and come back NaN.

**Readers must key on `meta["noll_indices"]`, never a hardcoded width** — the
same campaign produced widths 27 and 29.

## Mask and optics models

```yaml
wavefrontFit.maskModel: "RubinObsc_v4_speed_cadaper_r_rtpp0_azp45_pp0d0_pylon.yaml"
wavefrontFit.modelSpiderShadows: True
# opticsModel: leave at its LSST_{band} default
```

- `modelSpiderShadows` defaults **False**, in which case the rotator angle is
  passed as `None` and danish does not model struts at all. Set it explicitly.
- **The optics-model domain trap:** blitz normalizes Zernikes on a hardcoded
  `zk_r_outer = 4.18`, while `batoid.zernikeTA` fits on the traced model's own
  pupil. These coincide for `LSST_*` and `Rubin_v3.14_*` (pupilSize 8.3600 →
  radius 4.1800) but **not** for `Rubin_v1000_*` (8.3300 → 4.1650) — 0.36%,
  ≈183 nm of defocus. `_rescale_zk_domain` fixes the `zernikeTA` leg but the
  intrinsics-calib leg is added blind, because that product records no radius.
  **Leaving `opticsModel` at its default is the domain-safe choice.** If you
  change it, check `pupilSize` first:
  ```python
  import batoid; batoid.Optic.fromYaml('LSST_r.yaml').pupilSize
  ```
- The mask filename encodes a **fixed** orientation (band r, rtp 0°, az 45°)
  applied to all groups, while `opticsModel` tracks band. That asymmetry is
  intentional but worth confirming per campaign.

## Pipeline override anatomy

Write a thin YAML importing the production pipeline and setting only deltas:

```yaml
description: >
  <ticket>: what this run is.
instrument: lsst.obs.lsst.LsstCam
imports:
  - location: /abs/path/to/donut_viz_<checkout>/pipelines/production/lsstcam_usdf/<pipeline>.yaml
tasks:
  donutBlitzCornerTask:          # or donutBlitzFamTask
    class: lsst.ts.wep.blitz.donutBlitzCorner.DonutBlitzCornerTask
    config:
      wavefrontFit.nollIndices: [...]
      wavefrontFit.maskModel: "..."
      wavefrontFit.modelSpiderShadows: True
```

- **Use an absolute path, not `$DONUT_VIZ_DIR`.** Setup scripts may point that
  at a checkout shipping no blitz pipelines at all.
- `wavefrontFit` is a `ConfigurableField` subtask, so those fields are reached
  through it. `opticsModel` and `wfEstimationMode` sit on the **parent** task.
- **Verify the override actually won.** `pipetask build --show pipeline` lists
  `nollIndices` *twice* when a thin override layers over an import, so eyeball
  is not enough:
  ```bash
  pipetask build -p override.yaml --show "config=donutBlitzFamTask::wavefrontFit.nollIndices"
  ```
  This needs the AOS environment; with only the base stack the config formatter
  fails with `No module named 'lsst.ts.wep'`.

## ISR-only runs

Blitz tasks are monolithic: ISR runs **in-process** and is never persisted, and
their only outputs are results/zernikes/plot tables. **There is no setting to
make blitz write `post_isr_image`** — it would need a new Output connection.

To regenerate post-ISR pixels, run the classic pipeline's `isr` task alone. It
is defined in `donut_viz/pipelines/_ingredients/aosBaseIsr.yaml`
(`IsrTaskLSST`, `connections.outputExposure: post_isr_image`), reachable via:

```
<ticket pipeline> -> production/lsstcam_usdf/lsstCamCwfsUSDF_RefitWcsDanish.yaml
                  -> production/lsstCamRapidAnalysisPipeline_RefitWcsDanish.yaml
                    -> _ingredients/wepRefitWcsCwfsPipeline.yaml
                      -> _ingredients/aosBaseIsr.yaml      <-- isr
```

Import that leaf directly and declare a one-task subset. Measured footprint:
**24.5 MB median** per WAVEFRONT half-chip (`doVariance: False` plus
compression — well below the ~98 MB raw geometry implies), so ~343k datasets
≈ **8.3 TB**. Agree a deletion plan before generating them.
