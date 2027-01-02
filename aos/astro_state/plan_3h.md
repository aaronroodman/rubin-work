# Plan 3h: extra-focal Z11 throughout, then decide on mode 8

> Status: proposed 2027-01-01, awaiting Aaron's approval.

## Why

The intra-focal Z11 carries an offset that depends on seeing (−0.061 µm per arcsec of mean
blur, intra minus extra +0.153 µm at every corner), while the extra-focal Z11 is nearly
blur-independent (−0.0075 µm per arcsec) and sits at the Batoid intrinsic (median −0.005 µm)
(`aos/intra_extra` Log, 2027-01-01). Z11 blurs the donut rim much as seeing does, so a
fitting trade between them is expected. The side mean, used today in both the FAM tables and
the corner deviations, carries half the intra offset: about +0.075 µm of Z11 at the corners,
which the corner recovery reads as about +300 µm of mode 8. Using extra-focal Z11 in both the
MIW and the corner deviation makes the Z11 intrinsic and the Z11 state consistent.

## Step 1: FAM tables with extra-focal Z11

- `rubinwork/products/fam_tables/builders/blitz_reader.py`: a per-Noll side choice, so the
  side mean is kept for every term except those listed, taken from the extra-focal donut
  (config `extra_only_noll: [11]`). Test: the listed term equals the extra side, the others
  equal the mean mode.
- New `fam_tables` variant `d14-sparse-z11x`: as `d14-sparse`, with `extra_only_noll: [11]`,
  restricted to the five nights the d14s MIW uses (20260315, 20260316, 20260317, 20260324,
  20260409). This is a Butler re-read of those nights' blitz tables (`mktable`), then the
  DZ fit. **Batch job: I will show you the exact submit command first.**
- Check: on the 301 MIW visits, DZ(k1, Z11) against the current build; its blur dependence
  should drop toward the extra side's.

## Step 2: rebuild the MIW

- New `miw` variants from `d14-sparse-z11x`, the same settings as the current d14s builds:
  `d14s-A_50_34_i_fsm_sparse_with22_z11x` (9 rotator bins) and its `_5rot` split
  (`split_js: [4]`, as now). **Batch job through `aos/run_snake.sh`: exact command first.**
- Compare with the current MIW: the Z11 maps (telescope-fixed part) and the per-visit
  50/34 states, in particular the mode-8 (M2 dz / Cam dz) amplitude the FAM states carry.

## Step 3: corner deviation with extra-focal Z11, against the new MIW

- `visit_pairs_lut` option `corner_z11: {side: extra, intrinsic: <miw variant>}`: for Z11
  only, the corner deviation is SW0 Z11 minus the new MIW at the SW0 point (the other terms
  unchanged: side mean minus Batoid), applied through the existing `z_correction` hook.
- Check on the science visits: the corner Z11 deviation's level, scatter, and dependence on
  blur, elevation and rotator angle, against today's.

## Step 4: is there Z11 left to correct, and mode 8?

- New LUT variants with step 3's corner Z11: `v23post-cells-10_10pt-az-z11x` (all 10 modes)
  and `-z11x-no8` (mode 8 dropped). Local builds, as `-no8`.
- Compare with `10_10pt-az` and `-no8`: the dz fight, the mode-8 amplitude in the pairs, the
  dz scatter and floors.
- Decision rule, for Aaron: if with extra-focal Z11 the mode-8 signal in the pairs falls to
  noise (no fight, no Z11 trend with elevation), drop mode 8; if a real Z11 change remains
  that mode 8 tracks, keep it and say what it costs.

## Output and cost

Code and Log entries in `aos/astro_state` (the intra/extra evidence stays in
`aos/intra_extra`). Two batch submissions (step 1 mktable, step 2 MIW build), each shown to
you before submitting; everything else local. No deletions.

## Not in this plan

What the AOS loop itself should do with Z11 (ts_wep or MTAOS using extra-focal Z11 for the
corner sensors) is a separate proposal once the results are in.
