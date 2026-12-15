# Proposal: AIDonut in-focus CWFS products and a Danish comparison study

Status: proposed 2026-12-15, awaiting Aaron's approval.

## What the collection holds (Butler, 2026-12-15)

- `u/brycek/aos_ai_test_main/20261008` is a CHAINED collection of 233 runs:
  - `.../20261008T181652Z` holds the AIDonut output: `zernikes`, `zernikeEstimateRaw/Avg`
    and `donutQualityTable`;
  - `.../20261008T201543Z` holds only the donut stamps;
  - the other 231 runs are scichris's Danish CWFS runs (`u/scichris/aos_cwfs_danish/...`).
- **No AIDonut aggregate exists.** `aggregateZernikesRaw` and `aggregateAOSVisitTable*` in
  the chain come from the Danish runs. A read through the chain would quietly return
  Danish values. The build must read the run `20261008T181652Z` only.
- 4364 `zernikes` tables: 1091 visits × 4 corner detectors (191, 195, 199, 203 =
  R00/R04/R40/R44 SW0), on 18 nights from 20260315 to 20260428. Estimator:
  `EstimateZernikesAiDonutTask`.
- Each table has an `average` row and per-pair rows (an intra SW1 donut paired with an
  extra SW0 donut), with `Z*`, `Z*_intrinsic` and `Z*_deviation` in nm.
- Noll 4-19 and 22-26: the same 21 terms as `danish_1_3` dense.
- Every visit is the in-focus exposure of a FAM triplet (FAM extra + 1):
  - 920 BLOCK-T614 triplets;
  - 171 others: T720 36, T724 24, the T378/T379 ladders 39, and more.
- T614 coverage. `danish_1_3` has 966 T614 triplets on 15 nights. AIDonut covers 920 of
  them on 14 nights. It misses all of 20260619, 12 triplets on 20260315 and 8 on 20260409.
  The 2025 d14s T614 nights are not in it.

## Products: new variants, no new product

The chain below already exists for Danish. AIDonut gets one new variant at each step.

1. **`cwfs_tables` `d13-ai_donut_t614`**
   - fam_variant `danish_1_3`, collection the run `20261008T181652Z`.
   - Needs a new reader, `aidonut_zernikes`. The existing `d12-ai_donut` reader needs
     `aggregateZernikesRaw`, which this collection does not have.
   - The new reader reads the per-detector `zernikes` and keeps the `used` pair rows as
     `donuts.parquet` rows. Positions are taken as in the existing reader: field x↔y swap
     to CCS, then R(rotator) to OCS. Zernikes go from nm to µm. zk and zk_intrinsic are
     both kept.
   - Before the build, check the frame of the `Z*` columns: compare them with the
     `aggregateZernikesRaw` `zk_CCS` of the `d12-ai_donut` collection on a shared visit.
     Rotate to OCS with the in-focus visit's own rotator angle; d14s used the FAM key
     visit's angle, which is its known defect.
   - All 1091 visits go in. The 171 non-T614 visits cost nothing and could later serve
     the ladders' CWFS.
   - Cost: 4364 small Butler reads. If a timing test projects more than 20 min, I propose
     an sbatch job first.
2. **`wfs_corner_compare` `d13-ai_donut_t614`**: the d13 FAM DZ at each corner against the
   AIDonut CWFS. Gives per-corner Huber fits and the offsets.
3. **`cwfs_covariance` `d13ai-T614`**: the `cf`, `d2` and `d2_fam` samples and matrices,
   as for `d13-T614`.
4. **`ogk_covariance` `d13ai-T614`**: the same FAM as `d13-T614`, with the CWFS part from
   step 3. 5 passes, with the same validation table.

## Study: `aos/cwfs_aidonut`

Question: on the T614 triplets, how do AIDonut and Danish 1.3 dense in-focus CWFS Zernikes
compare with the Danish dense FAM at each corner, in offset, in its stability, and in
noise covariance?

All comparisons use the common triplets: AIDonut ∩ `d13-blitz_unpaired`, at most 920.
For a like-for-like comparison, the study recomputes OGK on that common subset with
`rubinwork.common.covariance.ogk_cov`. Product matrices are shown beside it.

PDF pages:

- coverage, and the 21-term Noll set;
- AIDonut − Danish CWFS, per corner and j: median and nMAD, OCS and CCS;
- offsets CWFS − FAM at the corner, per corner and j, for both estimators, with errors;
  Huber slope and Pearson r / Spearman rho;
- offset tracking: per-night median offset for both over the 14 nights, and against
  rotator angle and blur;
- covariance:
  - √diag per corner and j, for `cf` and `d2`, AIDonut against Danish (ratio);
  - correlation maps side by side;
  - the common-to-corners fraction of variance (power);
  - OGK spectra;
- cross-whitening: chi2/p of AIDonut samples under the Danish C, and of Danish samples
  under the AIDonut C. This tests shape agreement separately from amplitude.
- FAM k=1 diagonal against the per-corner CWFS mean, for both, as in the OGK primer.

Caveat: AIDonut is paired, and Danish 1.3 blitz is unpaired. `aos/blitz_vs_danish12` found
that unpairing alone shifts Z7 by +0.139 µm and Z6 by −0.112 µm (mean offsets, µm of
wavefront). Part of any AIDonut − Danish offset may come from pairing, not from the
estimator.

## Decisions for Aaron

1. Variant names `d13-ai_donut_t614` and `d13ai-T614`?
2. New study `aos/cwfs_aidonut`, or fold this into `aos/cwfs_covariance`?
3. Add the paired Danish 1.2 `d12-refitWcs` (it covers 2026) as a third comparator, to
   separate the pairing effect from the estimator?
4. Corner value from the pair rows, combined as for the other variants (the default), or
   from AIDonut's own `average` row?
