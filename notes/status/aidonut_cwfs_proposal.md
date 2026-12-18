# Proposal: AIDonut in-focus CWFS products and a Danish comparison study

Status: approved and done 2026-12-15 (builds 20261215; results in the aos/cwfs_covariance Log). The sections below describe the plan.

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

## Decisions (Aaron, 2026-12-15)

1. Names: `d13-ai_donut_t614` (cwfs_tables, wfs_corner_compare) and `d13ai-T614`
   (cwfs_covariance, ogk_covariance). Yes.
2. Fold into the `aos/cwfs_covariance` study. Keep its existing PDFs and add the AIDonut
   ones. No `aos/cwfs_aidonut` study.
3. Add Danish 1.2 paired (`d12-refitWcs`, through `cwfs_covariance` `d12-T614`) as a third
   comparator. `ogk_covariance` gains `d12-T614` and `d13ai-T614`, making four: d14s, d13,
   d12, d13ai. d12, d13 and d13ai are all dense (Noll 4-19, 22-26). d12 FAM has 1262 T614
   triplets on 32 nights, 15 of them in 2026.
4. Corner value: the median of the pairs (approved). The study measured mean against median: √var ratio 0.991 (dimensionless).
   - The `average` row is the plain mean of the `used` pairs: they agree to 6e-5 nm
     (largest over j, 40 tables).
   - `used` comes from ts_wep `CombineZernikesSigmaClipTask`, which clips 3 sigma on the
     deviation (maxZernClip 3, stdMin 0.005).
   - Each table has 4 pairs, of which 1-4 are used, median 3.
   - `wfs_corner_compare` takes the median of each corner's donuts, as for every other
     variant. The median and the mean of the used pairs differ by a median 13.6 nm
     (largest over j), and by up to 45 nm.
   - Recommended: keep the pairs and use the median, as for Danish, so the combination
     does not confound the comparison. Store the `average` row as well, and show on one
     study page how mean against median changes the covariance diagonal.

## Handoff (2026-12-18)

Done and pushed: b9e297c (reader and variants), ed4b544 (builds 20261215, first
comparison), ddac02a (d14s against AIDonut; Z6 is the nights), 5624b40
(`20261218_compare_ai_d13`, recovery and covariance), b2e23eb (`blocks/aidonut_coverage`,
missing-visit notebook for Bryce and Hurum). Results: `aos/cwfs_covariance/study.md` Log.

Next, Aaron's call:
- Send Bryce the under-response (gain 0.88 median; Z9, Z10, Z18 0.72-0.76; M1M3 B20
  ladder 0.46 ± 0.12) and the missing-visit notebook.
- When AIDonut covers the 2025 T614 nights and the S-matrix tests, rebuild the
  `d13-ai_donut_t614` chain and rerun `compare_ai_d13.py`; the ladder gain test then
  gets the large 2025 steps.

Tried and rejected:
- Reading AIDonut through the `u/brycek/aos_ai_test_main/20261008` chain: its aggregates
  are scichris's Danish runs. Read the RUN `20261008T181652Z` per-detector `zernikes`.
- The old `d12-ai_donut` reader: needs `aggregateZernikesRaw`, which this run lacks; the
  old AIDonut model also differs from v2 by up to 0.32 µm.
- "AIDonut Z6 offset depends on blur": within nights the slope is −0.04 ± 0.04 µm/arcsec;
  it was the nights, and the real cause is the gain below 1.
- Pearson r and Huber on the 4-corner-mean d14s d2: 19 trios carry d14s fit outliers
  (worst R44 Z10 −43.8 µm); use Spearman or cut at 8 nMAD.
- Mean of the used pairs as the corner value: √var 0.991 of the median's; kept the median.
