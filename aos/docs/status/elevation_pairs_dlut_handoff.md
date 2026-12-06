# Handoff: elevation pairs with the hexapod ΔLUT

> **Status:** current · **Last updated:** 2026-12-06 · **Kind:** working state (handoff)

**Done and committed.**
- `value_added` group `dlut` (14 columns), library `rubinwork/common/hexapod_lut.py`,
  tests: `d53a4d1`, `cddaa38`. Backfilled 20250415–20261205, snapshot `20261206` current
  (`fc2fce7`). Schema: `value_added/docs/schema.md`, section `dlut`.
- Pairs notebook `aos/elevation_pairs/notebooks/elevation_pairs_bins_v2.ipynb` has a
  `USE_DLUT` switch (`216d536`) that sets Trim_eff = Trim + dLUT.

**In progress, not committed.** The notebook file holds the outputs of run
`20261206_bins_d14s_22_12_dt5min_del2p5_dlut_all` (103,433 pairs, 229 nights). That run
is **wrong** (below); do not wrap it. Its `note_figures/` were made with the
`20261122-aos-elevation-pairs` script.

**Finding.** Trim + raw dLUT moves the 70→30 deg chain far from the bounce (Cam_dy
−856 ± 152 µm against +268 ± 50 µm). Two fixes are needed, from pair slopes split at
20251209 (old) and 20251219 (v23):
1. ΔLUT must go through the 22/12 projection P (v-modes and back, `sparse_with22`
   estimator) before use: the deviation only sees P of a hexapod change. A pure 1 µm
   Cam_dy projects to 0.857 µm Cam_dy and 0.138 µm M2_dy.
2. The data want `dmt = Dev − Trim + P(ΔLUT)`, i.e. Trim_eff = Trim − P(ΔLUT). With it
   the old-epoch slopes over 40 deg move to the v23 ones in 9 of 10 hexapod DOF
   (Cam_dy +1586 → −93 against −208 µm; Cam_dx −156 → +582 against +392 µm); Cam_dz is
   the exception.

**Open question for Aaron.** The sign in (2) is opposite to "hexapod position = LUT +
Trim in the same frame". Either the compensationOffset axes are opposite in sign to the
MTAOS DOF, or the Deviation − Trim convention is. The nightly jump test (Trim jumps
anti-correlate with ΔLUT jumps, r = −0.76 to −1.00 in dz and tilts) looks like the
same-frame sign but is confounded: LUT updates were built from on-sky Trim, which was
then reset.

**Next concrete action.** Once the sign is settled: put P(ΔLUT) with that sign in the
notebook (`USE_DLUT`), rerun, compare old/v23 epochs and the bounce chain, then wrap.

**Tried and rejected.** Trim + raw ΔLUT (above); Trim − raw ΔLUT (over-corrects by
1.5–4×, wrong sign in M2_dy and M2_rx); "Trim only" over all nights (old-epoch slopes
off by up to 1,800 µm over 40 deg in Cam_dy).
