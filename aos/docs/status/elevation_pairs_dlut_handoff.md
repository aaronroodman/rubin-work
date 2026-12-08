# Handoff: elevation pairs with the hexapod ΔLUT

> **Status:** current · **Last updated:** 2026-12-08 · **Kind:** working state (handoff)

**2026-12-08.** Aaron wrote the equations by hand; transcription and review in
`aos/elevation_pairs/elevation_pairs_equations.md` (`b336dbc`). The review derives
`R(Dev) + Π(Trim + dLUT)` from his page plus the ladders and T539, not from the pair
results. Waiting on his answers to its section 4 before any rerun.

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

**Sign tests (2026-12-06, after Aaron's review).**
- Hexapod frame: on 20260713, for all 10 axes and 958 visits, `uncompensatedPosition`
  equals the Trim exactly and `compensatedPosition` = Trim + LUT exactly. So LUT and Trim
  add in one frame and Trim + ΔLUT is the physical sign (Aaron's statement holds).
- Wavefront response to the LUT: 1,501 mid-night ΔLUT jumps on 71 nights with no Trim
  change (`optical_state` v22_12 batoid). Deviation jump / ΔLUT jump, Huber: M2_dz
  −0.51 ± 0.02, M2_rx −0.42 ± 0.03, Cam_dx −0.54 ± 0.02, Cam_dy −0.42 ± 0.02, Cam_rx
  −0.93 ± 0.02. The recovered deviation moves *opposite* to a hexapod move.
- So the Trim-free open-loop quantity is Deviation + P(Trim + ΔLUT), P = the 22/12
  projection; the repo's Deviation − Trim has the Trim sign reversed. In 5 min pairs the
  Trim term is small (≤ about 50 µm in Cam_dy over 70→30 deg), so the pairs barely see it;
  the ΔLUT term is large and decisive. With Deviation + P(Trim + ΔLUT) the old and v23
  epochs agree in 9 of 10 DOF (Cam_dy +90 / +114 µm, Cam_dx −585 / −494 µm, M2_dy
  +97 / +84 µm over 70→30 deg; bounce +268, −379, +80 µm).
- Closed-loop Trim steps also give negative responses (−0.04 to −0.74), but that test is
  confounded by the feedback (the step is set from the earlier deviation), so it is not
  evidence either way.
- Zero-Trim visits (868, 217 nights) cannot decide: per-visit deviation scatter (nMAD
  about 1,000 µm in Cam_dx, dy) exceeds the within-night ΔLUT spread. Their total ΔLUT
  does not show in the wavefront (a ≈ −0.07 for M2_dz): the constant part of ΔLUT tracks
  hardware zero-point changes, not misalignment.

**Aaron's formula, tested (2026-12-06).** state = (Trim + ΔLUT) − P(dev) is what the
`dlut_all` run computed. By month (202505 to 202511), Cam_dy state change over a 40 deg
elevation increase, v23 target +208 µm: (Trim + ΔLUT) − P(dev) gives −5921 to +2055 µm;
(Trim + P(ΔLUT)) − P(dev) −4083 to +2746 µm; (Trim − P(ΔLUT)) − P(dev) −150 to +256 µm in
every month. Same pattern in Cam_dx, M2_dy, Cam_rx. The recorded LUT inputs are not
stale (median 0.05–0.08 deg from the visit's own pointing), and the pair order is
consistent.

Reconciliation: `smatrix/ladder_slopes` (memory `trim-response-is-minus-s`, 84 ladders)
finds a Trim step d changes OPD − intrinsic by −S d. So the recovered P(dev) moves by
−P(d) for a Trim or LUT step d, and the combination in which ΔLUT acts like the Trim is
P(dev) + P(Trim + ΔLUT). That is Aaron's formula with the sign of P(dev) reversed, and it
is the form that works (old and v23 agree in 9 of 10 DOF). Unresolved: how this squares
with the earlier verification of Deviation − Trim.

**Open question for Aaron.** Is the recovered deviation's sign (opposite to hexapod
moves) known? If so, `open_loop.optical_state_dofs` (Trim − Deviation), the value_added
`_olr` columns and thermal_focus may carry the reversed Trim sign.

**Next concrete action.** Change the notebook's `USE_DLUT` path to Deviation −
Trim + P(ΔLUT) (or Deviation + P(Trim + ΔLUT) if Aaron agrees on the Trim sign), rerun,
compare old/v23 epochs and the bounce chain, then wrap.

**Tried and rejected.** Trim + raw ΔLUT (above); Trim − raw ΔLUT (over-corrects by
1.5–4×, wrong sign in M2_dy and M2_rx); "Trim only" over all nights (old-epoch slopes
off by up to 1,800 µm over 40 deg in Cam_dy).
