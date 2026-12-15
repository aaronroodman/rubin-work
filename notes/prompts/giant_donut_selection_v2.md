# giant_donut_pupil: selection v2 prompt (saved 2026-10-19, not yet run)

```
aos/giant_donut_pupil: improve the candidate-selection diagnostics (selection v2). Run it after the pupil pass is committed. Read study.md: the "candidate selection" Log entry. The code is code/candidates.py and code/select_candidates.py. Reuse the 4×4 ISR cache. Write a new study_run directory, 20261019_candidates_v2. Don't overwrite 20261018_candidates, because the fits cite it.

Aaron's review of v1: the selection is good for a first pass, but some clean donuts are missed (e.g. intra visit, raft R31: bright, clean donuts with no candidate circle), and it isn't clear which method is working. This pass adds diagnostics. It does NOT change the fit list.

1. Page 1, the full focal-plane mosaic (keep the quality circles), plus:
   - A small marker for every the_monster star at r = 7–14.5 AB mag over the whole field, including stars dropped by any cut. Use a marker shape per magnitude bin: 7–9, 9–11, 11–13, 13–14.5. Give a legend with the count per bin.
   - A small marker on every blind-detection peak that passed the peak cuts. Use a distinct marker for peaks with no catalog star within 0.5 r_out after the affine.
   Add the same markers to the per-raft and per-CCD zoom pages, and draw the CCD edges there too.

2. A reason code per catalog star, as a new column, also printed beside its marker on the zoom pages. The codes are: kept (and its iso_class), edge (donut not wholly on silicon), no_r_flux (r flux missing or NaN), out_of_mag, blitz_neighbour (with the blocking neighbour's id and distance), annulus, overlap. Also add a column for the nearest relevant neighbour: the nearest catalog star with mag_neighbour < mag_target + 4 (brighter neighbours always count), as the distance in units of r_out (dimensionless), with that neighbour's magnitude and the magnitude difference.

3. Checks:
   - The neighbour rule, for the overlap test, the annulus test and the nearest-neighbour column: a neighbour counts if it is no more than 4 mag fainter than the target (mag_neighbour < mag_target + 4; brighter neighbours always count). The refcat load must reach 14.5 + 4 = 18.5 mag. Report the limit used, and how many v1 overlap flags change under the rule.
   - Peak detection: alongside threshold_rel = 0.3, run a threshold at 5 sigma of the score map's robust noise. Report the peak counts for both, and the peaks found only by the 5-sigma threshold. Draw those with their own marker.
   - The blitz separation: report how many stars the scaled unblendedSeparation (818 pixels, about 2.4 r_out) rejects that have no neighbour within 2.0 r_out (680 pixels).
   - Stars with no_r_flux: say whether another the_monster band could supply a magnitude.

4. A tally page per visit and sensor class (science, SW0, SW1): catalog stars in 7–14.5 mag → on silicon → with an r magnitude → matched to a peak → isolated / marginal / blended / saturated. Also the count of unmatched peaks.

5. Diagnose the R31 intra example directly: for raft R31 on visit 2025102300340, list every donut visible by eye (from the peaks) that has no candidate circle, with its reason code. Save a zoom page of R31 with all the markers.

Galactic context, for the Log: the pointing is RA 34.03 deg, Dec −28.37 deg (l = 221.7 deg, b = −71.3 deg), already about 20 deg from the south galactic pole. A future giant-donut run should be requested near the pole (RA about 13 deg, Dec about −27 deg), but expect only a modest drop in density; most of the crowding comes from the 68 arcsec donut radius.

Output: the candidates PDF per visit, the candidates table (parquet and csv) with the new columns, and the tally. Write a Log entry, commit and push. Report back tersely:
- the tally numbers;
- the R31 diagnosis;
- the peak-threshold comparison;
- the blitz-separation finding;
- the change in overlap flags under the 4 mag neighbour rule;
- an scp command for the PDFs (laptop host slacrd, destination ~/Astrophysics/Claude/rubin-work/aos/giant_donut_pupil/output/).
Every number carries its quantity name and units.
```
