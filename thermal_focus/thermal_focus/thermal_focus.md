# Study: `thermal_focus` — the focus error as a function of temperature

> **Status:** current · **Last updated:** 2026-10-08 · **Kind:** reference (study)
>
> The elevation-hysteresis test and the within-FAM-block argument that earlier versions of this
> document carried have been **dropped from the study**, not merely from the report. The hysteresis
> result was a null one resting on a misreading of how the hexapod LUT handles elevation, and the
> within-block comparison measured the frozen commanded Trim rather than a focus prediction.

> **Code:** `code/` · **Notebooks:** `notebooks/`
> **Output:** `output/<YYYYMMDD>_tables/` (`thermal_focus.parquet`,
> `thermal_focus_t539.parquet`, `thermal_focus_truss_all.parquet`,
> `<fam_dir>/thermal_focus_fam.parquet`) and `output/<YYYYMMDD>_analysis/thermal_focus.pdf`

Prediction of the Rubin telescope's uniform-defocus error from thermal telemetry alone, so that
focus can be set open-loop from a table instead of being driven by the wavefront sensors. The
measurement is made on ordinary **science** exposures, whose four Corner Wavefront Sensors (CWFS)
the Consolidated Database (ConsDB) records for every visit, so the sample is the whole survey
rather than the few hundred dedicated Full Array Mode (FAM) visits.

**Result.** Five thermal channels — the Telescope Mount Assembly (TMA) truss temperature and the
four M1M3 bulk thermal gradients — fitted jointly with one band-independent Huber robust linear
model predict the focus error to **58.2 µm of equivalent hexapod dz** from an open-loop focus
nMAD of **336.8 µm**, which is 17% of the original scatter (dimensionless, residual normalized
median absolute deviation (nMAD) over open-loop focus nMAD). That residual is **in sample**,
fitted on every night; the 5-fold `day_obs`-grouped value is 59.9 µm, an optimism of 1.04
(dimensionless, night-grouped nMAD over in-sample nMAD) — see
[Why there are no folds](#why-there-are-no-folds). The truss temperature carries most of it at
**+125.09 µm of equivalent hexapod dz per °C**.

The same five coefficients, applied unchanged to the in-focus acquisition visits of the FAM blocks
on the Danish 1.2 wavefront retrieval, cut the scatter by **3.39x** (dimensionless, open-loop focus
nMAD 282.2 µm over residual nMAD 83.3 µm of equivalent hexapod dz, n = 1,346 visits over 43 nights)
— an independent sample through an independent retrieval. At the first visit after the initial
alignment block the predicted and settled focus agree with a difference of median **+57.3 µm** and
nMAD **153.8 µm of equivalent hexapod dz** over 163 nights; evaluating both the prediction and the
measurement at the first science visit after the block, which removes the alignment run's 17 min
delay entirely, that nMAD falls to **103.4 µm** over 145 nights.

**The one systematic the model does not capture is the start of the night.** The residual nMAD is
**84.9 µm of equivalent hexapod dz before 3 h after sunset against 54.9 µm after it** (a ratio of
1.55, dimensionless), with a +23.3 µm median bias early. It is a step, not a drift — flat from 3 h
to dawn — and it reads as thermal lag, the structure still shedding the day's heat while the
thermal channels report an instantaneous temperature. This is why every start-of-night number above
is worse than the whole-sample 58.2 µm, and it is the most promising place to improve the model.

## The response

For every visit the response is the focus error the closed loop had accumulated but not yet
corrected:

```
response [um of equivalent hexapod dz] = (v1_trim + MEASURED_SIGN * v1) / v1_per_um_dz
```

with `MEASURED_SIGN = -1` (dimensionless), so the response is `Trim − measured`. Here `v1` is the
amplitude of the first singular vector of the Active Optics System (AOS) sensitivity matrix —
v-mode 1, essentially uniform defocus.

The elevation- and temperature-dependent hexapod look-up-table (LUT) baseline is **deliberately
excluded**. A physical hexapod position is LUT + Trim, but the LUT term is a known commanded
function of elevation: it carries essentially the whole elevation dependence and about 37 times the
measured term's scatter, so including it would put a large elevation dependence into the response
that has nothing to do with the thermal question. Both commanded vectors come from the Engineering
Facility Database (EFD) through the value-added database, because the ConsDB copy of the Trim
reaches only about a third of science exposures.

### Units: equivalent hexapod dz

The response is expressed throughout as **equivalent hexapod dz [µm]**: the total defocus travel,
shared as 0.5 µm on the camera hexapod and 0.5 µm on the M2 hexapod. The conversion is
`v1_per_um_dz = 9.00851e-04` dimensionless v-mode-1 amplitude per µm of total dz travel, the mean
magnitude of camera degree of freedom (DOF) 5 and M2 DOF 0.

**The conversion is not exact at the percent level**, and is quoted to give a physical sense of the
size of a focus change rather than as a calibration. Three independent routes to it — the
camera-only inverse at −62.8389, the singular-value-decomposition minimum-norm solution at −63.2195
and the full 50-DOF pseudo-inverse at −63.9902 µm of equivalent hexapod dz per µm of wavefront —
agree only to 1.2% (dimensionless, spread over mean). The shared and camera-alone conventions
differ by a further 1.1% (dimensionless), 1110.1 µm against 1121.8 µm of hexapod dz per unit
v-mode-1 amplitude. Nothing in the study depends on the factor to better than that.

Both axes are genuinely **negative** — v-mode 1 per µm is −8.9144254e-04 for the camera hexapod
(DOF 5) and −9.1026032e-04 for M2 (DOF 0) — and `v1_per_um_dz_value` returns the magnitude
`0.5*(|c5| + |c0|)` **by design**, with the sign carried separately by `MEASURED_SIGN`. That is
not a lost sign. The two axes share a sign and agree to 2.1% (dimensionless), so their sum over
their mean is 2.00000 (dimensionless) — that factor of two is what makes the unit *total* travel
rather than one hexapod's.

The **shared** and **camera-alone** conventions are two ways of expressing one optical state, not
two estimates of one number. Per unit v-mode-1 amplitude they are 1110.1 µm and 1121.8 µm of
hexapod dz at the 50-DOF/34-mode projection, and 1108.9 µm and 1120.6 µm at 10/1. The study reports
the shared convention everywhere.

The sign of the measured term is a convention fixed by observation, not by a fit: on the
`BLOCK-T539` `infocus_initial_alignment` sequence the AOS answered a +3.87 µm of wavefront focus
error with −119.7 µm of camera hexapod dz, so the commanded motion opposes the measured Z4 and a
surviving measured residual enters the sum with the sign that cancels it.

Two unit traps apply when commanded vectors are added. The hexapod tilts `lut_dof3/4/8/9` and
the Trim `dof3/4/8/9` are **both in deg**, which is also what the v-mode basis expects — one
unit of DOF 3 moves the v-modes by 22.74 (dimensionless v-mode norm per unit DOF 3) against an
allowed range of 0.12, i.e. one degree rather than one arcsec. An earlier version of this
paragraph called the Trim arcsec, and `build_optical_state.make_commanded_projector` scaled the
LUT tilts by 3600 arcsec/deg to match; both were wrong, fixed in `090b185`.
`lsst.ts.intrinsic.wavefront.ofc_svd.DOF_UNITS_50` does label those four arcsec, so a
comparison against anything built on that convention — the bounce-test tables in particular —
needs the 3600 arcsec/deg scaling applied there instead. And the LUT covers only the 10
hexapod DOF, so the mirror bending entries are zero rather than absent.

### The measured term: recovered optical state, not four-corner mean Z4

Four field points cannot separate a field-constant defocus from real field tilt, so a four-corner
mean Z4 is an estimator of convenience. The fitted model instead uses the per-corner Zernike
**deviations** — the ConsDB total optical path difference (OPD) minus an intrinsic wavefront — run
through the OFC sensitivity-matrix singular value decomposition (SVD), recovering DOF and v-mode
amplitudes properly.

That recovery is a value-added quantity held in `value_added/output/aos_efd.duckdb` as one
`optical_state` variant per combination of scheme (`22_12`, what the AOS runs online, or `50_34`),
intrinsic route (`batoid`, the ts_ofc design intrinsic, or `miw`, the Measured Intrinsic Wavefront
evaluated at the corner field points) and OPD version. The deliverable model is fitted on
`v50_34__batoid__consdb_v1`, which is the only variant with rows; the other two are registered and
unpopulated.

The notebook `notebooks/corner_z4_vs_temperature_science.ipynb` uses the
four-corner mean Z4 instead, and is kept as the independent route to the same physical question.

## Sample

68,079 visits over 147 nights, `day_obs` 20251103 to 20260713, bands u g r i z y. The selection
funnel, printed by the build stage rather than summarised, because every stage of it has cost a
real misunderstanding at some point:

| step | count |
|---|---|
| visits with a recovered `v50_34__batoid__consdb_v1` optical state | 85,819 |
| joined to `visit_telemetry` gradients | 85,713 (99.9%) |
| joined to the quadratic radial terms | 85,819 (100.0%) |
| `img_type = 'science'` | 71,069 |
| in bands u g r i z y | 71,069 |
| excluding 8 LUT-epoch nights | −1,504 visits |
| excluding truss temperature above +20 °C | −217 visits on 2 nights |
| with a finite response | 69,348 |
| **with all five thermal features** | **68,079** |

Per band the sample is strongly uneven: i 26,763 visits, z 14,364, y 9,956, r 9,329, g 5,382 and
u 2,285. The report carries this night by night as a stacked bar chart, one bar per `day_obs`
coloured by band, which also shows the coverage: the nights are not evenly spread, the median night
contributes 482 visits and the busiest 905, and there is a gap through February 2026. The band mix
is why the model is fitted band-independent and then checked per band — u and g alone would be far
too thin to fit on.

The `day_obs` span is **set by the LUT epoch**, not chosen for convenience: the commanded baseline
has to mean the same thing on every night in the fit, and 20251103 to 20260713 is the range over
which one consistent hexapod LUT was in force. The eight excluded nights inside that range
(`LUT_EPOCH_OFFSET_NIGHTS`) ran a different hexapod LUT configuration; their per-night offsets sit
far from the rest because the commanded baseline itself changed.

The truss cut (`TRUSS_TEMP_MAX_C = 20.0` °C) removes an isolated warm population: 217 visits on
`day_obs` 20251118 and 20251119, spanning +22.88 to +25.07 °C. They are detached from the rest of
the sample by an empty interval of **5.1792 °C** — the largest gap anywhere above +14 °C runs from
+17.7016 to +22.8808 °C — so the 20 °C threshold sits mid-gap and the cut has no boundary
sensitivity. Removing them shifts the truss coefficient by 0.48% (dimensionless) and the
night-grouped residual nMAD from 60.1 to 59.9 µm of equivalent hexapod dz, so no conclusion turns
on it; the cross-validated R² improves from 0.474 to 0.518 (dimensionless) because the warm
outliers were inflating the variance being explained rather than being predicted.

The open-loop focus has median +172.2 µm and nMAD 341.2 µm of equivalent hexapod dz over the
69,348 visits with a finite response, and nMAD 336.8 µm over the 68,079 with all five features.
The truss temperature is filled by within-night interpolation for 6,254 of 69,348 visits (9.0%);
`truss_temp_mean_c_interpolated` is carried so the analysis can cut on it.

Feature ranges over the fitted sample, which bound where the model may be used:

| feature | mean | minimum | maximum | unit |
|---|---|---|---|---|
| `truss_temp_mean_c` | +11.278 | +3.877 | +17.702 | °C |
| `m1m3_z_gradient_c_per_m` | −0.0647 | −0.7692 | +0.6800 | °C per m |
| `m1m3_y_gradient_c_per_m` | −0.0196 | −0.1458 | +0.0332 | °C per m |
| `m1m3_radial_gradient_c_per_m` | −0.0167 | −0.2344 | +0.1374 | °C per m |
| `m1m3_x_gradient_c_per_m` | +0.0017 | −0.0179 | +0.0464 | °C per m |

The x gradient spans only 0.064 °C per m in total, so its large coefficient acts over a narrow
lever arm.

## The fitted model

One Huber robust linear model, band independent, on five thermal features. The pipeline is a
median imputer, a standardizing scaler, then `HuberRegressor`; the coefficients below are the
physical ones, recovered from the standardized fit and verified to reproduce the pipeline's own
prediction to 1.0e-12 µm of equivalent hexapod dz over all 68,079 visits.

```
response [um of equivalent hexapod dz, 0.5 um on each hexapod]

  = -1392.01
    +  125.09 * truss_temp_mean_c              [per deg C]
    -  811.32 * m1m3_z_gradient_c_per_m        [per deg C per m]
    - 1254.02 * m1m3_y_gradient_c_per_m        [per deg C per m]
    -  949.08 * m1m3_radial_gradient_c_per_m   [per deg C per m]
    - 3374.73 * m1m3_x_gradient_c_per_m        [per deg C per m]
```

The intercept is the response at zero in every feature. That is a long extrapolation from the
sample means above, so it is not a physically meaningful offset on its own, only the constant that
makes the five slopes land on the data.

The residual nMAD is **58.2 µm of equivalent hexapod dz**, fitted **in sample** on all 147 nights —
which is also the model an observer would be handed. The 5-fold `day_obs`-grouped value is 59.9 µm,
an optimism of 1.04 (dimensionless, night-grouped nMAD over in-sample nMAD).

### Why there are no folds

Any split of this sample **must be by night, never by visit**. Within a night the thermal telemetry
drifts slowly, so consecutive visits are near-duplicates in feature space: only **2.7%** of the
truss temperature's variance is within-night (dimensionless, within-night over total), while
**90.7%** of the open-loop focus variance is between nights. A visit-level split therefore lets a
model identify the night from its temperature and recall that night's offset, and would report a
number far better than the telescope would deliver on a new night.

**But the deliverable needs no split at all.** It is a low-dimensional linear Huber fit — one slope
per telemetry quantity plus an intercept, five slopes over 68,079 visits — and a model of that form
has no capacity to memorise a night, because there is nowhere for a night's identity to be stored.
In-sample and night-grouped residuals come out at 58.2 and 59.9 µm of equivalent hexapod dz, an
optimism of **1.04** (dimensionless). Every nMAD in the report is in sample, with that one number
quoted as the check; the fold machinery the study once carried has been removed.

The size of the trap is a statement about **model capacity, not about the sample**: the same
measurement on gradient-boosted trees over these same visits gives 3.1 (dimensionless), so a model
with the capacity to memorise a night does memorise it and would need the folds this linear fit
does not. That is why [Model choice](#model-choice) below is the one table still reported
night-grouped.

The sample's own structure is consistent with this: the per-night offset nMAD of 50.1 µm against a
within-night residual nMAD of 32.7 µm is a ratio of 1.53 (dimensionless, offset nMAD over residual
nMAD), so night-to-night offset variation is the larger of the two and is what a new night must be
predicted through. That is a property of the data, not a fold result.

### Model choice

Night-grouped 5-fold, truss plus the four M1M3 gradients, against the open-loop focus baseline of
336.8 µm of equivalent hexapod dz. **This is the one table in the study still reported
night-grouped, deliberately**: comparing a tree with a linear fit is exactly the case where the
grouping changes the answer, because the tree has the capacity to memorise a night and the linear
fit does not.

| model | residual nMAD [µm equiv hexapod dz] | cross-validated R² [dimensionless] |
|---|---|---|
| **Huber linear** | **59.9** | 0.518 |
| Ridge linear | 66.4 | 0.484 |
| RandomForest | 92.4 | 0.152 |
| HistGB | 99.4 | 0.254 |
| no model (open-loop focus itself) | 336.8 | 0.000 |

The response is close to linear and the trees are worse, fitting night-specific structure that
does not transfer to held-out nights. The linear fit is kept because it is interpretable as a
coefficient per °C and is what a look-up table needs.

### Settling the feature set

The primary evidence is the **controlled term sequence** on pages 6 to 8 of the report: each
candidate is added to a mean-truss-temperature baseline on its own and ranked by the residual nMAD
it leaves, then the same terms are added cumulatively strongest-first. All models in the sequence
are fitted and scored on the same 66,908 visits of 68,079 — the subset where the baseline and every
candidate are finite — so a term with sparser telemetry coverage is not credited with the easier
sample that implies. Ranking is on residual nMAD rather than a coefficient's formal significance,
because the scatter is what an open-loop correction is judged on.

The sequence presents the numbers and **does not pick a winner**. The choice weighs the residual
nMAD a term buys against the operational cost of carrying another telemetry channel: the quadratic
radial terms require `value_added/code/build_m1m3_thermal_r2.py` to have been run over the night,
and the camera-body temperature can drop out of the telemetry stream entirely. Changing the
delivered set is a deliberate hand edit of `thermal_focus_lib.DELIVERABLE_GROUPS`.

Beyond the thermal candidates, no feature set beats truss + the four gradients by more than 0.2%
(dimensionless, nMAD gain over the deliverable nMAD). Elevation, wind, camera-body temperature and
hexapod motion history each add nothing measurable as **regressors** — null results the analysis
still prints from `section_ablation`, though they no longer occupy a page of the report.

### Quadratic radial M1M3 terms

The four bulk gradients are all **linear**: the temperature field is fitted as
`T = a0 + a1·x + a2·y + a3·z` and as `T = a0 + a1·r + a3·z` over the 146 thermocouples in the
mirror glass. A field going as radius squared bends the mirror into a shape much closer to pure
defocus than a linear radial ramp does, and so is the term most likely to move focus — but no
linear gradient can express it. Three such terms are therefore computed and tested here, over
three thermocouple populations: the whole mirror, the M1 annulus alone (80 thermocouples, 2.997
to 4.197 m) and the M3 inner disc alone (66 thermocouples, 0.555 to 2.533 m). M1 and M3 are one
monolithic blank but two optical surfaces at different radii and curvatures, so a thermal
expansion confined to one of them is a different optical perturbation than the same expansion
over both.

They live in the value-added database's `m1m3_thermal_r2` table, built by
`value_added/code/build_m1m3_thermal_r2.py`; the reduction and the mirror split are documented in
[`value_added/docs/schema.md`](../../value_added/docs/schema.md). Two points about the unit matter
for reading a coefficient here:

- The coefficient is **°C per unit normalized radius-squared amplitude**, not °C/m². The
  quadratic shape is Gram-Schmidt orthogonalized against the constant, linear-radius and depth
  terms over each population's own sensor positions and scaled to unit root-mean-square. Fitting
  raw `r²` beside the linear terms is not viable: over M1's narrow annulus `r²` is 99.875%
  explained by them, a variance inflation factor of 801.8 (dimensionless).
- Because of that orthogonalization the coefficient carries **only** the radial curvature the
  linear terms cannot express, which is what makes it the right variable for an "above and beyond
  the gradients we already have" test rather than a second copy of the radial gradient.

Orthogonalizing against sensor *positions* fixes the design matrix, not the time series. The
quadratic terms remain correlated with the existing radial gradient over time — over the science
sample, Pearson r +0.8991 for the whole-mirror term, +0.4301 for M1 and +0.5571 for M3
(dimensionless, n = 68,079 visits; Spearman rho +0.7607, +0.3692, +0.4051) — because the upstream
radial gradient is itself fitted with no quadratic term and so absorbs whatever curvature exists.
That redundancy is a question for the regression, not for the reduction, which is why it is
answered here by partial correlation and a nested model comparison rather than by trying to remove
it upstream.

Section 5b of the analysis reports four things, in increasing strength of claim:

1. the **raw** Huber relation of each term to the focus error, with Pearson r and Spearman rho;
2. how much each **duplicates** the existing M1M3 radial gradient;
3. the **partial** correlation, with the truss temperature and the four bulk gradients regressed
   out of both the candidate and the response — the "above and beyond" test;
4. a **night-grouped nested** comparison, `GroupKFold` on `day_obs`, of the five-feature
   deliverable against the same features plus the candidates, scored on identical rows so a
   sparser candidate is not credited with an easier sample. Only this one is a performance claim.

A fifth row covers **substitution** rather than addition: the truss temperature plus the three
quadratic terms fitted in place of the truss plus the four bulk gradients, on the same rows. That
is the comparison a decision to switch from the gradients would rest on, and it is reported
separately because a term can add information without being a better replacement.

#### What the quadratic terms are worth

Measured over 68,079 science visits on 147 nights, `day_obs` 20251103 to 20260713. Raw and
partial Huber relations to the focus error, the partial being with the truss temperature and the
four bulk gradients regressed out of both sides:

| term | raw Pearson r | partial Pearson r | partial Spearman rho | partial slope [µm equiv hexapod dz per unit normalized r² amplitude] |
|---|---|---|---|---|
| whole-mirror `m1m3_r2_coeff_c` | −0.1306 | −0.0715 | −0.0689 | −115.4 ± 16.3 |
| M1 `m1_r2_coeff_c` | −0.2235 | −0.0641 | −0.2043 | −1992.2 ± 30.4 |
| M3 `m3_r2_coeff_c` | −0.1490 | −0.1342 | −0.0870 | −377.1 ± 14.4 |

All three correlations are dimensionless; the raw Huber slopes are −1515.7 ± 33.1, −5586.5 ± 75.1
and −2278.9 ± 53.3 µm of equivalent hexapod dz per unit normalized r² amplitude. Every partial
slope is many times its formal error, so the information is real, but every partial correlation is
small: the quadratic curvature is a **weak** predictor once the bulk gradients are in the model.

The night-grouped nested comparison is the performance claim, baseline residual nMAD 59.9 µm of
equivalent hexapod dz on the same 68,079 visits:

| added to the five deliverable features | residual nMAD [µm equiv hexapod dz] | gain [dimensionless, baseline nMAD over extended nMAD] | ΔR² [dimensionless] |
|---|---|---|---|
| whole-mirror term alone | 60.0 | 0.9988 | +0.0004 |
| M1 and M3 terms | 57.1 | **1.0484** | +0.0011 |
| all three terms | 57.8 | 1.0356 | −0.0001 |

The whole-mirror term adds nothing — it is the one most nearly duplicated by the existing radial
gradient, at Pearson r +0.8991. **The M1 and M3 split is what carries the new information**, a
4.8% reduction in robust residual scatter, and adding the whole-mirror term back on top of the
split makes it slightly worse, which is what redundancy looks like in a cross-validated score.
Splitting the mirror was therefore the part of the design that mattered, not the quadratic radial
shape by itself.

Whether to adopt the pair is **left to the reader by design**. The report's cumulative term sequence
shows the M1 quadratic radial term ranking second of the seven candidates on its own, and the
by-eye judgement weighs that against the operational cost: the terms exist only once
`value_added/code/build_m1m3_thermal_r2.py` has been run over the night, which the four bulk
gradients do not require. See [Settling the feature set](#settling-the-feature-set).

Substitution goes the other way. On the same 68,079 visits over 147 nights, the truss temperature
plus the four bulk gradients gives residual nMAD 59.9 µm of equivalent hexapod dz at R² +0.5181,
while the truss temperature plus the three quadratic terms gives 72.4 µm at R² +0.5008 — a ratio
of **0.8269** (dimensionless, gradient nMAD over quadratic nMAD), where above 1 would favour
switching. **The quadratic terms do not replace the bulk gradients**; the deliverable feature set
is unchanged, and the useful form of this result is the M1-plus-M3 pair added to the existing five
features.

One property of the reduction is worth knowing when the sample sizes differ: its coverage is
**higher** than the bulk gradients'. The upstream reduction NaNs an entire time sample if any one
thermocouple dropped out, while this fit groups samples by their finite pattern and reuses one
pseudo-inverse per pattern. On the science sample the quadratic terms resolve **100.0%** of visits
against 99.9% for the bulk gradients.

### The FAM truss cross-check compares commanded slopes

`FAM_TRUSS_SLOPE = 0.09634` (dimensionless v-mode-1 amplitude per °C) from the FAM Double Zernike
(DZ) fits is a slope of the **commanded Trim**, not of the response. The like-for-like science-image
test is therefore `v1_trim` against truss temperature, and it gives a pooled
**+0.09850 ± 0.00021 per °C**, consistent with the FAM value to within the study's 0.03 per °C
tolerance. Per-band slopes spread more widely
around it; a single band is not an independent measurement of this slope.

Comparing the fitted **response** coefficient against `FAM_TRUSS_SLOPE` instead is not a valid
cross-check — it compares two different quantities and produces an apparent 16.5% disagreement
that means nothing.

#### Where `FAM_TRUSS_SLOPE` comes from, and the truss expansion it implies

The constant is the Huber slope of v-mode 1 of the Trim against truss temperature over the
FAM DZ fits on the `fam_danish_1_2_0_wep17_6_1_refitWCS_bin2x` param_set. Two properties of that
measurement are load-bearing and are the reason the constant is a slope of the commanded Trim.

**The Trim falls into two populations that must be fitted separately.** v-mode 1 from the Trim
alone against truss temperature forms two bands of similar slope separated by an offset of
**+2.545** (dimensionless v-mode-1 amplitude) at fixed temperature, across an empty gap of 1.871
in the residual about a common line. Pooling them reverses the apparent correlation — a
Simpson's-paradox artefact:

| population | n [visits] | Huber slope [dimensionless per °C] | intercept [dimensionless] | Pearson r | Spearman rho |
|---|---|---|---|---|---|
| pooled (misleading) | 1,591 | +0.0799 ± 0.0017 | −2.105 | −0.051 | +0.425 |
| upper | 224 | +0.0740 ± 0.0036 | +0.204 | +0.734 | +0.726 |
| lower | 1,367 | +0.0963 ± 0.0013 | −2.342 | +0.902 | +0.869 |

`FAM_TRUSS_SLOPE` is the **lower** population's slope. The split is mostly but not purely
temporal — the upper covers 14 nights (day_obs 20251023 to 20251219), the lower 44 nights
(20251103 to 20260713), and three nights carry visits from both — so no single date boundary
defines it.

**The slope is what a thermally expanding steel truss predicts, to 14%.** Three conversions
chain together:

| quantity | value | source |
|---|---|---|
| d(v1) / d(truss T) | +0.09634 per °C (dimensionless v-mode-1 amplitude per °C) | Huber slope of the lower Trim population, n = 1,367 visits |
| v1 per hexapod dz | 9.0095 × 10⁻⁴ per µm | mean of the camera- and M2-hexapod dz coefficients of v-mode 1 |
| DZ(1,4) to hexapod dz | −1110.0 µm of hexapod dz per µm of wavefront | `U_eff[(1,4),0]` = −0.999919 (dimensionless) |

Dividing the first by the second gives **106.9 µm of hexapod dz per °C**, equivalently 0.0963 µm
of wavefront of DZ(k=1, j=4) per °C. A steel truss of the LTS-213 length — 7,835 mm from the
elevation axis to the top of the lower top-end right light baffle — expands **94 µm per °C** at a
coefficient of thermal expansion of 12 ppm per °C. The ratio is **1.14** (dimensionless, measured
over predicted). Attributing the excess to geometry alone would need an effective length of
8,911 mm; to material alone, 13.6 ppm per °C at the LTS-213 length. The LTS-213 assembly drawing
is at <https://docushare.lsst.org/docushare/dsweb/Get/LTS-213> and is not kept in this repository.

This is the *commanded* sensitivity. It does not conflict with the measured DZ(1,4) being nearly
uncorrelated with truss temperature (Huber slope −0.0330 ± 0.0052 µm of wavefront per °C, Pearson
r −0.124, Spearman rho −0.108, n = 1,591 visits): the hexapod is driven as though the truss were
expanding thermally, and what survives that correction is the response this study models.

**The hexapod LUT is two-dimensional**, in elevation and camera rotator angle, so neither
one-dimensional projection is a single curve and structure against rotator angle is not a defect.
v1 from the LUT against elevation traces parallel branches, one per LUT version, with the last LUT
change on or about day_obs 20251209. Restricting to day_obs ≥ 20251209 so one version is in force
gives a single-valued map over 5 deg × 10 deg bins in (elevation, camera rotator angle): 1,267
visits, 56 of 180 bins occupied, elevation 22.9 to 75.0 deg, rotator angle −70.1 to +60.2 deg.
The uniform defocus is no quieter after that change — median per-night nMAD 0.1670 µm of wavefront
over the 65 nights before against 0.2258 µm of wavefront over the 32 nights on and after — so the
intra-night focus excursions are not an artefact of an unsettled LUT version.

### Camera-body temperature

The camera-body `AverageTemp` from `lsst.MTCamera.utiltrunk_body` resolves 98.28% of visits against
the truss temperature's 100.00%, and is indistinguishable from the truss as a regressor. The two
thermometers correlate at **Pearson r +0.9943, Spearman rho +0.9928** over 66,908 visits, with a
Huber slope of **+0.8850 °C camera-body per °C truss**. Against the response the truss gives
**+109.16 ± 0.25 µm of equivalent hexapod dz per °C** (Pearson r +0.6328, Spearman rho +0.8190,
n = 68,079) and the camera body **+126.78 ± 0.27 µm per °C** (Pearson r +0.6271, Spearman rho
+0.8283, n = 66,908). The truss stays primary on physical grounds — it is the
load path setting the M1M3-to-camera spacing — and the camera-body channel is excluded because its
collinearity with the truss destabilises the truss coefficient.

### Residual shape, and where the model fails

The residual has a heavy, one-sided positive tail, which is why every fit here is robust rather
than least squares. Two residuals answer two different questions, and the study reports both:
about a **truss-only per-band** fit the positive excess is large, saying the truss relation alone
leaves a population of visits above it; about the **full five-feature** fit that asymmetry is
largely absorbed, saying the gradients account for much of it.

The operationally useful form of the tail is **where it falls in time**, not which band carries it.
Beyond 3 nMAD of the residual — a threshold of **174.5 µm of equivalent hexapod dz** — lie
**3.15%** of all visits against the 0.27% a Gaussian would put there, and that excess is not spread
evenly over the survey. Counted per night it concentrates on a handful of nights that the model
simply did not see:

| `day_obs` | visits beyond 3 nMAD | visits in the night | fraction [percent] |
|---|---|---|---|
| 20251214 | 314 | 314 | 100.0 |
| 20251216 | 251 | 251 | 100.0 |
| 20251220 | 162 | 192 | 84.4 |
| 20251124 | 95 | 162 | 58.6 |
| 20260424 | 231 | 521 | 44.3 |
| 20251117 | 34 | 98 | 34.7 |
| 20251108 | 109 | 338 | 32.2 |
| 20260524 | 180 | 710 | 25.4 |

Ranked over nights carrying at least 50 visits, since a night of a dozen visits reaches a high
fraction on one outlier and says nothing about the model. Two of the worst are the mid-December 2025
nights that are also outliers in the per-night median open-loop focus and in the Trim the alignment
block settled on, so that week is an excursion of the telescope rather than of one measurement.

An earlier one-sided-tail result quoted in the `correlations` study (beyond +3 nMAD 2.38/2.01/3.04/
0.88% against 0.25/0.38/0.34/0.04% below −3 nMAD) is **a different statistic** — measured on
`v1_total`, which includes the LUT, in dimensionless v-mode units over four bands, about a
truss-only per-band fit. It is not restated here as reproduced.

### Closed-loop performance: the measured deviation alone

The number the open-loop prediction is judged against is what the closed loop already achieves. That
is the measured v-mode-1 deviation on its own — no commanded Trim term and no thermal model — in the
same focus units:

```
closed-loop focus deviation [um of equivalent hexapod dz] = v1 / v1_per_um_dz
```

Over the 68,079 fitted visits its median is **−20.18 µm** and its nMAD **19.33 µm of equivalent
hexapod dz**, with the 1st to 99th percentile running −77.4 to +49.5 µm. Per night the median is
−17.76 µm with nMAD 12.46 µm over the 147 nights, and the typical within-night nMAD is 15.89 µm.

The standing offset of about −20 µm is not noise: it is the residual defocus the loop holds rather
than drives to zero. It is **stable over the season** — the nightly median against date has Huber
slope −0.01045 ± 0.01396 µm of equivalent hexapod dz per d, 0.7 standard errors, Pearson r −0.0504
and Spearman rho −0.0145 over n = 147 nights — so nothing is drifting that an open-loop term would
have to track.

The comparison that matters is one of **size**: the closed loop holds focus to about 19 µm of
equivalent hexapod dz once it has converged, while the open-loop focus the telescope starts a night
with scatters by 336.8 µm and the thermal model predicts it to 58.2 µm. The thermal term is for
getting close before the loop has anything to work with, not for competing with a converged loop.

The report carries this distribution over its **full** range on a separate page, which the summary
above crops: the measured `v1_dz` reaches −683.3 to +922.4 µm of equivalent hexapod dz across the
68,079 visits. On a logarithmic count axis those tails are visible against a core a few tens of
microns wide — the loop holds focus tightly almost always, and the rare visits where it does not
miss by hundreds of microns.

### Band independence and the filter look-up table

The model is fitted once for all bands. Fitting per band would let the coefficients change at every
filter change, injecting a step into the corrected residual where nothing physical has happened.
The three-way comparison of the median absolute step between consecutive visits within a night
tests exactly that claim:

| correction | band change [µm equiv hexapod dz] | same band | ratio [dimensionless] |
|---|---|---|---|
| open-loop focus | 18.3 (n = 1,132) | 8.7 (n = 66,800) | 2.12 |
| **per-band models** | **23.6** | 8.8 | 2.69 |
| shared thermal model | 18.8 | 8.7 | 2.15 |

Per-band fitting makes the band-change step **worse**, 23.6 against 18.3 µm of the open-loop focus
with no correction applied, while the shared model leaves it essentially unchanged at 18.8 µm. The
shared model is the right choice.

#### How well the filter LUT is working

That a filter change costs more than a same-band step is a statement about the **filter LUT**, which
is a separate question from the thermal model and is measured on the open-loop focus with no
correction applied. An exact filter LUT would move focus by zero on a filter change, so the signed
step across one is the LUT's own error.

| consecutive-visit pair | median signed step [µm equiv hexapod dz] | nMAD | n [pairs] |
|---|---|---|---|
| across a filter change | +0.80 | 26.8 | 1,132 |
| same band | −0.09 | 12.8 | 66,800 |

**The LUT carries no systematic offset in the mean** — the median step across a change is +0.80 µm,
within noise of zero — but it costs **2.09x the same-band scatter** (dimensionless, band-change nMAD
over same-band nMAD). So the error is per-transition rather than a single bias.

**Antisymmetry is what separates a filter offset from a focus drift.** A real difference in focus
between two filters reverses sign on the reverse transition, so the two legs of an ordered pair sum
to zero; two legs of the *same* sign are a focus drift that happens to straddle the change and would
have occurred without it. Over the pairs carrying at least 20 transitions in both directions:

| pair | forward [µm equiv hexapod dz] | reverse | sum |
|---|---|---|---|
| g↔i | −5.9 (n = 56) | −5.5 (n = 66) | **−11.5** |
| g↔r | +2.8 (n = 55) | −1.0 (n = 38) | +1.8 |
| g↔u | −1.3 (n = 20) | −4.7 (n = 24) | **−6.0** |
| i↔r | +3.4 (n = 67) | −6.6 (n = 109) | −3.2 |
| i↔z | +2.1 (n = 104) | +7.4 (n = 85) | **+9.5** |
| r↔u | −3.7 (n = 27) | +0.5 (n = 29) | −3.2 |
| r↔z | −3.0 (n = 32) | +5.3 (n = 56) | +2.3 |
| y↔z | −11.1 (n = 86) | +8.1 (n = 81) | −3.0 |

Five of the eight pairs sum to within about 3 µm of equivalent hexapod dz of zero, which is a real
antisymmetric filter offset the LUT is not applying. Three do not: g↔i at −11.5 µm, i↔z at +9.5 µm
and g↔u at −6.0 µm are the pairs whose steps go the **same** way in both directions, meaning the
step is a focus drift over the time a filter change takes rather than a property of the filters. The
measurement cannot say more than that on this sample — the rarer pairs carry a few dozen transitions
each, and nothing here separates the drift from the exchange mechanics.

The per-band median open-loop focus spans **−87.4 µm** (u, n = 2,285) to **+261.1 µm** (y,
n = 9,956) of equivalent hexapod dz, but that spread is not a filter offset: the bands are not
observed at the same times of night or the same temperatures, so it is largely the thermal variation
the model removes.

## FAM blocks: an independent sample and an independent retrieval

The in-focus `acq` visit of each Full Array Mode (FAM) triplet carries its own recovered optical
state, so the same open-loop focus can be read there. That sample is independent of the science
visits twice over: a different set of exposures, and the **Danish 1.2** wavefront retrieval
(`fam_danish_1_2_0_wep17_6_1_refitWCS_bin2x`) rather than the ConsDB corner-sensor Zernikes the
model was fitted on. It is therefore the strongest check the study has that the five coefficients
describe the telescope rather than one retrieval's quirks.

The science-visit coefficients are applied **unchanged** — nothing is refitted — to 1,346 in-focus
acquisition visits over 43 nights, `day_obs` 20251103 to 20260713:

| quantity | median | nMAD | unit |
|---|---|---|---|
| open-loop focus | +245.0 | 282.2 | µm equiv hexapod dz |
| after the thermal correction | +13.1 | **83.3** | µm equiv hexapod dz |

That is an improvement of **3.39x** (dimensionless, open-loop focus nMAD over residual nMAD), and
the residual median of +13.1 µm says the coefficients carry across to this retrieval with no
refitted offset. The residual nMAD of 83.3 µm is larger than the science visits' 58.2 µm, which is
expected: a different retrieval on a different sample.

Predicted against measured, the Huber slope is **+0.1163 ± 0.0143** (dimensionless, predicted per
measured) with Pearson r +0.1924 and Spearman rho **+0.7208** over n = 1,346 visits. The two
correlations disagree sharply and **the Spearman value is the one to read** — the relation is far
more monotonic than linear, and the slope well below unity reflects the few visits with large
measured focus dominating a least-squares view. The scatter reduction, not the slope, is the claim.

### DZ(k=1, j=4): the conversion, and a comparison not made

The defocused pair of each triplet carries its own measurement of the same physical quantity: the
Double Zernike (DZ) fit's term at focal (field) Zernike order k=1 and pupil Noll index j=4, read
from the `fam_dz` table as `dz_k1_j4` [µm of wavefront]. The conversion to focus units is

```
DZ_UM_PER_UM_WF = -63.9902 um of equivalent hexapod dz per um of wavefront
```

The analysis **does not compare the two**. The comparison the study once made was of their scatter
*within* one FAM block, which measured a timescale over which the quantity the model predicts does
not move, and it has been dropped along with the rest of the within-block material. A like-for-like
comparison of the FAM pair's defocus against the `acq` visit's recovered v-mode 1 would be worth
making, but it is a different measurement than the one that was there: the two differ in what they
average over — the whole focal plane against the four corner sensors — and in how they are
retrieved, and nothing here separates those two effects.

**Still unverified:** `fam_dz.v_modes` is built by a different engine than
`optical_state.v_modes`, and the two carry **opposite v-mode-1 sign conventions**. The DZ
coefficient columns used here are unaffected, but any future comparison of the two `v_modes`
columns must establish the relative sign first.

## The v-mode-1 conversion across projection schemes

The conversion is re-derived from the sensitivity matrix at each projection rather than assumed to
carry over, because the online system runs a different projection from the one the fit uses:

| scheme | v1 per µm total dz [dimensionless per µm] | shared [µm dz per unit v1] | camera-alone |
|---|---|---|---|
| 50 DOF / 34 modes | 9.00851e-04 | 1110.1 | 1121.8 |
| 22 DOF / 12 modes | 9.00942e-04 | 1109.9 | 1121.7 |
| 10 DOF / 1 mode | 9.01828e-04 | 1108.9 | 1120.6 |

The three agree to **0.108%** (dimensionless, spread over the 50/34 value), far below the fit's own
uncertainty, so the choice of projection does not affect any conclusion. The shared-against-
camera-alone difference of 1.1% is a definition choice, not a scheme uncertainty; conflating the
two comparisons is easy and wrong.

## DoF Trim from the thermal focus prediction

The response is one number per visit, a v-mode-1 amplitude. An observer acts on degrees of freedom
(DOF), so the measured amplitude is projected back into the DOF it is built from, using the
library's own inverse, `StateEstimator.get_dofs_from_vmodes`:

```
dof = normalization_matrix @ (v_modes @ Vh)
```

**`Vh[0]` alone is not the answer.** The normalization matrix is not optional: taking the raw right
singular vector gives a DOF vector whose forward projection is v-mode-1 amplitude +0.0141 with
another mode at 0.227, instead of the +1.0000000000 with a largest other mode of 2.6e-16
(dimensionless) that the normalized inverse round-trips to.

Setting every other v-mode to zero is **exact, not an approximation**. `Vh` is orthonormal, so the
result is the unique minimum-norm DOF vector consistent with the amplitude being projected — the
smallest motion that delivers the required defocus, which is what an observer wants.

At v-mode-1 amplitude 1.0 (dimensionless), `dof_set` `all_50` with 34 modes retained:

| DOF | index | value [µm per unit v-mode-1 amplitude] |
|---|---|---|
| camera hexapod dz | `dof5` | −645.6579 |
| M2 hexapod dz | `dof0` | −463.8983 |
| M1M3 bending mode B3 | `dof12` | +0.0094 |
| M2 bending mode B5 | `dof34` | +0.0076 |

The two hexapod dz values carry the defocus and move together in a fixed ratio, because v-mode 1 is
one direction in DOF space. The two mirror bending modes are real but tiny: at the 99th-percentile
absolute amplitude the correction asks for, 0.71710 (dimensionless), they reach only **6.7333 nm and
5.4145 nm**, so an observer applying this correction can leave them alone. M2 bending mode B4 does not
appear at all — it enters at +0.0002 µm per unit v-mode-1 amplitude, below even those two.

### The Trim the correction would command

The quantity worth tabulating is the motion an observer would command, not what is left over after
commanding it. The predicted focus error is converted back to an amplitude,
`v1_applied = predicted focus error × v1_per_um_dz`, and back-projected. The commanded Trim term
enters the response with a positive sign, so the amplitude needed in the Trim to cancel a predicted
error is that error in v-mode-1 units, with **no sign flip**. Over the 68,079-visit sample:

| DOF | median | nMAD | 1st pct | 99th pct | unit |
|---|---|---|---|---|---|
| camera hexapod dz | −85.1908 | 188.2473 | −433.7871 | +425.2838 | µm |
| M2 hexapod dz | −61.2087 | 135.2537 | −311.6714 | +305.5618 | µm |
| M1M3 bending mode B3 | +1.2389 | 2.7376 | −6.1848 | +6.3085 | nm |
| M2 bending mode B5 | +0.9962 | 2.2014 | −4.9734 | +5.0728 | nm |

These are the predicted correction, so they move with the fit: the values above come from the
**in-sample** prediction on every night, not from an out-of-fold stack. The histograms in the report
clip their axes to the **0.25th to 99.75th percentile** rather than the 1st to 99th, so the tails
that matter operationally — the nights asking for the largest motion — stay visible.

The correction asks for **hundreds of µm** of hexapod dz and **single-digit nm** of either bending
mode, which is the practical statement: this is a two-axis hexapod correction and the mirror figure
can be left alone. How well the correction works, rather than how large it is, is what
[The fitted model](#the-fitted-model) measures.

### Start of night

The first visit of a night is the one an open-loop focus setting has to be right for, before any
wavefront measurement has been folded in, so the Trim the correction asks for there is the size of
the motion that matters most. Over 147 nights, MJD 60983.202 to 61235.045:

| DOF | median | nMAD | slope against date, per d | unit |
|---|---|---|---|---|
| camera hexapod dz | −106.0251 | 192.7906 | +0.52602 ± 0.21974 | µm |
| M2 hexapod dz | −76.1779 | 138.5180 | +0.37794 ± 0.15788 | µm |
| M1M3 bending mode B3 | +1.5419 | 2.8037 | −0.00765 ± 0.00320 | nm |
| M2 bending mode B5 | +1.2399 | 2.2545 | −0.00615 ± 0.00257 | nm |

Every row gives the same significance, **2.4 standard errors** (Huber, n = 147 nights), the same
Pearson r **+0.1834** and the same Spearman rho **+0.2214** — with the sign reversed on the two
bending modes — because all four DOF are a fixed multiple of the one v-mode-1 amplitude. That is a
property of the projection, not four independent measurements.

At 2.4 standard errors over 147 nights this is a **weak positive trend, not a detection**: the Trim
the correction asks for at the start of a night is mostly scatter about a fixed offset. It is worth
re-testing as the season lengthens rather than quoting as a measured drift. The report's
start-of-night panels therefore show the points alone, with no median line and no fitted line drawn
over them — a drawn line at 2.4 standard errors reads as a result the measurement does not support.
The slopes stay in this table, where their errors are visible beside them.

The start-of-night spread is **larger than the night-to-night spread of the rest of the night**.
Comparing like with like — both statistics over the same 147 nights — the camera hexapod dz has nMAD
192.7906 µm at the first visit against 165.4082 µm across the per-night medians, a factor of
**1.17** (dimensionless, start-of-night nMAD over per-night-median nMAD). The ratio is the same
1.17 for all four DOF, for the same reason the correlation coefficients are.

A first visit needing a larger correction than the night's own centre is consistent with the
telescope being furthest from thermal equilibrium at the start of a night, but that is an
interpretation: this study measures the spread and does not separate a loop-convergence transient
from a genuinely larger thermal excursion.

### Against the Trim the initial alignment block settled on

Every residual above is against the optical state recovered from the corner wavefront sensors, which
is the quantity the model was fitted to. `BLOCK-T539` is the initial alignment block run at the start
of each night, and it converges the commanded Trim without reference to the thermal telemetry, so the
Trim it arrives at is an **independent** measurement of the focus the telescope actually needed.

The two epochs compared are the **first** visit of the block's start-of-night run, whose thermal
telemetry feeds the prediction, and the **last** visit of that run, whose Trim is the settled value.
Per night, the exposures of `img_type` `science` or `acq` are sorted by `seq_num`, the first 10 are
taken, those carrying a `BLOCK-T539` program are selected, and the run is extended through the
contiguous `seq_num` from the lowest of them. Biases and darks are skipped by the `img_type` filter,
and `cwfs` is excluded because a wavefront pair is not the alignment exposure itself.

Two properties of the block that the selection has to accommodate:

- **Two program labels exist** — `BLOCK-T539` (166 nights) and `BLOCK-T539_hexapods` (12 nights), the
  latter a November 2025-era label — so the match is on the `BLOCK-T539` prefix.
- **The run is not a fixed 10 exposures.** Over the 178 selected nights the median is 17, the
  minimum 2 and the maximum 45 exposures (16 as the median over the 163 that survive the cuts);
  long runs are one label running 20 or more contiguous `acq`, not two chained. So the
  separation between the two epochs varies by night, and the run length is carried per night rather
  than assumed. 118 of 178 nights also have further block exposures later in the night, which is what
  the start-of-night restriction excludes.

The block is genuinely converging the Trim across the run: the camera hexapod dz Trim changes by a
median of **−253.9 µm** over it, and 170 of 178 nights move it by more than 1 µm.

**How long the block takes, measured rather than assumed.** The separation between the two epochs is
a wall-clock delay, so the report measures it: first exposure start to last exposure end,
`run_duration_min`. Over the 163 nights the median is **17.2 min**, the 16th to 84th percentile
7.4 to 31.1 min, and the range 1.1 to 274.0 min. The distribution is **bimodal, and the split is by
date**: the median is 23.1 min over the 58 nights before 2026-02-01 and 8.0 min over the 105 nights
from then on, so the block was shortened partway through the season. That delay is the leading
systematic in the comparison below, which is why the next subsection removes it.

**The shortened block is not reliably short, and the reason is not the alignment.** After
2026-02-01 the block should run close to a fixed length, and the report tabulates every night of
that epoch falling outside `T539_NOMINAL_DURATION_MIN = (6.0, 9.0)` min: **42 of 105 nights**, 3
under and 39 over, against 63 nominal. Tabulating the exposure count beside the duration separates
the two candidate explanations, and the answer is clear from minutes per exposure:

| `day_obs` | duration [min] | exposures | min per exposure | min after 0 deg twilight |
|---|---|---|---|---|
| 20260602 | 274.0 | 24 | 11.42 | 94.3 |
| 20260302 | 144.7 | 20 | 7.23 | 66.5 |
| 20260709 | 110.1 | 32 | 3.44 | 50.7 |
| 20260515 | 87.3 | 6 | 14.56 | 82.6 |
| 20260528 | 66.1 | 36 | 1.83 | 82.3 |

A nominal night runs about **0.9 min per exposure**. The long nights do not carry more exposures —
20260602 takes 274 min over just 24 exposures and 20260515 takes 87 min over 6 — so the block is
**not iterating further to converge**; the delay sits *between* exposures and is readout, slew or
an operator pause. That makes the long tail an operations artifact rather than an AOS convergence
problem, and it means the block's length is not a usable proxy for how hard the alignment was.

Time after sunset does not explain it either: most of these nights start 45–95 min after the 0 deg
crossing, the same as normal ones. The three 1.1 min / 2-exposure nights (20260705, 20260527,
20260714) are truncated blocks that never really ran.

Of 178 nights with a start-of-night run over `day_obs` 20251102 to 20260714, **163** survive the same
cuts the science sample takes — 8 LUT-epoch nights and 2 nights above 20 °C truss temperature. On
those 163 nights, with the prediction back-projected through v-mode 1 and every fit Huber:

**Prediction quality at the first visit after the initial alignment.** The quantity the comparison
turns on is one number per night, not four: the v-mode-1 amplitude the block settled on, converted to
microns of equivalent hexapod dz — `v1_dz`, actual against predicted. Over the 163 nights:

| quantity | median | nMAD | unit |
|---|---|---|---|
| actual `v1_dz`, from the settled Trim | +250.2 | 332.9 | µm equiv hexapod dz |
| predicted `v1_dz`, from the thermal telemetry at the run's first visit | +170.6 | 313.0 | µm equiv hexapod dz |
| **actual − predicted** | **+57.3** | **153.8** | µm equiv hexapod dz |

with Huber slope **+0.578 ± 0.025** (dimensionless, predicted per actual), Pearson r +0.387 and
Spearman rho **+0.737** over n = 163 nights. The nMAD of the difference, 153.8 µm, is the figure to
quote for how well focus can be set at the start of a night from telemetry alone — larger than the
58.2 µm the model reaches on the science sample, because the two epochs are separated by the whole
alignment run and the block's own convergence is not error-free.

**Pearson and Spearman disagree, and the Spearman value is the one to read.** The relation is far
more monotonic than it is linear, because a few nights with large commanded Trim dominate a
least-squares view of it. That gap is why every fit here is Huber rather than ordinary least squares,
and why both statistics are reported.

#### Removing the delay: the first science visit after the block

The comparison above pays for the delay twice — the prediction is made at the run's start and the
Trim is read 17 min later on a typical night, and the actual side is the block's own convergence
rather than a measured wavefront. Both go away if the prediction is compared instead against the
**open-loop focus of the first science visit after the block ends**, which is a recovered optical
state like every other row in this study.

The matching visit is the lowest `seq_num` after the run that passes the same `img_type` and `band`
filters as the science sample, so it is a visit the fitted sample contains.

**Both sides are evaluated at that same visit.** The prediction is formed from the thermal telemetry
of the science visit itself, not from the telemetry at the block's start, so there is no time gap
left to correct for and no nights need be cut. The gap from the block's end to the visit,
`gap_to_sci1_min`, is still carried, but as a diagnostic rather than a selection: a long gap means
the block's converged Trim is stale by the time the science exposure is taken, which is a property
of the night and not of the prediction.

Over the **145** nights that have such a visit with a recovered state:

| quantity | value | unit |
|---|---|---|
| Huber slope, predicted per actual | +0.814 ± 0.016 | dimensionless |
| Pearson r | +0.598 | dimensionless |
| Spearman rho | +0.856 | dimensionless |
| actual − predicted, median | +22.6 | µm equiv hexapod dz |
| **actual − predicted, nMAD** | **103.4** | **µm equiv hexapod dz** |

Against the 153.8 µm the delayed comparison leaves, removing the delay **cuts the residual scatter
by a third**, and the slope moves from +0.578 ± 0.025 to +0.814 ± 0.016 — much closer to unity, so
the prediction is not just correlated with the focus needed but close to the right size. Spearman
rises from +0.737 to +0.856. The remaining 103.4 µm is still well above the 58.2 µm the model
reaches across the science sample, which is the expected direction and is quantified in
[the intra-night section](#intra-night-variation-the-prediction-is-worse-early): the start of a
night is where this prediction is at its worst.

**An earlier version of this comparison cut on the gap instead, and the cut was not worth it.** It
predicted at the block's first visit and kept only the nights whose block-to-science gap was under
5 min. That cost 112 of the 145 nights — the block is normally followed by a slew and a filter
change, so the median gap is 12.3 min and even on the 79 nights where the science exposure is the
very next `seq_num` the median gap is 5.8 min. The 33 survivors gave a lower residual nMAD, 91.1 µm
against 103.4 µm, and a slope of +0.866 ± 0.029. That looks better and is worse evidence: the cut
selects thermally still nights (truss drift nMAD 0.131 °C against 0.205 °C uncut), which is the very
condition the prediction is being tested under, so the 91.1 µm is a best case rather than an
expectation. Predicting at the visit gets the delay to exactly zero on 4.4× the nights, so it
replaced the cut and `T539_SCI1_MAX_GAP_MIN` was retired.

Six nights lie beyond 4 robust deviations of the difference and are labelled on the report's
scatter. The worst two, **20251214** (+2808.8 µm) and **20251216** (+2733.1 µm), carry gaps of 32.7
and 70.8 min and are also outliers of the settled-Trim comparison below, where the block drove the
camera hexapod dz Trim past −1600 µm. **20260424** (+2058.1 µm, gap 4.6 min) is the one that fails
with no delay to blame. These are nights the telescope was far from its usual state and the thermal
model did not see it coming, not failures of the matching.

#### Intra-night variation: the prediction is worse early

The model carries no time-of-night term — it sees five thermal channels and nothing else. So a
systematic shape in its residual against time of night is a statement about the telemetry, and the
report plots one: the residual against hours since the night's own **geometric sunset**, the 0 deg
solar altitude crossing. Sunset is used rather than the night's first exposure because it moves by
about 1.9 h over the season, which is the same size as the effect below; a first-exposure reference
would smear it away.

**The prediction is markedly worse in the first few hours**, and this is a step rather than a drift.
Over the 68,079 science visits in 10 equal-count bins:

| hours after sunset | residual median [µm equiv hexapod dz] | residual nMAD [µm equiv hexapod dz] | n visits |
|---|---|---|---|
| 0.98 – 2.70 | **+24.4** | **87.6** | 6,808 |
| 2.70 – 3.75 | +2.4 | 68.1 | 6,808 |
| 3.75 – 4.79 | −0.5 | 57.0 | 6,808 |
| 4.79 – 5.77 | +1.6 | 54.2 | 6,808 |
| 5.77 – 6.71 | −3.6 | 59.2 | 6,807 |
| 6.71 – 7.60 | −6.8 | 54.6 | 6,808 |
| 7.60 – 8.43 | −4.7 | 57.1 | 6,808 |
| 8.43 – 9.37 | −3.3 | 54.1 | 6,808 |
| 9.37 – 10.60 | −3.8 | 47.6 | 6,808 |
| 10.60 – 12.93 | +0.9 | 48.3 | 6,808 |

Split at `EARLY_NIGHT_SPLIT_H = 3.0` h after sunset: residual nMAD **84.9 µm** before against
**54.9 µm** after, a ratio of **1.55** (dimensionless, early over late), with a median bias of
**+23.3 µm** early against −2.4 µm late. Both the bias and the scatter are flat from 3 h to dawn.

**Report the step, not the slope.** A straight line through the whole night gives −0.98 ± 0.47 µm of
equivalent hexapod dz per h on the binned median — only 2.1 standard errors — and −2.48 ± 0.55 µm
per h on the binned nMAD. The line is pulled down by the long flat tail and badly understates a
transient confined to the first 3 h, which is why the report states the split.

This is what a **thermal lag** looks like: early in the night the structure is still shedding the
day's heat, so a temperature read at that moment does not yet describe the focus the glass is
heading for. It also explains why the start-of-night comparisons above land at 103–154 µm while the
whole-sample model reaches 58.2 µm — the start of night is not a harder epoch by accident, it is the
epoch where the model's one assumption, that instantaneous temperature determines focus, is least
true. The obvious things to try are a time-since-sunset term or a truss-temperature **rate**; see
[Outstanding work](#outstanding-work).

**The outlier nights.** Over these 163 nights the camera hexapod dz Trim the block settled on has
median −249.78 µm and nMAD 261.83 µm. Six nights lie beyond 4 nMAD of that, all on the large-negative
side, and they carry the table the report gives them its own page:

| `day_obs` | seq_num first | seq_num after | truss temp first [°C] | truss temp after [°C] | predicted `v1_dz` [µm] | actual `v1_dz` [µm] | Camera dz Trim after [µm] | M2 dz Trim after [µm] | z [dimensionless] |
|---|---|---|---|---|---|---|---|---|---|
| 20251214 | 720 | 743 | +8.72 | +8.45 | −210.8 | +2627.9 | −1659.1 | −916.5 | −5.4 |
| 20251215 | 7 | 30 | +10.73 | +10.70 | −206.7 | +2746.5 | −1670.9 | −1045.5 | −5.4 |
| 20251216 | 9 | 36 | +12.67 | +12.73 | +23.1 | +2914.4 | −1779.1 | −1101.1 | −5.8 |
| 20251217 | 17 | 40 | +13.28 | +13.23 | +289.9 | +3227.6 | −1977.0 | −1210.1 | −6.6 |
| 20260424 | 43 | 72 | +10.60 | +10.29 | −53.9 | +2346.1 | −2417.4 | +484.8 | −8.3 |
| 20260428 | 7 | 16 | +10.91 | +10.93 | +57.8 | +2367.3 | −2143.4 | +77.5 | −7.2 |

Every `v1_dz` column is µm of equivalent hexapod dz; `z` is the night's deviation over the nMAD of the
163 nights, on the camera hexapod dz Trim axis. The two truss columns say how far the thermal state
moved while the block ran — on these nights, by less than 0.35 °C, so the prediction is not stale.

The actual `v1_dz` on these nights runs **+2346 to +3228 µm of equivalent hexapod dz** against a
predicted **−211 to +290 µm**: the model did not see any of them coming. Four of the six are
consecutive nights in mid-December 2025, and 20251214 and 20251216 are also the two worst nights in
the per-night residual outlier count, so that week is an excursion of the telescope rather than of one
measurement. An outlier here is a night on which the alignment block asked for an unusual amount of
focus, which is not by itself a failure of the thermal prediction; the predicted column on the same
row says whether the model saw it coming, and on these nights it did not.

**The per-hexapod split carries no optical meaning.** The alignment is free to put focus on either
hexapod, and does: it leaves the camera hexapod dz Trim at exactly zero on 8 of the 163 nights and the
M2 hexapod on another 8. That is why the comparison is made on `v1_dz` and not per hexapod. For the
record, the per-DOF rows over the same 163 nights:

| DOF | Pearson r | Spearman rho | Huber slope | actual − predicted, median | nMAD | unit |
|---|---|---|---|---|---|---|
| camera hexapod dz | +0.1123 | +0.2701 | +0.445 ± 0.105 | −99.763 | 239.279 | µm |
| M2 hexapod dz | +0.5819 | +0.7120 | +1.406 ± 0.100 | +77.599 | 140.011 | µm |
| M1M3 bending mode B3 | +0.0840 | +0.1022 | +3.530 ± 5.981 | −67.368 | 148.561 | nm |
| M2 bending mode B5 | +0.0914 | +0.1115 | +3.642 ± 5.209 | −48.458 | 107.824 | nm |
| v-mode-1 amplitude of the pair | +0.3870 | +0.7375 | +0.874 ± 0.041 | +0.052 | 0.139 | dimensionless |

The slope is dimensionless in every row, actual per predicted in that row's own unit. The combined
row projects the pair onto the v-mode-1 direction,

```
combined v-mode-1 amplitude = (dof5 x u5 + dof0 x u0) / (u5^2 + u0^2)
```

with `u5` and `u0` the unit content from the table above, and is the row the `v1_dz` comparison is
built from.

**The two mirror figure DOF cannot show a correlation at this amplitude.** v-mode 1 contains
**+9.390 nm** of M1M3 bending mode B3 and **+7.551 nm** of M2 bending mode B5 per unit amplitude,
against −645.7 µm and −463.9 µm for the two hexapod dz, so over these nights the predicted bending
Trim spans only **8.485 nm** and **6.823 nm** while the actual Trim has a standard deviation of
**242.6 nm** and **170.7 nm** — larger by factors of **28.6** and **25.0** (dimensionless, actual
standard deviation over predicted span). Whatever sets the mirror figure Trim, it is not this focus
correction, and the Huber slopes of +3.530 and +3.642 are consistent with zero at well under one
standard error of unity.

## Code

| file | role |
|---|---|
| `rubinwork/thermal_focus/lib.py` | the response definition, the conversions and the feature groups — one definition, so nothing can drift |
| `code/run_thermal_focus.py` | build: the value-added database plus live ConsDB, writing four cached tables |
| `rubinwork/thermal_focus/fit.py` | the fitting core: the models, night-grouped evaluation, the block assignment and the diagnostics |
| `code/run_thermal_focus_analysis.py` | the analysis: sixteen sections and one 26-page document, no network |
| `trim_calculator/code/trim_calculator.py` | the standalone online calculator: numpy and pyyaml only, no repository imports |
| `trim_calculator/code/trim_coefficients.yaml` | the fitted coefficients the calculator reads, with units and provenance |
| `trim_calculator/code/test_trim_calculator.py` | the calculator's tests, data in `trim_calculator/code/trim_test_cases.yaml` |

### The network seam

Only one quantity forces a network call. `truss_temp_mean_c` is **not a stored column**: it is
computed inside `value_added/code/efd_db.py` (`join_consdb`) as the mean of the
`tma_truss_temp_pxpy` and `tma_truss_temp_mxmy` thermometers and then interpolated within the
night, so there is no offline route to the study's headline regressor. That is why the build and
analysis stages are separate: the build pays the network cost once and caches to parquet, and the
analysis needs no network at all, which is what makes iterating on a fit cheap.

The seam is load-bearing, and the database-wide truss-temperature page in the report does not
breach it. That page shows the mean truss temperature on every exposure in the database, which needs
the same ConsDB-derived column over 366 nights rather than the fitted 147 — so it is served by a
**fourth build-stage cache**, `thermal_focus_truss_all.parquet`, written by
`run_thermal_focus.load_truss_all`. The analysis reads the parquet and makes no call of its own. That
stage queries **one night at a time**, which is a correctness requirement and not an optimisation:
`interpolate_within_night` must not interpolate across a night boundary, so a single query spanning
the survey would give wrong values. It is the most expensive stage in the build, which is why
`--only-truss-all` exists.

**The intra-night page does not breach the seam either, and needs no cache.** Time since sunset is a
function of `day_obs` and `obs_start_mjd`, both already in the cached parquet, so the analysis
solves it locally through `common.utils.evening_twilight_mjd` — astropy's built-in solar ephemeris,
no network and no JPL kernel. The crossing is solved once per night rather than once per visit, so
the whole 68,079-visit sample costs 147 ephemeris solves.

The same quantity is also now a **stored column** of `visit_telemetry` (`min_after_twilight`,
`min_after_twilight_18deg`, `sun_alt_deg`; see
[the value-added schema](../../value_added/docs/schema.md)). This study computes it rather than
reading it, because the cached parquet predates the column and recomputing costs nothing; a future
rebuild could take it from the join instead.

The DuckDB file lock is process-wide and excludes readers as well as writers, so every connection
is read-only; a stray read-write connection blocks every other process, including a running build.

This topic imports `aos_state` from `aos/code` for the v-modes and the DOF sets, through
`sys.path.insert`, as `blocks/`, `olr/`, `optatmo/`, `smatrix/` and `value_added/` do.

### The standalone calculator

`trim_calculator.py` imports numpy, pyyaml and argparse and nothing else, so it can be copied to a
summit machine and run there. Every coefficient lives in `trim_coefficients.yaml` beside it, with
units and provenance, so **copy both files together**. A copied coefficient file can drift from the fit silently, so `trim_calculator`'s `check_against_fit.py` checks the
calculator against the pipeline it fitted: **max |difference| 0.0034 µm of equivalent hexapod dz**
over 68,079 visits, which is the two-decimal rounding of the stored coefficients.

It exposes one class. `TrimCalculator` reads the coefficient file at construction and holds every
coefficient as a data member, so nothing lives in module globals. Its one prediction method,
`predict_trim`, takes the five telemetry values and returns the predicted `v1` (dimensionless),
`v1_dz` (µm of equivalent hexapod dz), and a dict of the four DOF Trim values the Optical Feedback
Control system sets, keyed by DOF name:

```python
from trim_calculator import TrimCalculator
calc = TrimCalculator()                      # or TrimCalculator('refit_coefficients.yaml')
v1, v1_dz, dof_dict = calc.predict_trim(truss_temp_c=8.4, z_gradient_c_per_m=0.10,
                                        y_gradient_c_per_m=-0.05, radial_gradient_c_per_m=0.02,
                                        x_gradient_c_per_m=0.01)
v1, v1_dz                                                        # dimensionless, um of dz
dof_dict['M2_dz'], dof_dict['Cam_dz']                            # um
dof_dict['B1_3'], dof_dict['B2_5']                               # um
```

`--coefficients` selects a refitted file from the command line. The five telemetry arguments each
accept a scalar or an array; scalars come back as floats, arrays as `numpy.ndarray` of the same
length, which is how `check_against_fit.py` checks the whole sample in one call.

The tests are separate, in `trim_calculator/code/test_trim_calculator.py` with their data in
`trim_calculator/code/trim_test_cases.yaml`, so the calculator itself carries only the prediction. Run them with
`python trim_calculator/code/test_trim_calculator.py` or under pytest.

A telemetry value outside `SAMPLE_FEATURE_RANGE` raises a `UserWarning` and the prediction is
returned regardless — the caller decides whether an extrapolation is acceptable.

**The DOF split is uneven.** The back-projection through v-mode 1 puts 58.2% of the travel on the
camera hexapod against 41.8% on M2, because that is the shape of the optical mode, not the even
half-and-half the dz-equivalent unit is defined on. The two hexapod dz entries still sum to the
total travel that conversion inverts — `test_trim_calculator.py` checks exactly this, to a relative
disagreement of 4.6e-04 (dimensionless, difference over total) — so the two conventions agree on
the total and differ only on the split.

The calculator is a **night-to-night feed-forward term**. It does not read the wavefront and does
not know what the AOS has already commanded, so applying it blind on top of an already-converged
loop would double-count the correction. Its use is to set focus **before** the first wavefront
measurement of a night, which is the one place a telemetry-only term has information the loop does
not.

Keep two conversions distinct: the dz-equivalent conversion is a one-hexapod-motion equivalent,
fine for reading v1 physically, and is **not** the trim-adjustment code, which must resemble the
online scheme.

### Output

The build writes the tables into a dated run directory, `output/<YYYYMMDD>_tables/`; a stage
rerun alone makes a run holding that one table. The analysis reads each table from the newest
run holding it and writes the PDF into `output/<YYYYMMDD>_analysis/`.

| product | content |
|---|---|
| `thermal_focus.parquet` | one row per science visit: identity, band, pointing, the v-mode-1 components, the response [µm equiv hexapod dz] and the thermal telemetry |
| `thermal_focus_t539.parquet` | one row per night of the initial alignment block: the run's first and last visit, the thermal telemetry at the first suffixed `_first`, the Trim DOF at the last suffixed `_last`, the run's wall-clock span `run_duration_min` [min], and the first science visit after the run suffixed `_sci1` — its open-loop focus `y_sci1` [µm equiv hexapod dz], its thermal telemetry, and `gap_to_sci1_min` [min] |
| `<fam_dir>/thermal_focus_fam.parquet` | one row per FAM triplet whose `acq` visit has a recovered optical state, with the triplet's own DZ coefficients |
| `thermal_focus_truss_all.parquet` | one row per exposure in the database, science and calibration alike: identity, `obs_start_mjd` [d], `img_type` and the mean TMA truss temperature [°C] with its interpolation flag |
| `thermal_focus.pdf` | the analysis document, 26 pages in one linear order: (1) the study, its goal, method and sample; (2) the open-loop focus by band and against truss temperature; (3) the truss temperature over the whole database; (4) the nightly medians with the outlier nights named; (5) the visits per night by band; (6-7) the individual and cumulative telemetry-term grids; (8) the term summary; (9-10) the deliverable model and its plots; (11) the quadratic radial terms; (12) the FAM in-focus comparison; (13-15) the correction as degrees of freedom, over all visits and at the start of each night; (16) closed-loop performance; (17) the measured `v1_dz` over its full range; (18) the residual against time since sunset; (19) the filter LUT; (20) the outlier-night counts; (21-26) the initial alignment block -- its outlier nights as a table, how long the block runs, the shortened-epoch nights outside the nominal duration as a table, the prediction against the first science visit after it, the prediction at the first visit of the night, and the settled Trim per degree of freedom |

The run directories have no data-axis level: the products depend on the database and the optical
prescription, not on a Butler collection or processing variant. The FAM table is the exception,
depending on which reduction produced the DZ coefficients, so it sits under the FAM variant's short
directory name.

## Notebook

`notebooks/corner_z4_vs_temperature_science.ipynb` asks the same physical question
from the four-corner mean Z4 rather than the recovered optical state, assembling

```
v1_total = v1(hexapod LUT) + v1(Trim) + MEASURED_SIGN * v1_equivalent(four-corner mean Z4)
```

This includes the LUT term, unlike the fitted model, and is a different and noisier estimator of
the measured state; it is kept as an independent route to the same conclusion. It needs ConsDB and
the EFD, so it runs on the Rubin Science Platform or USDF.

## Relation to the other focus studies

| study | measurement | timescale | sample |
|---|---|---|---|
| [`lut`](../../aos/lut/lut.md) | FAM DZ fits over 189 detectors, collapsed to one static DOF vector | static | dedicated FAM visits |
| [`correlations`](../../aos/correlations/correlations.md) | DZ and v-mode correlations against telemetry on the MI-refit residual | per visit | FAM visits |
| `thermal_focus` | the temperature-dependent focus surface from the CWFS optical state | night to night | all science visits, and FAM `acq` visits |

The `lut` study produces one static vector; this study produces a dependence on temperature. They
are separate outputs and neither consumes the other.

## Outstanding work

**Thermal lag at the start of the night is the largest unmodelled term, and the most promising one.**
The residual nMAD is 84.9 µm of equivalent hexapod dz before 3 h after sunset against 54.9 µm after
it, with a +23.3 µm median bias early — see
[the intra-night section](#intra-night-variation-the-prediction-is-worse-early). The five features
are all instantaneous temperatures, so the model cannot express a structure that is still
equilibrating. Two things to try, in order of cheapness:

1. **A truss-temperature rate.** `d(truss_temp_mean_c)/dt` over a trailing window, which the
   value-added database can supply from `visit_telemetry` with no new EFD fetch. If the lag is a
   single-pole response to air temperature, the rate is the term that captures it, and it costs one
   column.
2. **A time-since-sunset term.** Now cheap: `min_after_twilight` is a stored column of
   `visit_telemetry` (the `twilight` group). This is the more honest diagnostic but the less
   physical fix — it would absorb the bias without saying why, and would not transfer to a night
   with an unusual thermal history.

The split is reported rather than fitted on purpose. Adding either term changes the deliverable
model, and that is a decision about how many channels the online calculator should carry, not a
fit-quality question.

**The filter LUT's per-transition error is unexplained.** A filter change costs 2.09x the same-band
focus scatter (dimensionless, band-change nMAD over same-band nMAD) with no systematic offset in the
mean, and five of the eight well-sampled band pairs are antisymmetric at the few-µm level while three
are not. That is a measurement of the filter LUT, not of the thermal model, and this study takes it
no further: separating a real per-filter focus offset from a drift over the exchange time would need
either more transitions per pair or a dedicated sequence that changes filter without letting the
telescope drift. Nothing in the thermal correction depends on the answer.

The two older known follow-ups are closed.

The r²-like radial thermal mode is **done**: three quadratic radial terms over the whole mirror,
the M1 annulus and the M3 inner disc are built into the value-added database and tested in the
section above. The result is that the M1 and M3 pair adds a real but modest 4.8% reduction in
robust residual scatter on top of the five deliverable features, while the whole-mirror term adds
nothing and no quadratic set replaces the bulk gradients. The M1 quadratic radial term also ranks
second of the seven candidates in the term sequence, behind the M1M3 z gradient. Adopting it is
**not** an open task: the report presents the residual nMAD every candidate leaves and names no
winner by design, because the choice weighs that scatter against the operational cost of another
telemetry channel. `DELIVERABLE_GROUPS` in `thermal_focus_lib.py` is the single place that choice
is recorded, and changing it is a hand edit informed by those pages.

The comparison of the 50 DOF / 34 mode, 22/12 and 10/1 projections is **done** — the three
`v1_per_um_dz` values agree to 0.108% (dimensionless, spread over the 50/34 value), far below the
fit's own uncertainty, so no refit under another projection is needed. The conversion section above
carries the table.
