# Step 3c equations: the optical state from the corner wavefront and the pointing

> **Status:** draft 2 for Aaron's review · **Last updated:** 2026-12-24 · **Kind:** derivation

The equations behind [plan_3c.md](plan_3c.md). The notation follows the Measured Intrinsic
Wavefront (MIW) note, `notes/aos-measured-intrinsics/note.md`: $w_{kj}$ double-Zernike
coefficients, $S_{(kj),i}$ the sensitivity, $\hat S$ its normalized form and
$\hat S = \bold U \bold\Sigma \bold V^\top$. Numbers are from `code/pointing_modes.py`
(run `20261224_pointing_modes`).

## Indices

| index | runs over |
|---|---|
| $i$ | the 22 DOF: M2 hexapod dz, dx, dy, rx, ry; camera hexapod dz, dx, dy, rx, ry; M1M3 bending 1-7; M2 bending 1-5 (ts_ofc indices 0-16, 30-34) |
| $k, j$ in $w_{kj}$ | double Zernike: $k$ the focal-plane (field) Zernike, $j$ the pupil Zernike (Noll) |
| $k, j$ in $Z_{kj}$ | corner wavefront: $k = 0 \ldots 3$ the corners R00, R04, R40, R44 (OCS field angle (−1.19, −1.19), (−1.19, +1.19), (+1.19, −1.19), (+1.19, +1.19) deg), $j$ the pupil Zernike |
| $m$ | modes of an SVD |
| $a$ | pointing axis, XEl (cross-elevation) or El (elevation) |

$j$ takes 15 values in the wavefront rows (4-11, 14, 15, 20-22, 27, 28), plus 2 and 3 in
the pointing rows.

## Inputs

| symbol | quantity | source | units |
|---|---|---|---|
| $\mathrm{DOF}^{\rm Trim}_i$ | Trim: MTAOS `aggregatedDoF`, as of exposure start | `value_added` `dof0..49` | µm, deg |
| $\mathrm{DOF}^{\rm LUT}_i$ | applied look-up table (LUT), hexapod DOF | `value_added` `lut_dof0..9` (EFD) | µm, deg |
| $Z_{kj} = Z^{\rm OPD}_{kj} - Z^{\rm MIW}_{kj}$ | corner deviation: measured wavefront (OPD) less the intrinsic, OCS | `cwfs_science d14-sparse_ext20261219`: raft mean of the two half-chip medians | µm of wavefront |
| $\Delta p^{\rm RTV}_a$ | RubinTV pointing offset of the central CCD, encoder-derived minus plate-solved | `value_added` `pointing_dxel_arcsec`, `pointing_del_arcsec` | arcsec |
| $\Delta p^{\rm coll}_a$ | MTAOS collimation offset in force at exposure start, as its effect on $\Delta p^{\rm RTV}$ (below) | `value_added` `colloff_ca_arcsec`, `colloff_ce_arcsec` | arcsec |
| $\Delta p^{\rm epoch}_a$ | TPOINT zero point of the epoch | fitted: median over the epoch | arcsec |

- $Z^{\rm MIW}_{kj}$ here is the intrinsic the d14 processing subtracts (`zk_intrinsic_OCS`,
  the DM-55048 `intrinsicZernikes.v1.0` calibration), the same as in `visit_dof d14s-22_12`.
- **Sign of $\Delta p^{\rm RTV}$.** Encoder-derived minus plate-solved is RubinTV's
  definition: where the pointing model says the telescope points, less where the stars say it
  does. Any sign would do as long as the pointing matrix below uses the same one. It does:
  step 3b found the pointing follows the Trim with coefficient +0.96 to +1.04.
- **The collimation offset.** MTPtg applies (CA, CE) = 20 arcsec/mm × Mᵀ · Trim (the deployed
  `pointing_correction_matrix` M) as +CA and +IE, which lowers $\Delta p^{\rm RTV}$ by
  (CA, −CE). So $\Delta p^{\rm coll} = (\mathrm{CA}, -\mathrm{CE})$, and
  $\Delta p^{\rm RTV} + \Delta p^{\rm coll}$ is the offset with no collimation correction.
  It is zero before 2026-05-21.
- **Epochs:** B 20260601-20260714 and C 20261026-20261219, one TPOINT model in force
  (2026-02-17).

The pointing datum is

$$
\Delta p_a = \Delta p^{\rm RTV}_a + \Delta p^{\rm coll}_a - \Delta p^{\rm epoch}_a .
\tag{1}
$$

## Pointing as Z2 and Z3

A Noll Z2 (Z3) coefficient of 1 µm moves the image by $\gamma = -4.2076$ µm on the focal
plane, in x (y). $\gamma$ (Greek gamma) is the image shift per unit of tip (tilt)
wavefront. For $Z_2 = 2\rho\cos\phi$ on a clear pupil it is $-4 F_\#$; the annular
normalization of the Rubin pupil (obscuration $\epsilon = 0.61$) divides that by
$\sqrt{1+\epsilon^2}$: $4 \times 1.234/1.171 = 4.21$. The sign is batoid's. At 50 µm per
arcsec, 1 arcsec is 11.88 µm of Z2 (Z3).

The pointing offset as a field-constant Z2, Z3 wavefront, OCS:

$$
Z^{\rm pt}_{2} = \Delta p_{\rm XEl} / K_{\rm XEl}, \qquad
Z^{\rm pt}_{3} = \Delta p_{\rm El} / K_{\rm El}, \qquad
K = \tfrac{1}{50}\,(-\gamma,\ +\gamma) = (+0.0842,\ -0.0842)\ \text{arcsec/µm}.
\tag{2}
$$

So $Z^{\rm pt}_2 = +11.88\,\Delta p_{\rm XEl}$ and $Z^{\rm pt}_3 = -11.88\,\Delta p_{\rm El}$
(µm, arcsec). K is the convention of the deployed matrix; the pointing of a DOF from (2)
equals it to 0.3-0.7 %, and the `*_astro` matrix's own value to 1.7e-16.

**The same in each corner.** For the hexapod decenters and tilts, the Z2 and Z3 rows of S at
the four corners equal those at the field centre to within 0.1-1.6 %. The corners also see
field-dependent image motion the centre does not: camera dz gives ±13 µm of Z2, Z3 per
normalized unit at the corners (a plate-scale change) and 0 at the centre, and M2 dz ±2.1 µm.
So the central RubinTV offset is best entered once, at the field centre (field point $c$),
rather than copied into the four corners. The CWFS's own WCS offsets would give genuine
per-corner $Z_{k2}, Z_{k3}$ later (`wfs/cwfs_wcs_offsets`).

## State and model

$x_i$ is the physical state of DOF $i$:

$$
x_i = \mathrm{DOF}^{\rm LUT}_i + \mathrm{DOF}^{\rm Trim}_i + \mathrm{DOF}^{u}_i ,
$$

with $\mathrm{DOF}^{u}_i$ the departure the LUT does not hold (gravity, thermal, other).
The LUT is meant to be the zero-wavefront state, so the state relative to it is

$$
x'_i = x_i - \mathrm{DOF}^{\rm LUT}_i = \mathrm{DOF}^{\rm Trim}_i + \mathrm{DOF}^{u}_i .
$$

A perfect loop (gain 1, no turbulence) gives $Z_{kj} = 0$ and
$\mathrm{DOF}^{\rm Trim}_i = -\mathrm{DOF}^{u}_i$.

With $S_{(kj),i} = \partial Z_{kj} / \partial \mathrm{DOF}_i$ (true sign; the stored ts_ofc
matrix is $-S$), the two measurements are

$$
Z_{kj} = \sum_i S_{(kj),i}\, x'_i + Z^{\rm other}_{kj} + \varepsilon^{Z}_{kj},
\tag{3}
$$

$$
Z^{\rm pt}_{j} = \sum_i S_{(cj),i}\, x'_i + T_j + \varepsilon^{\rm pt}_{j}, \qquad j = 2, 3.
\tag{4}
$$

- $S_{(kj),i}$ at corner $k$ is the double-Zernike sensitivity evaluated there:
  $S_{(kj),i} = \sum_q \mathcal Z_q(\hat\theta_k)\, \partial w_{qj}/\partial \mathrm{DOF}_i$
  (q is the double-Zernike field index, $k$ above; $q = 1 \ldots 30$). $S_{(cj),i}$ is the
  same at the field centre.
- $Z^{\rm other}_{kj}$ is wavefront the 22 DOF do not make: an error in $Z^{\rm MIW}$, a
  CWFS bias, optics outside the DOF set.
- $T_j$ is the error of the TPOINT model in force, as Z2, Z3; its epoch constant is
  removed in (1) and the rest is left in (decision 2).
- $\varepsilon^{Z}_{kj}$, $\varepsilon^{\rm pt}_{j}$: noise. $\sigma_Z = 0.050$ µm per corner
  row (rms of the `cwfs_covariance` d14s-T614 d2 OCS diagonal).
  $\sigma_{\rm pt} = 11.88\,\sigma_B$: 23.8 µm for $\sigma_B$ = 2 arcsec, 59 µm for 5.
- The pointing sees $x'$, not $x$, because the TPOINT model in force absorbed the pointing of
  the LUT when it was fitted.
- `visit_dof` reports dev = R(Dev) = $-\hat x'$ from (3) alone.

**Correction to the first pass.** The runs of 2026-12-24 also subtracted the Trim's pointing
from (1). That treated $x'$ as the departure from the commanded state, but (3) measures the
Trim too. With (1) as written, a Trim step $\delta_i$ gives $\Delta Z_{kj} = \sum_i
S_{(kj),i}\delta_i$, $\Delta Z^{\rm pt}_j = \sum_i S_{(cj),i}\delta_i$ and
$\Delta \hat x'_i = \delta_i$.

## Normalization, SVD and v-modes

$W$ is diagonal, $W_i$ the normalization weight of DOF $i$ (in the MIW note it is $N$):
M2 dz 714 µm, M2 dx, dy 3,353 µm, M2 rx, ry 0.042 deg, camera dz 851 µm, camera dx, dy
6,869 µm, camera rx, ry 0.080 deg, bending 0.12-1.36 µm. Normalized DOF
$x'^{\,n}_i = x'_i / W_i$, and the normalized sensitivity

$$
\hat S_{(kj),i} = S_{(kj),i}\, W_i , \qquad \hat S = S\,W
$$

(with $W$ acting on the DOF index, the order is $S W$). Its SVD:

$$
\hat S = \bold U\, \bold\Sigma\, \bold V^\top = \sum_m \sigma_m\, \bold u_m \bold v_m^\top .
$$

The columns $\bold v_m$ of $\bold V$ are the **v-modes**, orthonormal in normalized DOF;
in physical DOF a v-mode is $W \bold v_m$. The columns $\bold u_m$ of $\bold U$ are the
wavefront patterns they make, $\sigma_m$ how strongly. A state has v-mode amplitudes
$v_m = \bold v_m^\top W^{-1} x'$, and $x' = W \bold V v$. ts_ofc stores
$\bold V^\top$ as `Vh` (numpy's name for the conjugate transpose, Vᴴ), so the v-modes are
the rows of `Vh`.

Two SVDs are in use:

1. **The ts_ofc v-mode basis** ($\bold V^{\rm DZ}$): of $\hat S$ over the full
   double-Zernike slab, all field orders and pupil terms, no field evaluation. These are the
   v-modes the closed loop and every plot use.
2. **The corner recovery basis** ($\bold V$): of $\hat S$ over the 60 corner rows
   $(k, j)$ (`aos_state.corner_recovery_basis`). This is the matrix the retrieval inverts.

They are close but not identical. For this problem the corner modes 13 and 14 overlap the
ts_ofc v13 and v14 to 0.98 (fraction of the squared norm).

**Retrieval from the wavefront alone**, keeping $n$ modes:

$$
v_m = \frac{\bold u_m^\top Z}{\sigma_m}\ (m \le n), \qquad
x'_i = W_i \sum_{m \le n} V_{im}\, v_m, \qquad
Z^{\rm corr} = \bold P Z,\ \ \bold P = \bold U_n \bold U_n^\top .
\tag{5}
$$

This is `aos_state.recover_optical_state`, and $\hat x' = -$dev of `visit_dof`.

## The joint retrieval

Stack the rows: the 60 corner rows of (3) and the 2 central rows of (4). Each row is divided
by its noise, so the stacked data and matrix are

$$
\tilde Z = \begin{pmatrix} Z_{kj}/\sigma_Z \\ Z^{\rm pt}_j/\sigma_{\rm pt} \end{pmatrix},
\qquad
\tilde S = \begin{pmatrix} S_{(kj),i}/\sigma_Z \\ S_{(cj),i}/\sigma_{\rm pt} \end{pmatrix}.
$$

Keep the $n$ corner modes, $x' = W \bold V_n a$, and minimize $|\tilde Z - \tilde S W \bold V_n a|^2$:

$$
\hat a = (G^\top G)^{-1} G^\top \tilde Z, \qquad G = \tilde S\, W\, \bold V_n, \qquad
\hat x' = W \bold V_n \hat a .
\tag{6}
$$

Outputs per visit: $\hat x'$; the wavefront residual $Z_{kj} - \sum_i S_{(kj),i}\hat x'_i$
(rms over the 60 rows); the pointing residual
$\Delta p_a - K_a \sum_i S_{(c\,j(a)),i}\hat x'_i$. With $\sigma_{\rm pt} \to \infty$, (6) is
(5) (reproduced to 7e-12 µm, deg). A visit with $|\Delta p_a|$ > 5 nMAD (25 arcsec) on either
axis keeps only its wavefront rows.

**Is this the current retrieval with two more rows?** Yes: with the rows divided by their
noise, (6) is the optical-state retrieval of (5) with Z2 and Z3 rows added. Two things differ
from (5) as it is used now, and both are choices:

- **Weights.** (5) is unweighted, in µm. The pointing rows are about 500 times noisier
  ($\sigma_{\rm pt}$ = 24 µm, $\sigma_Z$ = 0.05 µm) and 25 to 120 times larger per
  normalized DOF unit (hexapod Z2 and Z3 are 330-1,630 µm per unit; the largest corner Z4+
  entry is 13.6 µm). Unweighted, they would set the answer alone. So the rows must be weighted, and $\sigma_{\rm pt}$ is a knob: the
  pointing datum carries TPOINT and mount error, not only noise.
- **Which modes.** (6) keeps the corner modes of the wavefront alone. The other choice is the
  SVD of the stacked, weighted $\tilde S W$, truncated there. In it the pointing raises the
  decenter pair (modes 13, 14) from $\sigma$ = 2.2 to about 25 (whitened), between wavefront
  modes 10, 11 (29) and 12 (7.6), so a 12-mode truncation would take one of them in place of a wavefront
  mode, and the basis would depend on $\sigma_B$. Keeping the wavefront modes and choosing
  $n$ is clearer, and $n$ = 14 keeps both.

## 22/12 against 22/14: pointing without wavefront

Your expectation: the 8 hexapod decenters and tilts (M2 dx, dy, rx, ry; camera dx, dy, rx,
ry) can make any pointing offset while leaving the wavefront nearly unchanged. The test is the
smallest corner wavefront change that moves the pointing 1 arcsec, in each subspace.

| subspace | corner wavefront rms per arcsec [µm] | χ² per arcsec², σ_Z = 0.05 µm | DOF that do it, per arcsec XEl |
|---|---|---|---|
| 8 decenters and tilts | 2.6e-4 | 0.0017 | M2 dx +47.6 µm, camera dx −47.7 µm, M2 ry −4.3e-4 deg, camera ry +1.0e-4 deg |
| 22/12 | 3.4e-3 | 0.27 | camera dx −47.4 µm, M2 dx −8.6 µm |
| 22/14 | 2.8e-4 | 0.0019 | M2 dx +48.2 µm, camera dx −47.6 µm, M2 ry −4.4e-4 deg |
| all 22 DOF | 7.7e-5 | 0.00014 | M2 dx +38.6 µm and bending |

El is the same with dy and rx.

- **The expectation is right for the 8 DOF.** The corner wavefront over them has singular
  values 15.8, 15.8, 9.4, 9.4, 3.3, 3.3, 0.108, 0.108 µm per normalized DOF unit. The last
  pair (M2 dx −0.75, M2 ry +0.54, camera dx +0.37, normalized) moves the pointing 52.6 arcsec
  per unit: 487 arcsec per µm of wavefront, against 6-36 for the other six. One arcsec costs
  48 µm of equal and opposite M2 and camera decenter.
- **That pair is mode 13, 14, which 22/12 drops.** In the corner basis $\sigma_{13}$,
  $\sigma_{14}$ = 0.111, 0.110 µm against $\sigma_{12}$ = 0.378 and $\sigma_1$ = 34.9; they
  are 94-95 % in the 8 DOF and move the pointing 50.5-50.9 arcsec per unit. Inside 22/12 the
  cheapest arcsec costs 12 times more wavefront rms (140 times the χ²); 22/14 reaches the
  8-DOF optimum.
- **The 8 DOF are not only v2-v5.** They make corner modes 2-5, 8, 9, 13 and 14. Modes 2-5, 8
  and 9 are well measured (σ = 3.3-15.8 µm) and move the pointing 98-119 arcsec per unit. M2 dx
  and dy have 56 % of their squared norm in v13-v22 (ts_ofc basis), mostly v13 and v14.
- **Why 22/12 failed on the data.** The wavefront-only 22/12 state puts 13.9, 10.3 arcsec
  nMAD of pointing through modes 2-5, 8, 9, which the measured pointing does not show.
  Removing it inside 12 modes changes the well-measured wavefront; the free direction is
  outside.
- **v20, v21 were the wrong pair** for the "+2" scheme: 3 % in the 8 DOF, 11-12 arcsec per unit
  at 0.002 µm. 22/14 replaces it.

## Tests

- **Trim ladders.** The sensitivity-matrix FAM test blocks: in each, one DOF steps by a known
  Trim over several FAM triplets. On the in-focus leg of each triplet (corner wavefront from
  `d14s-fam_infocus`, RubinTV plate solve), $\Delta \hat x'_i$ between steps should equal
  $\delta_i$ on the stepped DOF and 0 on the others. S and the pointing matrix were fitted from
  these ladders, so this tests the joint fit's separation of the DOF, not the matrices.
- **Pairs** (the revised LUT, next step): between visits minutes apart, $\Delta p^{\rm epoch}$
  and the slow part of $T_j$ cancel.

## Figures

`20261224_pointing_modes/pointing_modes.pdf`, Noll 2 and 3 included: (a) DOF vs v-modes;
(b) double Zernike (k = 1-6, j ≥ 2) vs v-modes; (c) double Zernike vs DOF; (b′), (c′) the
corner Zernikes $Z_{kj}$ in place of the double Zernikes. Noll 2, 3 rows have their own panel
and scale. The v-modes there are the ts_ofc basis.
