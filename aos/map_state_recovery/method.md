# Maximum a posteriori (MAP) optical-state recovery

> **Status:** current · **Last updated:** 2026-12-09 · **Kind:** method (state recovery)

The optical state of the telescope is the set of 50 degrees of freedom (DoF): the
positions of the M2 and camera hexapods (10) and the bending modes of M1M3 (20) and M2
(20). Each Full Array Mode (FAM) triplet gives a measured wavefront w, the
double-Zernike (DZ) fit of the donut Zernikes minus the intrinsic wavefront, as a vector
of DZ terms (k, j) in µm. The sensitivity matrix S says how much wavefront each DoF
makes. State recovery finds the DoF vector d with w ≈ S d.

The difficulty is that S is nearly singular. Of its 50 directions (v-modes), about 16
make so little wavefront that a small error in w turns into a very large DoF. Every
method below is a different way of handling those directions.

## The methods in use

**Truncated SVD (50/34).** Write S = U Σ Vᵀ, the singular value decomposition (SVD), with
the DoF scaled by normalization weights. Keep the 34 strongest v-modes and set the other
16 to zero. Each v-mode amplitude is the measured one times a gain of 1 (kept) or 0
(dropped). The fit is unweighted: every DZ term counts the same, whatever its noise.
This is `DoubleZernikeStateEstimator.dof` in ts_ofc, as the measured intrinsic wavefront
(MIW) build uses it.

**Range-Bounded Recovery (50/50/RBR).** Keep all 50 modes and add a barrier,
Σ (|d_j| / (κ r_j))^(2p) with p = 3, κ = 4 and r_j the range of DoF j. The barrier is flat
inside the range and rises steeply outside it. The fit is unweighted and the solve is
nonlinear. Along a nearly singular direction the data push a DoF out until the barrier
stops it, so it lands near the same |d| every time and only its sign follows the data:
two peaks, one at each sign. This is `dof_range_bounded`.

**ts_ofc `StateEstimator`** (corner wavefront sensor (CWFS) closed loop). A least-squares
fit weighted by a noise covariance `noise_covariance`, in a truncated set of v-modes. The
deployed covariance (`default_noise_covariance.yaml`, 4 sensors × Noll 4-28) is the
identity, so in practice the fit is unweighted too.

**ts_ofc OIC motion penalty.** A quadratic penalty on the commanded motion, in the
controller after the state estimate, with widths set by actuator authority. It is off by
default (`motion_penalty = 0.0`).

## MAP

MAP picks the state that is most probable given the data and a prior. For one triplet
it minimizes

J(d) = (w − S d)ᵀ (s² N)⁻¹ (w − S d) + dᵀ P⁻¹ d.

- **First term: fit the data, weighted by their noise.** N is the covariance of the
  measurement noise plus the image-to-image turbulence jitter, from the
  `ogk_covariance` product. s² scales it per night, because the noise level changes
  from night to night. A term with small noise counts more; correlated terms are not
  double-counted.
- **Second term: the prior.** P = diag(σ_j²), with σ_j = c_g r_j, a fraction c_g of the
  DoF's range, one c_g per group of DoFs (below). It says how far the state is expected
  to move.
- **Prior mean zero.** w is measured from the current state, with the look-up table (LUT)
  and Trim already applied. d is a change from that state, so it is expected to be zero.

Both terms are quadratic, so J has one minimum, and the solution is a fixed linear map
of w:

d̂ = C Sᵀ (s² N)⁻¹ w,  C = (Sᵀ (s² N)⁻¹ S + P⁻¹)⁻¹.

C is the **posterior covariance** of d: the uncertainty of each DoF and how the DoFs'
errors are correlated. The **resolution matrix** R = C Sᵀ (s² N)⁻¹ S says what fraction
of a true change appears in the estimate: E[d̂] = R d_true. Its diagonal is near 1 for a
DoF the data measure and near 0 for one the prior sets.

## Why MAP is a Wiener filter

Rescale both sides so the noise and the prior are each the identity:

- data: y = N^(-1/2) w / s;
- state: x_j = d_j / σ_j.

Then y = A x + noise, with A = N^(-1/2) S diag(σ) / s, unit noise and a unit prior. Take
the SVD A = U Σ Vᵀ. Each whitened mode i has a measured amplitude b_i = (u_i · y) / Σ_i,
and MAP returns

x̂_i = g_i b_i,  g_i = Σ_i² / (Σ_i² + 1).

Σ_i² is the ratio of the signal power the prior allows in mode i to the noise power in
it. So g_i = signal / (signal + noise), the Wiener gain, applied mode by mode. A mode the
data measure well passes through (g ≈ 1); a mode buried in noise is shrunk toward zero
(g ≈ 0); in between it is partly shrunk. The sum of the gains is the number of modes the
data set.

These whitened modes are not the usual v-modes. They rank directions by signal to noise,
using the measured noise and the DoF ranges, not by how much wavefront a unit of
normalized DoF makes.

## The methods side by side

| method | weights the data by their noise | gain per mode | linear | DoF errors |
|---|---|---|---|---|
| 50/34 truncation | no | 1 for 34 modes, 0 for 16 | yes | no |
| damped SVD (Tikhonov) | no | Σ² / (Σ² + λ²), one λ | yes | no |
| 50/50 RBR | no | none: a barrier on each DoF | no | no |
| ts_ofc `StateEstimator` | yes, but the deployed N is the identity | 1 or 0 (truncation) | yes | no |
| MAP | yes, measured N | Wiener gain, from the noise and the prior | yes | posterior covariance and resolution |

Truncation and the damped SVD are special cases of MAP: truncation is a prior that is
infinitely wide for the kept modes and zero for the rest; the damped SVD is N = I with
one prior width for every normalized DoF.

## Choices made here

- **N:** `ogk_covariance` d14s-T614, second differences (d2), OCS. It is positive
  definite and its shape is calibrated; its amplitude changes by night.
- **s² per night:** from the differences of consecutive triplets that night, whitened by
  N. Using differences keeps the slow, night-level structure of w out of the noise.
- **Ten prior groups:** M2 dz; M2 dx, dy; M2 rx, ry; the same three for the camera
  hexapod; M1M3 bending 1-7 and 8-20; M2 bending 1-5 and 6-20. The bending modes split
  at the closed-loop set. The x and y pairs share a scale. The decenter and tilt groups
  are separate because a decenter and a tilt of one hexapod nearly cancel (the coma-free
  combination), and there the prior decides the split.
- **Bounds are soft:** a well-measured DoF just outside its range is accepted, not
  clipped.

The prior scales c_g can in principle be fit to the data by maximizing the probability of
the observed w over all triplets (empirical Bayes). On the d14s MIW triplets this fails:
the fit is driven by slow structure in w, not by the noise, and sends the bending groups
to the bounds of the fit. c_g is therefore chosen, not fit; see the study Log.

## What the d14s data show

On the 301 MIW triplets (study Log, 2026-12-09):

- In every whitened mode, the change between consecutive triplets has amplitude close to
  1 in noise units: N describes the triplet-to-triplet noise correctly.
- In whitened modes 16-50 the data also carry a slow signal, 1.2-8 times the noise and
  steady within a night. Explaining it as a state needs DoFs of 1.4-49 times their
  ranges.

The out-of-range DoFs of 50/34 and the barrier peaks of RBR both come from that slow
signal, not from noise. With a prior of a fraction of each range, MAP leaves it in the
residual, where 50/34 and RBR turn it into DoFs. How large the slow signal is depends on
the MIW w is taken against: each MIW absorbs what its own scheme leaves, so on the RBR
MIW's w the MAP residual is close to the noise (chi2 over expected 3.1 at c = 0.5).

## A flat-bottom range penalty

A penalty that is zero inside the range and grows outside it, such as
max(0, |d_j|/r_j − 1)², keeps the DoFs in range but does not set their values inside it.
Along a weakly measured direction the data push a DoF out until it reaches the edge, so
values pile up at |d| = r: the RBR barrier peaks, moved from about half the range to the
range. On pure noise it makes 25 of 40 bending DoFs bimodal. The Gaussian prior is what
sets a weakly measured DoF; the flat-bottom penalty only clips.

## Code

- The solve: `lsst.ts.ofc.map_recovery.invert_map` and
  `DoubleZernikeStateEstimator.dof_map`, ts_ofc branch `tickets/RSO-1007`.
- Inputs (noise reordered to the DZ grid, prior widths, noise scales):
  `rubinwork.map_state`.
- The comparison: `code/offline_compare.py`.
