# The elevation × rotator cross-term

> **Status:** draft · **Last updated:** 2026-12-13 · **Kind:** derivation (model for `code/cross_term.py`)

DOF = degree of freedom; LUT = look-up table; e = elevation; t = camera rotator angle (ConsDB
`physical_rotator_angle`, the angle the bounce also uses); OCS = optical coordinate system,
fixed to the telescope.

## Why there is a cross-term

The camera hexapod sits on the telescope top end, and the rotator sits between it and the
camera. The hexapod DOF are in the telescope frame (OCS), but the camera body turns with t.
Anything fixed in the camera frame therefore turns in OCS as t changes. That includes a sag
under gravity, or an offset of the camera's optical axis from the rotation axis.

Gravity has two parts in the camera:

- an **axial part**, `g sin e`, along the optical axis, the same at every t;
- a **lateral part**, `g cos e`, across the optical axis. It is fixed in OCS, so in the camera
  frame it points at angle −t.

A lateral camera sag under the lateral load is proportional to `cos e`. Seen in OCS, it turns
with t. That product, `cos e × (cos t, sin t)`, is the cross-term. It makes the elevation
response depend on rotator angle, and the rotator response depend on elevation.

## The model

For each camera hexapod DOF, the DOF needed beyond the nominal LUT is modelled as

```
need(e, t) = p1 sin e + p2 cos e              telescope frame, elevation only
           + q1 cos t + q2 sin t              camera-frame offset, turns with t
           + cos e (r1 cos t + r2 sin t)      cross-term: lateral gravity sag, turns with t
```

Here `need = R(Dev) + Π(Trim + dLUT)` (`../elevation_pairs/elevation_pairs_equations.md`). The
coefficients are in the DOF's unit (µm, or deg for tilts); the basis functions are
dimensionless. The nominal LUT already has elevation and rotator terms. The model describes
what is left after it, so a coefficient is a LUT correction, not the full mechanical response.

The fit uses only the first harmonic in t. A camera stiffness that differs along two camera
axes would add `cos 2t` and `sin 2t` terms; they are not included. An axial-gravity term that
turns with t, `sin e (cos t, sin t)`, is also left out. Over 25–75 deg it is hard to separate
from the `q` and `r` terms.

## How a pair constrains it

A pair measures `need(e2, t2) − need(e1, t1)`. Each pair is one row of a linear regression

```
d(need) = a + Σ_i c_i [b_i(e2, t2) − b_i(e1, t1)]
```

over the six basis functions `b = (sin e, cos e, cos t, sin t, cos e cos t, cos e sin t)`. The
fit is a Huber fit with night-clustered errors, like the pair slopes. The intercept `a` takes
up a drift within the 5 min of a pair. Taking exact differences, rather than derivatives, means
no small-step approximation is made.

The two pair sets constrain different combinations:

- **Elevation pairs** (|ΔEl| ≥ 2.5 deg, |ΔRot| < 5 deg) measure

  ```
  ∂need/∂e = p1 cos e − p2 sin e − sin e (r1 cos t + r2 sin t)
  ```

  This is the elevation slope as a function of t. The `r` terms make it vary with t, and they
  separate from `p2` because the pairs span rotator angles from −52 to +44 deg (10th to 90th
  percentile).
- **Rotator pairs** (2 ≤ |ΔRot| < 15 deg, |ΔEl| < 5 deg) measure

  ```
  ∂need/∂t = −q1 sin t + q2 cos t + cos e (−r1 sin t + r2 cos t)
  ```

  This is the rotator slope as a function of e. The `r` terms make it vary with elevation, and
  they separate from `q` because the pairs span elevations from 49 to 73 deg (10th to 90th
  percentile).

The fit is made from each set alone and from both together. A pair in both sets (|ΔEl| from 2.5
to 5 deg and |ΔRot| from 2 to 5 deg) is counted once. Agreement between the separate fits tests
the model.

## What the bounces see

The two bounces each fix one angle, so each sees only combinations of the coefficients.

- **Elevation bounce**, at t = 0 deg, B − A against e = 70 deg:

  ```
  Δ(e) = p1 (sin e − sin 70°) + (p2 + r1)(cos e − cos 70°)
  ```

  The `q` terms cancel, and `r1` enters only through `p2 + r1`.
- **Rotator bounce**, at e = 70 deg, B − A against t = 0 deg:

  ```
  Δ(t) = (q1 + r1 cos 70°)(cos t − 1) + (q2 + r2 cos 70°) sin t
  ```

  Only `q + r cos 70°` enters, and `cos 70° = 0.34`.

The pair data average over the angle the bounce holds fixed. Elevation pairs have a median
rotator angle of −9.1 deg; rotator pairs have a median elevation of 64.6 deg. The model
evaluates the joint fit at exactly the bounce's angles, so the comparison no longer depends on
where the pairs sit. The `cos t − 1` term is even in t: a rotator response that is the same
for +t and −t, such as Cam dy in the rotator bounce, appears as `q1` and `r1`.

## Limits

- One recovery, 22/12, on both pair sets and both bounces, so they compare like for like.
  The rotator study's main recovery is the camera-only 5/5. 5/5 is not used here because the
  elevation bounce has no 5/5 build.
- The corner-sensor recovery against the full-array bounce difference (`corner_bounce.py`;
  1.3–1.5× at ±60 deg) is not modelled. It applies to both pair sets.
- Each epoch (old, v23pre, v23post) is fit on its own.
