"""Step 3b data: one row per science visit with pointing residual, hexapod state and
collimation offset.

Joins, on ``visit_id``:

- ``value_added`` (current snapshot): the pointing residual r = encoder-derived minus
  plate-solved, ``pointing_dxel_arcsec``, ``pointing_del_arcsec`` [arcsec]; the raw Trim
  ``dof0..9`` (MTAOS aggregated DOF, as of ``obs_start``) and the applied hexapod LUT
  ``lut_dof0..9`` (EFD ``MTHexapod.logevent_compensationOffset``) [µm, deg]; ConsDB
  altitude, azimuth, rotator angle [deg] and exposure time [s].
- ``visit_dof d14s-22_12``: ``dev_dof0..9`` = R(Dev), the corner deviation recovered in
  22 DOF / 12 modes, hexapod part [µm, deg]; ``resid_rms_um``.
- ``value_added`` ``colloffset`` group: the collOffset (ca, ce) in force at ``obs_start``
  [arcsec] (NULL before 2026-05-21, when none had been sent: taken as 0), and
  ``hex_n_move``, hexapod moves during the exposure.

The pointing of a hexapod DOF vector x is (ca, ce)(x) = P x [arcsec], with P (2, 10) the
Noll 2, 3 rows of ``fitted_smatrix sparse_with22_astro`` at the field centre (the RubinTV
reference pixel), in the convention of the deployed MTAOS ``pointing_correction_matrix``
(collOffset = 20 arcsec/mm × Mᵀ·Trim); checked against it. Written per source: ``ca_trim``,
``ce_trim``, ``ca_lut``, ``ce_lut``, ``ca_dev``, ``ce_dev``.

Run from ``aos/astro_state/code``::

    python pointing_table.py

writes ``pointing_visits.parquet`` into run ``<date>_pointing_table``.
"""
import argparse
import os

import numpy as np
import pandas as pd
import yaml

from rubinwork.common import study_run
from rubinwork.products.fitted_smatrix import reader as fs_reader
from rubinwork.products.value_added import reader as va
from rubinwork.products import visit_dof
from rubinwork.smatrix.field_fit import field_basis
from rubinwork.tpoint import EPOCHS, MAX_OFFSET

ASTRO_VARIANT = "sparse_with22_astro"
VISIT_DOF = "d14s-22_12"
Z2_IMAGE_UM_PER_UM = -4.20761918      # image µm per µm of Noll 2 (3), batoid sign
UM_PER_ARCSEC = 50.0
USE_EPOCHS = ("A2", "B", "C")
_MTTCS = os.environ.get("TS_CONFIG_MTTCS_DIR",
                        "/sdf/group/rubin/u/roodman/LSST/packages/ts_config_mttcs")
MTAOS_INIT = os.path.join(_MTTCS, "MTAOS/v14/_init.yaml")


def mtaos_matrix():
    """Deployed (ca, ce) per hexapod DOF unit, arcsec: 20 arcsec/mm × Mᵀ, shape (2, 10)."""
    M = np.array(yaml.safe_load(open(MTAOS_INIT))["pointing_correction_matrix"], float)
    return 20.0 * M[:10].T


def astro_matrix():
    """(ca, ce) per hexapod DOF unit from the *_astro Noll 2, 3 rows at the field centre.

    The deployed matrix's (ca, ce) is −(image x, y)/50 µm per arcsec in OCS; the check
    against it fixes that and is reported by `main`.
    """
    S, _ = fs_reader.load(ASTRO_VARIANT)
    B = field_basis(30, np.array([0.0]), np.array([0.0]))[0]          # (30,)
    z = np.einsum("k,kjd->jd", B, S[1:31, 2:4, :10])                    # µm wavefront
    image = Z2_IMAGE_UM_PER_UM * z                                       # µm, OCS x, y
    return -image / UM_PER_ARCSEC


def epoch_table(ep):
    first, last, _ = EPOCHS[ep]
    cols = (["pointing_dxel_arcsec", "pointing_del_arcsec", "colloff_ca_arcsec",
             "colloff_ce_arcsec", "colloff_n_cmd", "hex_n_move", "trim_hex_n_change"]
            + [f"dof{k}" for k in range(10)] + [f"lut_dof{k}" for k in range(10)])
    v = va.visits((first, last), columns=cols)
    v = v[v.pointing_del_arcsec.notna()]
    v = va.join_consdb(v, groups=("meta",))
    v = v[(v.img_type == "science") & v.altitude_deg.notna() & v.azimuth_deg_consdb.notna()
          & v.rotator_angle_deg.notna()]
    v = v[np.hypot(v.pointing_dxel_arcsec, v.pointing_del_arcsec) < MAX_OFFSET].copy()
    v = v.rename(columns={f"dof{k}": f"trim_dof{k}" for k in range(10)})
    v = v.rename(columns={"colloff_ca_arcsec": "colloff_ca", "colloff_ce_arcsec": "colloff_ce"})
    # No collOffset had been sent before 2026-05-21: none in force.
    early = v.day_obs < 20260521
    v.loc[early, ["colloff_ca", "colloff_ce"]] = v.loc[early, ["colloff_ca",
                                                               "colloff_ce"]].fillna(0.0)
    v["epoch"] = ep
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    run = study_run("aos/astro_state", "pointing_table")
    P = astro_matrix()
    Pm = mtaos_matrix()
    rel = np.abs(P - Pm).max(axis=0) / np.abs(Pm).max(axis=0)
    print("(ca, ce) per DOF unit, *_astro at field centre against the deployed MTAOS "
          "matrix, max relative difference per DOF (dimensionless):", np.round(rel, 4))
    if np.any(rel[[1, 2, 3, 4, 6, 7, 8, 9]] > 0.05):
        raise RuntimeError("*_astro pointing differs from the deployed matrix by > 5%")

    vd = visit_dof.load_table("visits", VISIT_DOF)
    vd = vd[["visit_id", "resid_rms_um"] + [f"dev_dof{k}" for k in range(10)]]
    parts = []
    for ep in USE_EPOCHS:
        v = epoch_table(ep)
        v = v.merge(vd, on="visit_id", how="left")
        parts.append(v)
        print(f"epoch {ep}: {len(v)} science visits with a plate solve, "
              f"{v.dev_dof0.notna().sum()} with a recovered state, "
              f"{(v.hex_n_move > 0).sum()} with a hexapod move and "
              f"{v.colloff_ca.isna().sum()} with no collOffset value")
    v = pd.concat(parts, ignore_index=True)
    for src in ("trim", "lut", "dev"):
        X = v[[f"{src}_dof{k}" for k in range(10)]].to_numpy(float)
        ca_ce = X @ P.T
        v[f"ca_{src}"], v[f"ce_{src}"] = ca_ce[:, 0], ca_ce[:, 1]
    # The deployed matrix applied to the Trim, to compare with the EFD collOffset.
    ca_ce = v[[f"trim_dof{k}" for k in range(10)]].to_numpy(float) @ Pm.T
    v["ca_trim_mtaos"], v["ce_trim_mtaos"] = ca_ce[:, 0], ca_ce[:, 1]
    v.to_parquet(run.path / "pointing_visits.parquet", index=False)
    np.save(run.path / "P_astro.npy", P)
    print(f"{len(v)} rows; wrote {run.path / 'pointing_visits.parquet'}")


if __name__ == "__main__":
    main()
