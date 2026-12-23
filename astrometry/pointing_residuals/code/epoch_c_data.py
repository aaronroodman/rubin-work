"""Per-exposure table for the epoch C TPOINT analysis, as one parquet file.

Rows are exposures with a plate solve in epoch A2 (sign test) and epoch C (fits), with:

- ``pointing_dxel_arcsec``, ``pointing_del_arcsec``: error r = encoder-derived minus
  plate-solved boresight, cross-elevation (ΔA cos E) and elevation [arcsec], from RubinTV's
  offsets via the value-added ``pointing`` group; also RubinTV's raw ``rtv_delta_*``;
- ``altitude_deg``, ``azimuth_deg``, ``rotator_angle_deg``: ConsDB elevation, azimuth
  (north 0, east 90) and physical rotator angle [deg];
- ``dof0`` .. ``dof9``: the Trim in force (MTAOS DOF, µm and deg; value-added database);
- ``ca_mtaos``, ``ce_mtaos``: the collimation offset MTAOS sends, or would send, for that
  Trim, 20 arcsec/mm x M^T Trim [arcsec];
- ``ca_v24``, ``ce_v24``: the collimation offset that would correct the v24 LUT change,
  interpolated from lut_astrometry at (El, Rot) [arcsec]; NaN outside its grid;
- ``signed_rot_arcsec``: signed ΔRot recomputed from the Butler (epoch C from 2026-10-29).

File metadata (``pyarrow`` schema metadata, JSON) carries the MTAOS matrix, the v24 grid
and the 2026-02-17 TPOINT model, so a reader needs no other input.
"""
import glob
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.interpolate import RegularGridInterpolator

from rubinwork.products import catalog, lut_astrometry
from rubinwork.products.lut_astrometry.builders.build import MTAOS_COLLIMATION_DOF, _git_yaml
from rubinwork.products.value_added import reader as va
from rubinwork.tpoint import EPOCHS, MAX_OFFSET, MODEL

LUT = ("v24-cells-extrap140", "20261217")
MTAOS_CONFIG = ("v0.24.4", "MTAOS/v14/_init.yaml")
SIGNED_RUN = catalog.studies_root() / "astrometry" / "pointing_residuals" / \
    "20261217_signed_rotation" / "nights"
VA_COLS = ["pointing_dxel_arcsec", "pointing_del_arcsec", "pointing_dra_cosdec_arcsec",
           "rtv_delta_ra_arcsec", "rtv_delta_dec_arcsec", "rtv_delta_rot_arcsec"] + \
    [f"dof{i}" for i in range(10)]


def mtaos_matrix():
    """Rows of the deployed pointing_correction_matrix for DOF 0-9 [arcsec/mm per unit]."""
    return np.asarray(_git_yaml(*MTAOS_CONFIG)["pointing_correction_matrix"], float)[:10]


def v24_grid():
    s = lut_astrometry.load_table("summary", *LUT)
    el, rot = np.sort(s.el.unique()), np.sort(s.rot.unique())
    return el, rot, {c: s.pivot(index="el", columns="rot", values=c).to_numpy() for c in ("ca", "ce")}


def epoch(ep, need_consdb=True):
    """Exposures of one epoch with a plate solve; the sign test (A2) needs no ConsDB pointing."""
    a, b, _ = EPOCHS[ep]
    v = va.visits((a, b), columns=VA_COLS)
    v = v[v.pointing_del_arcsec.notna()]
    v = va.join_consdb(v, groups=("meta",))
    if need_consdb:
        v = v[v.altitude_deg.notna() & v.azimuth_deg_consdb.notna()
              & v.rotator_angle_deg.notna()]
    else:
        v = v[v.dof1.notna()]
    v = v[np.hypot(v.pointing_dxel_arcsec, v.pointing_del_arcsec) < MAX_OFFSET]
    return v.assign(epoch=ep)


def build():
    v = pd.concat([epoch("A2", need_consdb=False), epoch("C")], ignore_index=True)
    v = v.rename(columns={"azimuth_deg_consdb": "azimuth_deg"})
    for c in ("altitude_deg", "azimuth_deg", "rotator_angle_deg"):
        v[c] = v[c].astype(float)
    trim = np.zeros((len(v), 10))
    trim[:, MTAOS_COLLIMATION_DOF] = v[[f"dof{i}" for i in MTAOS_COLLIMATION_DOF]].to_numpy(float)
    v["ca_mtaos"], v["ce_mtaos"] = (20.0 * trim @ mtaos_matrix()).T

    el, rot, g = v24_grid()
    E, R = v.altitude_deg.to_numpy(), v.rotator_angle_deg.to_numpy()
    with np.errstate(invalid="ignore"):
        inside = (E >= el[0]) & (E <= el[-1]) & (R >= rot[0]) & (R <= rot[-1])
    for c in ("ca", "ce"):
        out = np.full(len(v), np.nan)
        out[inside] = RegularGridInterpolator((el, rot), g[c])(np.column_stack([E, R])[inside])
        v[f"{c}_v24"] = out

    files = glob.glob(str(SIGNED_RUN / "signed_rotation_*.parquet"))
    sr = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    v = v.merge(sr[["visit_id", "bt_delta_rot_signed_arcsec"]]
                .rename(columns={"bt_delta_rot_signed_arcsec": "signed_rot_arcsec"}),
                on="visit_id", how="left")
    keep = ["epoch", "visit_id", "day_obs", "seq_num", "img_type", "obs_start",
            "altitude_deg", "azimuth_deg", "rotator_angle_deg"] + VA_COLS + \
        ["ca_mtaos", "ce_mtaos", "ca_v24", "ce_v24", "signed_rot_arcsec"]
    return v[keep].reset_index(drop=True)


def metadata():
    el, rot, g = v24_grid()
    return {"epochs": {k: EPOCHS[k] for k in ("A2", "C")},
            "tpoint_model_20260217_arcsec": MODEL,
            "mtaos_matrix": {"source": f"ts_config_mttcs {MTAOS_CONFIG[0]} {MTAOS_CONFIG[1]}",
                             "collimation_dof": list(map(int, MTAOS_COLLIMATION_DOF)),
                             "rows_dof0_9_ca_ce": mtaos_matrix().tolist(),
                             "scale_arcsec_per_mm": 20.0},
            "v24_grid": {"source": f"lut_astrometry {LUT[0]}@{LUT[1]}", "el_deg": el.tolist(),
                         "rot_deg": rot.tolist(), "ca_arcsec": g["ca"].tolist(),
                         "ce_arcsec": g["ce"].tolist()},
            "max_offset_arcsec": MAX_OFFSET}


def write(v, path):
    t = pa.Table.from_pandas(v, preserve_index=False)
    meta = dict(t.schema.metadata or {})
    meta[b"rubin_pointing"] = json.dumps(metadata()).encode()
    pq.write_table(t.replace_schema_metadata(meta), path)
