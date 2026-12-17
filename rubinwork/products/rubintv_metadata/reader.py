"""Read the ``rubintv_metadata`` copy of RubinTV's per-night sidecar metadata."""
import json
import re

import numpy as np
import pandas as pd

from .. import catalog

PRODUCT = "rubintv_metadata"
VARIANT = "lsstcam"
BUILD = "live"
_NIGHT_RE = re.compile(r"^dayObs_(\d{8})\.json$")

#: RubinTV key -> column name, for `pointing_offsets`.
POINTING_KEYS = {
    "delta Ra (arcsec)": "delta_ra_arcsec",
    "delta Dec (arcsec)": "delta_dec_arcsec",
    "delta Rot (arcsec)": "delta_rot_arcsec",
    "RA": "ra_deg",
    "Dec": "dec_deg",
    "Elevation": "elevation_deg",
    "Azimuth": "azimuth_deg",
    "Rotator physical position": "rotator_deg",
    "Sky angle": "sky_angle_deg",
}


def build_dir(variant=VARIANT, build=BUILD):
    """Where a build is written, whether or not its manifest exists yet."""
    return catalog.products_root() / PRODUCT / variant / build


def _dir(variant, build):
    try:
        return catalog.path(PRODUCT, variant, build)
    except catalog.ProductNotFound:
        return build_dir(variant, build)


def nights(variant=VARIANT, build=BUILD):
    """Every ``day_obs`` held, ascending."""
    d = _dir(variant, build)
    return sorted(int(m.group(1)) for p in d.iterdir() if (m := _NIGHT_RE.match(p.name)))


def night_path(day_obs, variant=VARIANT, build=BUILD):
    """The JSON file of one night."""
    return _dir(variant, build) / f"dayObs_{int(day_obs)}.json"


def load_night(day_obs, variant=VARIANT, build=BUILD):
    """All RubinTV metadata of one night, one row per exposure.

    Returns
    -------
    df : `pandas.DataFrame`
        ``day_obs``, ``seq_num`` and one column per RubinTV key, values as RubinTV wrote
        them (often strings). Empty if the night is not held.
    """
    p = night_path(day_obs, variant, build)
    if not p.exists():
        return pd.DataFrame(columns=["day_obs", "seq_num"])
    with open(p) as f:
        d = json.load(f)
    df = pd.DataFrame.from_dict(d, orient="index")
    df.insert(0, "seq_num", pd.to_numeric(df.index, errors="coerce").astype("Int64"))
    df.insert(0, "day_obs", int(day_obs))
    return df.dropna(subset=["seq_num"]).reset_index(drop=True)


def pointing_offsets(day_obs, variant=VARIANT, build=BUILD):
    """RubinTV pointing offsets of one night, as numbers.

    Returns
    -------
    df : `pandas.DataFrame`
        ``day_obs``, ``seq_num``, ``delta_ra_arcsec`` (raw minus fitted RA, arcsec of RA,
        no cos Dec), ``delta_dec_arcsec`` (raw minus fitted Dec) [arcsec],
        ``delta_rot_arcsec`` (unsigned) [arcsec], and RubinTV's ``ra_deg``, ``dec_deg``,
        ``elevation_deg``, ``azimuth_deg``, ``rotator_deg``, ``sky_angle_deg`` [deg].
        Rows with no offsets (plate solve failed or not run) are dropped.
    """
    df = load_night(day_obs, variant, build)
    out = df[["day_obs", "seq_num"]].copy()
    for key, col in POINTING_KEYS.items():
        out[col] = (pd.to_numeric(df[key], errors="coerce") if key in df
                    else np.nan)
    return out.dropna(subset=["delta_ra_arcsec", "delta_dec_arcsec"]).reset_index(drop=True)
