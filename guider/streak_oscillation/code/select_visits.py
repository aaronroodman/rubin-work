"""Select visits for the streak study by PSF ellipticity, seeing and whisker coherence.

Visit-level cuts come from ConsDB ``visit1_quicklook``; the whisker coherence from the
per-detector moments in ``ccdvisit1_quicklook``. Coherence is |<e>| / <|e|> over the
science detectors (dimensionless; 1 when every whisker points the same way), with
e = (Ixx - Iyy, 2 Ixy) / (Ixx + Iyy) in each detector's pixel frame. The science CCDs
share one orientation, so the mean is meaningful.

Writes ``visits_<label>.parquet`` (all visits passing the seeing and ellipticity cuts, with
coherence) into the run directory.
"""

import argparse

import numpy as np
import pandas as pd

from rubinwork.common import study_run
from rubinwork.common.telemetry_clients import make_consdb_client

PIXEL_SCALE = 0.2  # arcsec per pixel
SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day-obs-min", type=int, default=20260601)
    p.add_argument("--day-obs-max", type=int, default=20261212)
    p.add_argument("--fwhm-max", type=float, default=1.0, help="arcsec")
    p.add_argument("--e-min", type=float, default=0.1, help="e of the median moments, dimensionless")
    p.add_argument("--label", default="consdb_cuts")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run = study_run("guider/streak_oscillation", args.label)
    client = make_consdb_client("auto")

    q = f"""
        SELECT v.visit_id, v.day_obs, v.seq_num, v.band, v.physical_filter,
               v.exp_time, v.altitude, v.azimuth, v.sky_rotation,
               q.psf_sigma_median,
               q.psf_ixx_median, q.psf_iyy_median, q.psf_ixy_median
        FROM cdb_lsstcam.visit1 AS v
        JOIN cdb_lsstcam.visit1_quicklook AS q ON v.visit_id = q.visit_id
        WHERE v.day_obs BETWEEN {args.day_obs_min} AND {args.day_obs_max}
          AND v.img_type = 'science'
    """
    vis = client.query(q).to_pandas()
    for c in ("psf_sigma_median", "psf_ixx_median", "psf_iyy_median", "psf_ixy_median"):
        vis[c] = vis[c].astype(float)
    vis["fwhm_arcsec"] = vis["psf_sigma_median"] * SIGMA_TO_FWHM * PIXEL_SCALE
    # psf_ellipticity_median is unpopulated in ConsDB; use e of the median moments.
    tr = vis.psf_ixx_median + vis.psf_iyy_median
    vis["e_med"] = np.hypot(vis.psf_ixx_median - vis.psf_iyy_median,
                            2.0 * vis.psf_ixy_median) / tr
    print(f"science visits {len(vis)}")
    sel = vis[(vis.fwhm_arcsec < args.fwhm_max)
              & (vis.e_med > args.e_min)].copy()
    print(f"FWHM < {args.fwhm_max} arcsec and e of median moments > {args.e_min}: {len(sel)}")
    if sel.empty:
        return

    ids = ", ".join(str(v) for v in sel.visit_id)
    q = f"""
        SELECT c.visit_id, c.detector, k.psf_ixx, k.psf_iyy, k.psf_ixy
        FROM cdb_lsstcam.ccdvisit1 AS c
        JOIN cdb_lsstcam.ccdvisit1_quicklook AS k ON c.ccdvisit_id = k.ccdvisit_id
        WHERE c.visit_id IN ({ids}) AND c.detector < 189
    """
    ccd = client.query(q).to_pandas().dropna().astype(float)
    tr = ccd.psf_ixx + ccd.psf_iyy
    ccd["e1"] = (ccd.psf_ixx - ccd.psf_iyy) / tr
    ccd["e2"] = 2.0 * ccd.psf_ixy / tr
    ccd["e"] = np.hypot(ccd.e1, ccd.e2)
    g = ccd.groupby("visit_id")
    coh = pd.DataFrame({
        "n_ccd": g.size(),
        "e1_mean": g.e1.mean(),
        "e2_mean": g.e2.mean(),
        "e_abs_mean": g.e.mean(),
    })
    coh["coherence"] = np.hypot(coh.e1_mean, coh.e2_mean) / coh.e_abs_mean
    # Whisker angle in the detector pixel frame, deg; e is spin-2 so the angle is half.
    coh["whisker_deg"] = 0.5 * np.degrees(np.arctan2(coh.e2_mean, coh.e1_mean))
    sel = sel.merge(coh, left_on="visit_id", right_index=True, how="left")

    out = run.path / f"visits_{args.label}.parquet"
    sel.to_parquet(out)
    print(f"wrote {out}")
    print(sel.groupby("day_obs").agg(n=("visit_id", "size"),
                                     coh_med=("coherence", "median"),
                                     n_coh07=("coherence", lambda c: int((c > 0.7).sum())))
          .to_string())


if __name__ == "__main__":
    main()
