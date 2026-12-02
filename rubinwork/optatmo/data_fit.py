"""Prepare PSF-star moments for the fit.

1. load the per-star moment catalog (DVCS frame, arcsec**n), clip outliers;
2. swap DVCS to CCS, then rotate moments and field positions CCS to OCS by the
   rotator angle (`frames`);
3. median-bin stars on a per-detector sub-CCD grid, with robust errors;
4. pack the bins as the catalog `fit.assemble` takes.
"""

import numpy as np
import pandas as pd

from rubinwork.optatmo.jax_optatmo import MOMENT_LABELS
from rubinwork.optatmo import frames


def load_and_prep(stars, sign=1, rot_deg=None, clip_thr=5.0):
    """Load catalog, rotate CCS->OCS. Returns dict of arrays (OCS frame).

    `stars` is a parquet path or a `pandas.DataFrame` with the columns
    `rubinwork.products.psf_star_moments` writes. rot_deg (deg) overrides the
    per-row rotator angle.
    """
    df = stars if isinstance(stars, pd.DataFrame) else pd.read_parquet(stars)
    label = 'stars' if isinstance(stars, pd.DataFrame) else str(stars).split('/')[-1]
    if rot_deg is not None:
        df = df.assign(rot_deg=rot_deg)
    mom = np.column_stack([df[k].to_numpy() for k in MOMENT_LABELS])

    # robust MAD-based outlier rejection on the fit moments (blends/artifacts
    # give wild 3rd-order values); keep stars within clip_thr robust-sigma.
    keep = np.ones(len(df), bool)
    for k in ['e0', 'e1', 'e2', 'M21', 'M12', 'M30', 'M03', 'M22']:
        v = mom[:, MOMENT_LABELS.index(k)]
        med = np.nanmedian(v)
        mad = 1.4826 * np.nanmedian(np.abs(v - med)) + 1e-30
        keep &= np.abs(v - med) < clip_thr * mad
    df = df[keep].reset_index(drop=True)
    mom = mom[keep]

    # The old extractor named these columns thx_ccs_deg/thy_ccs_deg.
    xcol, ycol = (('thx_dvcs_deg', 'thy_dvcs_deg') if 'thx_dvcs_deg' in df.columns
                  else ('thx_ccs_deg', 'thy_ccs_deg'))
    # thx_dvcs_deg/thy_dvcs_deg (from cameraGeom FIELD_ANGLE) and the recomputed
    # HSM moments are actually DVCS, not CCS.  DVCS and CCS differ by a fixed
    # x<->y reflection (thx_CCS = field_y); apply it to BOTH positions and
    # moments BEFORE the rotator rotation to OCS, so the star data lands in the
    # same OCS frame as the MIW model.  Skipping it made the whole dataset a
    # mirror image of true OCS -> good moment fit but reflected wavefront and
    # poor CWFS-corner correlation.  See frames.dvcs_to_ccs_*.
    mom = frames.dvcs_to_ccs_moments(mom)
    thx_ccs, thy_ccs = frames.dvcs_to_ccs_field(
        df[xcol].to_numpy(), df[ycol].to_numpy())

    rot = np.deg2rad(df['rot_deg'].to_numpy())
    mom_ocs = np.array([frames.rotate_moments(mom[i], rot[i], sign)
                        for i in range(len(df))])
    thx_ocs, thy_ocs = frames.rotate_field(thx_ccs, thy_ccs, rot, sign)
    err = np.column_stack([df.get(k + '_err', pd.Series(np.full(len(df), np.nan)))
                           .to_numpy() for k in MOMENT_LABELS])
    print(f'  {label}: kept {keep.sum()}/{len(keep)} stars '
          f'(clipped {(~keep).sum()} outliers)')
    return dict(thx=thx_ocs, thy=thy_ocs, rot=rot, mom=mom_ocs, err=err,
                detector=df['detector'].to_numpy(), x=df['x'].to_numpy(),
                y=df['y'].to_numpy())


def bin_grid(prep, cell_deg=0.10, min_n=3):
    """Median-bin stars on a *per-detector* sub-CCD grid; empirical errors.

    Bins are keyed by (detector, sub-CCD field cell) so a cell never straddles
    two CCDs -- this preserves the per-CCD focal-plane-height Z4 step (the focus
    diversity that breaks the Z4<->seeing degeneracy) and gives each cell a
    single, well-defined detector for the per-detector CCS intrinsic lookup.
    cell_deg ~ half a CCD (~0.2 deg) yields a few cells per CCD.
    """
    thx, thy, mom, det = prep['thx'], prep['thy'], prep['mom'], prep['detector']
    ix = np.floor(thx / cell_deg).astype(np.int64)
    iy = np.floor(thy / cell_deg).astype(np.int64)
    keys = det.astype(np.int64) * 1_000_000 + (ix + 500) + 1000 * (iy + 500)
    out_thx, out_thy, out_mom, out_err, out_rot, out_det, out_n = (
        [], [], [], [], [], [], [])
    for k in np.unique(keys):
        m = keys == k
        if m.sum() < min_n:
            continue
        out_thx.append(np.median(thx[m]))
        out_thy.append(np.median(thy[m]))
        med = np.median(mom[m], axis=0)
        out_mom.append(med)
        # robust error on the median: 1.253 * std / sqrt(n)
        out_err.append(1.253 * np.std(mom[m], axis=0) / np.sqrt(m.sum()))
        out_rot.append(np.median(prep['rot'][m]))
        out_det.append(int(det[m][0]))          # single detector by construction
        out_n.append(int(m.sum()))
    return dict(thx=np.array(out_thx), thy=np.array(out_thy),
                rot=np.array(out_rot), mom=np.array(out_mom),
                err=np.array(out_err), detector=np.array(out_det, int),
                n=np.array(out_n, int))


def to_catalog(binned):
    err = binned['err'].copy()
    # floor tiny errors to avoid over-weighting
    for j in range(err.shape[1]):
        col = err[:, j]
        good = np.isfinite(col) & (col > 0)
        if good.any():
            col[~good | (col < 0.1 * np.median(col[good]))] = np.median(col[good])
        err[:, j] = col
    return {'thx_deg': binned['thx'], 'thy_deg': binned['thy'],
            'rotator_rad': binned['rot'], 'moments': binned['mom'],
            'errors': err, 'detector': binned['detector']}
