"""Build ``psf_star_moments`` visit partitions (run on the USDF: Butler and ConsDB).

For each visit: select clean PSF stars from the variant's source catalog, cut stamps
from its calibrated images, recompute HSM moments (2nd to 4th order, the estimator
the JAX model matches) with errors, and record the DVCS field angle. Visit metadata
(band, camera rotator angle, pointing) comes from ConsDB.

Measure visits::

    python -m rubinwork.products.psf_star_moments.builders.build \\
        --visits 2026051300025 2026051300028

Import a directory of ``psfmoments_<visit>.parquet`` files written by the old
``optatmo/code/extract_psf_moments.py`` (same selection, same estimator) instead of
re-measuring; the 928 famcwfs_prod visits came in this way::

    python -m rubinwork.products.psf_star_moments.builders.build --import-dir DIR
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from .. import reader
from ... import manifest

__all__ = ["MKEYS", "EKEYS", "FAM_FALLBACK_VARIANT", "fetch_visit_meta", "extract_visit",
           "write_visit", "main"]

#: fam_tables variant whose visits table supplies the rotator angle (``rotTelPos``,
#: deg) of a FAM in-focus visit with no ConsDB quicklook row (all of 20260430).
FAM_FALLBACK_VARIANT = 'danish_1_2'

MKEYS = ['e0', 'e1', 'e2', 'M21', 'M12', 'M30', 'M03',
         'M22', 'M31', 'M13', 'M40', 'M04']
EKEYS = ['e0', 'e1', 'e2', 'M21', 'M12', 'M30', 'M03', 'M22']


def fetch_visit_meta(visits, instrument='lsstcam'):
    """Per-visit band, filter, camera rotator and pointing from ConsDB.

    A visit with no ConsDB rotator angle, or no ConsDB row, that is the in-focus
    exposure of a FAM triplet (``seq_num`` one after the ``fam_tables`` key) takes
    the ``fam_tables`` `FAM_FALLBACK_VARIANT` rotator angle and pointing instead.

    Returns
    -------
    meta : `pandas.DataFrame`
        Indexed by ``visit``: ``day_obs``, ``seq_num``, ``band``,
        ``physical_filter``, ``rot_deg`` (deg), ``rot_source``
        (``consdb_physical_rotator_angle`` or ``fam_tables_<variant>_rotator_angle``),
        ``alt_deg``, ``az_deg`` (deg).
    """
    from rubinwork.common.telemetry_clients import make_consdb_client
    cdb = make_consdb_client(url='auto')
    out = []
    ids = [int(v) for v in visits]
    for i in range(0, len(ids), 500):
        chunk = ','.join(str(v) for v in ids[i:i + 500])
        q = f"""SELECT v1.visit_id, v1.day_obs, v1.seq_num, v1.band, v1.physical_filter,
                       v1.altitude, v1.azimuth, ql.physical_rotator_angle
                FROM cdb_{instrument}.visit1 v1
                LEFT JOIN cdb_{instrument}.visit1_quicklook ql
                     ON v1.visit_id = ql.visit_id
                WHERE v1.visit_id IN ({chunk})"""
        out.append(cdb.query(q).to_pandas())
    df = pd.concat(out, ignore_index=True)
    meta = pd.DataFrame({
        'visit': df['visit_id'].astype(np.int64),
        'day_obs': df['day_obs'].astype(int), 'seq_num': df['seq_num'].astype(int),
        'band': df['band'].astype(str), 'physical_filter': df['physical_filter'].astype(str),
        'rot_deg': pd.to_numeric(df['physical_rotator_angle'], errors='coerce'),
        'alt_deg': pd.to_numeric(df['altitude'], errors='coerce'),
        'az_deg': pd.to_numeric(df['azimuth'], errors='coerce')})
    meta['rot_source'] = np.where(meta.rot_deg.notna(), 'consdb_physical_rotator_angle', '')
    meta = meta.set_index('visit')
    missing = [v for v in ids if v not in meta.index or not np.isfinite(meta.loc[v, 'rot_deg'])]
    if missing:
        meta = _fam_fallback(meta, missing)
    return meta


def _fam_fallback(meta, missing):
    from rubinwork.products import fam_tables
    fam = fam_tables.load_table('visits', FAM_FALLBACK_VARIANT)
    fam = fam.assign(infocus=(fam.day_obs.astype(np.int64) * 100000
                              + fam.seq_num.astype(np.int64) + 1)).set_index('infocus')
    src = f'fam_tables_{FAM_FALLBACK_VARIANT}_rotator_angle'
    for v in missing:
        if v not in fam.index:
            continue
        r = fam.loc[v]
        if v not in meta.index:
            meta.loc[v, ['day_obs', 'seq_num', 'band', 'physical_filter']] = [
                v // 100000, v % 100000, str(r['band']), '']
        # danish_1_2 alt and az are bare floats in radians.
        meta.loc[v, ['rot_deg', 'alt_deg', 'az_deg', 'rot_source']] = [
            float(r['rotator_angle']), float(np.degrees(r['alt'])),
            float(np.degrees(r['az'])), src]
    return meta


def extract_visit(b, cam, visit, cfg):
    """Measure one visit's stars.

    Returns
    -------
    stars : `pandas.DataFrame`
        See `reader.load_stars`.
    """
    import galsim
    import lsst.geom as geom
    from lsst.afw.cameraGeom import FIELD_ANGLE, PIXELS
    from rubinwork.hsm_moments import measure_hsm_moments

    coll, half = cfg['collection'], int(cfg['stamp_half'])
    st = b.get(cfg['catalog_dataset'], collections=coll,
               instrument='LSSTCam', visit=visit).to_pandas()
    snr = st.psfFlux / st.psfFluxErr
    ps = st[st.detect_isPrimary & (st.extendedness < 0.5) & (snr > cfg['snr_min'])
            & (~st.pixelFlags_saturated) & (~st.pixelFlags_edge)
            & (~st.pixelFlags_interpolatedCenter) & (~st.pixelFlags_bad)
            & np.isfinite(st.psfFlux) & (st.psfFlux > 0)]
    # Brightest per detector, for uniform focal-plane coverage.
    ps = (ps.sort_values('psfFlux', ascending=False)
          .groupby('detector').head(int(cfg['max_per_ccd'])))
    rows = []
    for det in sorted(ps.detector.unique()):
        sub = ps[ps.detector == det]
        try:
            exp = b.get(cfg['image_dataset'], collections=coll,
                        instrument='LSSTCam', visit=visit, detector=int(det))
        except Exception:
            continue
        img, var = exp.image.array, exp.variance.array
        ny, nx = img.shape
        tr = cam[int(det)].getTransform(PIXELS, FIELD_ANGLE)
        for _, r in sub.iterrows():
            xi, yi = int(round(r.x)), int(round(r.y))
            if xi < half or yi < half or xi >= nx - half or yi >= ny - half:
                continue
            sl = np.s_[yi - half:yi + half + 1, xi - half:xi + half + 1]
            stamp = np.ascontiguousarray(img[sl].astype(float))
            nv = float(np.nanmedian(var[sl]))
            try:
                mom, err = measure_hsm_moments(galsim.Image(stamp, scale=0.2),
                                               noise_var=nv)
            except Exception:
                mom = None
            if mom is None:
                continue
            fa = tr.applyForward(geom.Point2D(float(r.x), float(r.y)))
            rec = {'visit': int(visit), 'detector': int(det), 'x': r.x, 'y': r.y,
                   'thx_dvcs_deg': np.degrees(fa.getX()),
                   'thy_dvcs_deg': np.degrees(fa.getY()),
                   'psfFlux': r.psfFlux,
                   'ixx_tbl': r.ixx, 'iyy_tbl': r.iyy, 'ixy_tbl': r.ixy}
            for k in MKEYS:
                rec[k] = mom[k]
            for k in EKEYS:
                rec[k + '_err'] = np.sqrt(err[k])
            rows.append(rec)
    return pd.DataFrame(rows)


def write_visit(visit, stars, meta_row, variant, extra_config=None):
    """Write one partition (stars, visit row, manifest)."""
    cfg = reader.variant_config(variant)
    out = reader.visit_dir(visit, variant)
    out.mkdir(parents=True, exist_ok=True)
    stars.to_parquet(out / 'stars.parquet', index=False)
    vrow = dict(visit=int(visit), **{k: meta_row[k] for k in
                ('day_obs', 'seq_num', 'band', 'physical_filter', 'rot_deg',
                 'rot_source', 'alt_deg', 'az_deg')},
                n_stars=int(len(stars)),
                n_detectors=int(stars.detector.nunique()) if len(stars) else 0)
    pd.DataFrame([vrow]).to_parquet(out / 'visit.parquet', index=False)
    config = dict(cfg, visit=int(visit), **(extra_config or {}))
    return manifest.write(out, product=reader.PRODUCT, variant=variant,
                          build=f'{reader.VISITS_DIR}/{int(visit)}', config=config)


def _old_to_new(df):
    """Rename the old extractor's columns: its ``*_ccs_deg`` held DVCS angles."""
    df = df.rename(columns={'thx_ccs_deg': 'thx_dvcs_deg', 'thy_ccs_deg': 'thy_dvcs_deg'})
    df = df.drop(columns=[c for c in ('rot_deg',) if c in df.columns])
    df['visit'] = df['visit'].astype(np.int64)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog='python -m rubinwork.products.psf_star_moments.builders.build',
        description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--visits', type=int, nargs='+', help='visit ids to measure')
    src.add_argument('--visit-file', help='text file, one visit id per line')
    src.add_argument('--import-dir',
                     help='directory of old psfmoments_<visit>.parquet files to import')
    ap.add_argument('--variant', default=reader.PRODUCT_VARIANT)
    ap.add_argument('--task', type=int, default=0,
                    help='this task index: measures visits task, task + n_tasks, ...')
    ap.add_argument('--n-tasks', type=int, default=1)
    ap.add_argument('--skip-existing', action='store_true',
                    help='skip visits that already have a complete partition')
    ap.add_argument('--only-nan-rotator', action='store_true',
                    help='redo only partitions whose visit table has no rotator angle')
    args = ap.parse_args(argv)
    cfg = reader.variant_config(args.variant)

    if args.import_dir:
        files = sorted(glob.glob(os.path.join(args.import_dir, 'psfmoments_*.parquet')))
        visits = [int(os.path.basename(f)[len('psfmoments_'):-len('.parquet')])
                  for f in files]
    else:
        files = None
        visits = (args.visits if args.visits else
                  [int(x) for x in open(args.visit_file).read().split() if x.strip()])
        visits = visits[args.task::args.n_tasks]
    if args.only_nan_rotator:
        vt = reader.visit_table(args.variant)
        redo = set(vt.loc[vt.rot_deg.isna(), 'visit'].astype(np.int64))
        keep = [i for i, v in enumerate(visits) if v in redo]
        visits = [visits[i] for i in keep]
        files = [files[i] for i in keep] if files else None
    elif args.skip_existing:
        done = set(reader.visits(args.variant))
        keep = [i for i, v in enumerate(visits) if v not in done]
        visits = [visits[i] for i in keep]
        files = [files[i] for i in keep] if files else None
    print(f'{len(visits)} visits to {"import" if files else "measure"} '
          f'into {reader.PRODUCT}/{args.variant}')
    if not visits:
        return
    meta = fetch_visit_meta(visits)

    if files:
        for f, v in zip(files, visits):
            if v not in meta.index or not np.isfinite(meta.loc[v, 'rot_deg']):
                print(f'  {v}: no rotator angle in ConsDB or fam_tables, skipped')
                continue
            stars = _old_to_new(pd.read_parquet(f))
            write_visit(v, stars, meta.loc[v], args.variant,
                        extra_config={'imported_from': os.path.abspath(f)})
            print(f'  {v}: imported {len(stars)} stars')
        return

    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam
    b = Butler(cfg['repo'])
    cam = LsstCam.getCamera()
    for v in visits:
        if v not in meta.index or not np.isfinite(meta.loc[v, 'rot_deg']):
            print(f'  {v}: no rotator angle in ConsDB or fam_tables, skipped')
            continue
        try:
            stars = extract_visit(b, cam, v, cfg)
        except LookupError as exc:
            print(f'  {v}: no {cfg["catalog_dataset"]} ({exc}), skipped')
            continue
        if not len(stars):
            print(f'  {v}: no stars measured (no {cfg["image_dataset"]}?), skipped',
                  flush=True)
            continue
        write_visit(v, stars, meta.loc[v], args.variant)
        print(f'  {v}: {len(stars)} stars on {stars.detector.nunique()} detectors, '
              f'rot {meta.loc[v, "rot_deg"]:.2f} deg')


if __name__ == '__main__':
    main()
