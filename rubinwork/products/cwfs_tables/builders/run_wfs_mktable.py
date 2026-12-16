#!/usr/bin/env python3
"""Ingest the in-focus corner-WFS (cwfs) aggregate tables, paired to FAM triplets.

The corner wavefront sensors (SW0 — the extra-focal inner halves of R00/R04/R40/
R44) see defocused donuts during the *in-focus* exposure of each FAM triplet.
The triplet order is intra, extra, in-focus, and the FAM ``visits.parquet``
seq_num is the EXTRA-focal exposure, so the in-focus exposure is **FAM_seq + 1**
(verified against the Butler: FAM aggregate seqs …122,125,128; cwfs in-focus
seqs …123,126,129).

This walks the already-built FAM ``output/fam_processing/<P>/visits.parquet``, reads each
in-focus exposure's ``aggregateAOSVisitTableRaw`` from the param_set's
``wfs_collection`` (reusing intrinsics_lib.get_aggregate_zernikes — the cwfs
table has the same schema as FAM, plus per-corner intra/extra positions), tags
each donut with the paired FAM seq_num and the FAM visit's rotator/elevation (so
WFS and FAM share the same rotator binning), and writes:

    <out-dir>/donuts.parquet               per-corner WFS donuts: zk_<coord>,
        zk_intrinsic_<coord>, thx/thy_<coord>[_intra/_extra], detector,
        day_obs, seq_num (in-focus), fam_seq_num, rotator_angle, alt
    <out-dir>/visits.parquet               one row per in-focus exposure

Validation (default on): mean WFS Zernike_j vs ordinal in-focus image, with the
FAM k=1 (field-mean) DZ coefficient z{prefix}_z{j}_c1 overlaid per image →
<out-dir>/wfs_mktable_validation.pdf .  The pipeline passes
output/wfs_ingest/<P>/<cwfs>/ as --out-dir.  RSP-only (Butler).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import QTable, vstack

from lsst.ts.intrinsic.wavefront.intrinsics_lib import get_aggregate_zernikes, load_param_sets

# Extra-focal SW0 corner detectors (the aggregate keys each pair under this SW0
# detector name; the per-detector `zernikes` tables live on these detector ids).
AIDONUT_SW0 = {191: 'R00_SW0', 195: 'R04_SW0', 199: 'R40_SW0', 203: 'R44_SW0'}


def _sid(x):
    """donut id as str, or None if masked (`zernikes` ids are <U21 strings)."""
    if x is np.ma.masked or np.ma.is_masked(x):
        return None
    s = str(x)
    return None if s in ('', 'masked', '--') else s


def _xy(q):
    """(x, y) floats from a structured ('x','y') Quantity/void element, unit stripped."""
    return np.array([float(getattr(q['x'], 'value', q['x'])),
                     float(getattr(q['y'], 'value', q['y']))])


def _zk_um(q):
    """Zernike vector -> float array in microns (aggregate zk may be a Quantity)."""
    if hasattr(q, 'unit'):
        import astropy.units as u
        try:
            return np.asarray(q.to_value(u.um), float).ravel()
        except Exception:
            pass
    return np.asarray(getattr(q, 'value', q), float).ravel()


def get_aidonut_zernikes(butler, day_obs, seq_num, coord):
    """ai_donut reader: the collection has no joined aggregateAOSVisitTableRaw, only
    `aggregateZernikesRaw` (zk_{OCS,CCS,NW} + intrinsic, no positions) and per-detector
    `zernikes` (positions: intra/extra_field in deg, centroids in pix).  Join the two on
    (detector, intra/extra donut id) and build the standard donuts schema.

    Position transform (determined empirically, determine_wfs_field_frame.py):
      thx_CCS = deg2rad(field_y), thy_CCS = deg2rad(field_x)   [x<->y swap, deg->rad]
      [thx_OCS, thy_OCS] = R(rotTelPos) . [thx_CCS, thy_CCS]
      paired thx/thy = mean(intra, extra).
    Returns (astropy Table with the keep columns, visit_meta) or (None, None).
    """
    from astropy.table import Table
    try:
        agg = butler.get('aggregateZernikesRaw', day_obs=day_obs, seq_num=seq_num)
    except Exception:
        print(f'DatasetNotFoundError: No aggregateZernikesRaw for '
              f'day_obs={day_obs}, seq_num={seq_num}')
        return None, None
    meta = agg.meta
    theta = float(getattr(meta.get('rotTelPos', 0.0), 'value', meta.get('rotTelPos', 0.0)))
    ct, st = np.cos(theta), np.sin(theta)

    def to_ocs(v):
        return np.array([ct * v[0] - st * v[1], st * v[0] + ct * v[1]])

    # positions per (detector-name, intra_id, extra_id) from the 4 SW0 `zernikes` tables
    pos = {}
    for det_id, det_name in AIDONUT_SW0.items():
        try:
            zt = butler.get('zernikes', day_obs=day_obs, seq_num=seq_num, detector=det_id)
        except Exception:
            continue
        for zr in zt:
            ii, ee = _sid(zr['intra_donut_id']), _sid(zr['extra_donut_id'])
            if ii is None or ee is None:
                continue
            fi, fe = _xy(zr['intra_field']), _xy(zr['extra_field'])           # deg
            if not (np.all(np.isfinite(fi)) and np.all(np.isfinite(fe))):
                continue
            ci, ce = _xy(zr['intra_centroid']), _xy(zr['extra_centroid'])     # pix
            ccs_i = np.deg2rad([fi[1], fi[0]]); ccs_e = np.deg2rad([fe[1], fe[0]])  # swap x,y
            pi, pe = (to_ocs(ccs_i), to_ocs(ccs_e)) if coord == 'OCS' else (ccs_i, ccs_e)
            pos[(det_name, ii, ee)] = (pi, pe, 0.5 * (ccs_i + ccs_e), ci, ce)

    zkc, zic = f'zk_{coord}', f'zk_intrinsic_{coord}'
    rows = []
    for r in agg:
        if not bool(r['used']):
            continue
        p = pos.get((str(r['detector']), _sid(r['intra_donut_id']), _sid(r['extra_donut_id'])))
        if p is None:
            continue
        pi, pe, ccs, ci, ce = p
        pair = 0.5 * (pi + pe)
        rows.append((str(r['detector']), _zk_um(r[zkc]), _zk_um(r[zic]),
                     pair[0], pair[1], pi[0], pe[0], pi[1], pe[1], ccs[0], ccs[1],
                     ci[0], ci[1], ce[0], ce[1]))
    if not rows:
        return None, None

    cols = list(zip(*rows))
    tbl = Table()
    tbl['detector'] = list(cols[0])
    tbl[zkc] = np.array(cols[1]); tbl[zic] = np.array(cols[2])
    tbl[f'thx_{coord}'] = cols[3]; tbl[f'thy_{coord}'] = cols[4]
    tbl[f'thx_{coord}_intra'] = cols[5]; tbl[f'thx_{coord}_extra'] = cols[6]
    tbl[f'thy_{coord}_intra'] = cols[7]; tbl[f'thy_{coord}_extra'] = cols[8]
    tbl['thx_CCS'] = cols[9]; tbl['thy_CCS'] = cols[10]
    tbl['centroid_x_intra'] = cols[11]; tbl['centroid_y_intra'] = cols[12]
    tbl['centroid_x_extra'] = cols[13]; tbl['centroid_y_extra'] = cols[14]
    noll = ([int(x) for x in meta['nollIndices']]
            if meta.get('nollIndices') is not None else None)
    return tbl, dict(band=meta.get('band', ''), nollIndices=noll)


_ZERNIKES_VISITS = {}


def _col_um(col):
    """A `zernikes` column in µm: a Quantity converts; a bare column is taken as nm."""
    if getattr(col, 'unit', None) is not None:
        import astropy.units as u
        return np.asarray(col.to_value(u.um), float)
    return np.asarray(col, float) / 1000.0


def get_aidonut_pairs(butler, day_obs, seq_num, coord, dataset_type='zernikes'):
    """AIDonut reader from the per-detector ``zernikes`` tables alone, with no aggregate.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        Butler whose default collection is the AIDonut RUN collection. It must not be a
        chain that also holds Danish aggregates: only ``zernikes`` is read here.
    day_obs, seq_num : `int`
        The in-focus exposure.
    coord : {'OCS', 'CCS'}
        Frame of the Zernikes and field angles written.
    dataset_type : `str`, optional
        Per-detector Zernike dataset type.

    Returns
    -------
    table : `astropy.table.Table` or `None`
        One row per ``used`` intra/extra donut pair on the four SW0 detectors:
        ``detector``; ``zk_<coord>``, ``zk_intrinsic_<coord>`` and ``zk_avg_<coord>``
        (the corner's ts_wep ``average`` row, the mean of the used pairs) in µm of
        wavefront; field angles ``thx/thy_<coord>[_intra/_extra]`` and ``thx/thy_CCS``
        in rad; centroids in pixels; ``rot_infocus_deg``, the in-focus visit's own
        rotator angle. `None` if the visit has no table or no used pair.
    meta : `dict` or `None`
        ``band`` and ``nollIndices``.

    Notes
    -----
    The ``Z<j>`` columns are CCS: they equal the donut_viz aggregate ``zk_CCS`` to
    6e-8 µm (visit 2026031500123). OCS is ``frames.ccs_to_ocs_zk`` at rotTelPos =
    parallactic angle − boresight rotation angle − π/2, from the table metadata; it
    reproduces the aggregate ``rotTelPos`` and ``zk_OCS``. Field angles are DVCS deg,
    so x and y swap for CCS.
    """
    from astropy.table import Table
    from rubinwork.common import frames

    key = id(butler)
    if key not in _ZERNIKES_VISITS:     # one query, so visits without AIDonut skip fast
        _ZERNIKES_VISITS[key] = {int(r.dataId['visit'])
                                 for r in butler.query_datasets(dataset_type, limit=None)}
    visit = int(day_obs) * 100000 + int(seq_num)
    if visit not in _ZERNIKES_VISITS[key]:
        return None, None

    rows, noll, band = [], None, ''
    for det_id, det_name in AIDONUT_SW0.items():
        try:
            zt = butler.get(dataset_type, instrument='LSSTCam', visit=visit,
                            detector=det_id)
        except Exception:
            continue
        zc = [c for c in zt.colnames if c[0] == 'Z' and c[1:].isdigit()]
        noll = [int(c[1:]) for c in zc]
        m = dict(zt.meta['extra'])
        band = str(m.get('band', band))
        rot = np.rad2deg(m['boresight_par_angle_rad'] - m['boresight_rot_angle_rad']
                         - np.pi / 2)
        rot = (rot + 180.0) % 360.0 - 180.0
        full = np.zeros((len(zt), max(noll) + 1, 2))
        for i, c in enumerate(zc):
            full[:, noll[i], 0] = _col_um(zt[c])
            full[:, noll[i], 1] = _col_um(zt[f'{c}_intrinsic'])
        if coord == 'OCS':
            full = np.stack([frames.ccs_to_ocs_zk(full[..., q], rot) for q in (0, 1)], -1)
        zk, zi = full[:, noll, 0], full[:, noll, 1]
        lab = np.asarray(zt['label']).astype(str)
        avg = zk[lab == 'average'][0] if (lab == 'average').any() else np.full(len(noll), np.nan)
        for i in np.where((lab != 'average') & np.asarray(zt['used'], bool))[0]:
            fi, fe = _xy(zt['intra_field'][i]), _xy(zt['extra_field'][i])     # DVCS deg
            if not (np.all(np.isfinite(fi)) and np.all(np.isfinite(fe))):
                continue
            ccs_i = np.deg2rad([fi[1], fi[0]])
            ccs_e = np.deg2rad([fe[1], fe[0]])
            if coord == 'OCS':
                pi = np.array(frames.ccs_to_ocs_field(*ccs_i, rot))
                pe = np.array(frames.ccs_to_ocs_field(*ccs_e, rot))
            else:
                pi, pe = ccs_i, ccs_e
            ci, ce = _xy(zt['intra_centroid'][i]), _xy(zt['extra_centroid'][i])
            pair, ccs = 0.5 * (pi + pe), 0.5 * (ccs_i + ccs_e)
            rows.append((det_name, zk[i], zi[i], avg, pair[0], pair[1], pi[0], pe[0],
                         pi[1], pe[1], ccs[0], ccs[1], ci[0], ci[1], ce[0], ce[1], rot))
    if not rows:
        return None, None
    cols = list(zip(*rows))
    tbl = Table()
    tbl['detector'] = list(cols[0])
    tbl[f'zk_{coord}'] = np.array(cols[1])
    tbl[f'zk_intrinsic_{coord}'] = np.array(cols[2])
    tbl[f'zk_avg_{coord}'] = np.array(cols[3])
    names = [f'thx_{coord}', f'thy_{coord}', f'thx_{coord}_intra', f'thx_{coord}_extra',
             f'thy_{coord}_intra', f'thy_{coord}_extra', 'thx_CCS', 'thy_CCS',
             'centroid_x_intra', 'centroid_y_intra', 'centroid_x_extra',
             'centroid_y_extra', 'rot_infocus_deg']
    for n, col in zip(names, cols[4:]):
        tbl[n] = np.array(col, float)
    return tbl, dict(band=band, nollIndices=noll)


def get_unpaired_zernikes(butler, day_obs, seq_num, coord, defocused_only=False,
                          dataset_type='aggregateAOSVisitTableRaw'):
    """Unpaired / neural CWFS (e.g. TARTS): a joined singular-position AOS table
    (thx_<coord>/thy_<coord>; no intra/extra split), so the paired
    get_aggregate_zernikes cannot read it.  Keep ALL rows -- TARTS does not
    populate the `used` flag -- and return the already-correctly-named singular
    columns.

    dataset_type: ``aggregateAOSVisitTableRaw`` = one row per donut (needs
    combine_offsets / defocused_only to cover corners), or
    ``aggregateAOSVisitTableAvg`` = TARTS's ML-combined value, ONE row per
    detector (all four corners' SW0+SW1 in a single in-focus exposure; no
    combine/defocus handling needed).  The zk_<coord> in both is in microns
    (the raw per-detector `zernikes` product is in nm; the aggregate is µm).

    defocused_only: keep only the majority SW-half for the exposure (the ~3mm
    out-of-focus side), dropping the singleton opposite half.  Returns (astropy
    Table, visit_meta) or (None, None)."""
    try:
        agg = butler.get(dataset_type, day_obs=day_obs, seq_num=seq_num)
    except Exception:
        print(f'DatasetNotFoundError: No {dataset_type} for '
              f'day_obs={day_obs}, seq_num={seq_num}')
        return None, None
    meta = dict(agg.meta)
    if len(agg) == 0:
        return None, None
    if 'used' in agg.colnames:                      # keep the real selection if any exists
        u = np.asarray(agg['used'], bool)
        if u.any():
            agg = agg[u]
    if defocused_only and 'detector' in agg.colnames and len(agg):
        det = np.array([str(x) for x in agg['detector']])
        is_sw0 = np.char.endswith(det, 'SW0')       # SW0 vs SW1 half of each corner raft
        keep_sw0 = int(is_sw0.sum()) >= int((~is_sw0).sum())
        agg = agg[is_sw0 if keep_sw0 else ~is_sw0]  # drop the minority (in-focus) half
    if len(agg) == 0:
        return None, None
    agg.meta = {}                                   # avoid vstack metadata conflicts
    noll = ([int(x) for x in meta['nollIndices']]
            if meta.get('nollIndices') is not None else None)
    return agg, dict(band=meta.get('band', ''), nollIndices=noll)


BLITZ_CORNER_COLUMNS = ('det_name', 'band', 'defocal_offsets', 'group_fit_success',
                        'thx_ocs', 'thy_ocs', 'thx_ccs', 'thy_ccs',
                        'zk_deviation_ocs', 'zk_intrinsic_ocs')
"""The ``donutBlitzCornerResults`` columns read; the per-donut images are left out."""


def get_blitz_corner_zernikes(butler, day_obs, seq_num, coord,
                              dataset_type='donutBlitzCornerResults'):
    """Danish 1.3 blitz unpaired corner reader: one ``donutBlitzCornerResults`` per visit.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
        Butler whose default collections hold the blitz corner runs; several are
        searched in order, so a science reprocessing can come before a smaller run.
    day_obs, seq_num : `int`
        The in-focus exposure.
    coord : {'OCS', 'CCS'}
        Frame of the Zernikes and field angles written.
    dataset_type : `str`, optional
        Blitz corner dataset type.

    Returns
    -------
    table : `astropy.table.Table` or `None`
        One row per donut whose group fit succeeded: ``detector``, ``zk_<coord>``
        (deviation plus intrinsic) and ``zk_intrinsic_<coord>`` in µm of wavefront, on
        the table's ``noll_indices``; ``thx/thy_<coord>`` and ``thx/thy_CCS`` in rad; and
        ``wfs_offset``, -1 intra-focal and 0 extra-focal, from the sign of the varying
        ``defocal_offsets`` element. `None` if the visit has no table or no good donut.
    meta : `dict` or `None`
        ``band`` and ``nollIndices``.

    Notes
    -----
    Donuts whose group fit failed carry deviations of hundreds of µm and are dropped.
    The Zernike vectors are 0-indexed on Noll, so ``noll_indices`` selects their columns
    directly, as in `rubinwork.products.fam_tables.builders.blitz_reader`.
    """
    from astropy.table import Table

    try:
        tab = butler.get(dataset_type, instrument='LSSTCam',
                         visit=int(day_obs) * 100000 + int(seq_num),
                         parameters={'columns': list(BLITZ_CORNER_COLUMNS),
                                     'strip_astropy_meta_yaml': False})
    except Exception:
        return None, None
    meta = dict(tab.meta)
    tab = tab[np.asarray(tab['group_fit_success'], bool)]
    if len(tab) == 0:
        return None, None
    noll = [int(j) for j in meta['noll_indices']]
    c = coord.lower()

    def bare(col):
        return np.asarray(getattr(tab[col], 'value', tab[col]), float)

    dev, intr = bare(f'zk_deviation_{c}')[:, noll], bare(f'zk_intrinsic_{c}')[:, noll]
    off = bare('defocal_offsets')
    k = int(np.argmax(np.ptp(off, axis=0))) if len(off) > 1 else 0
    if len(off) > 1 and np.ptp(off[:, k]) == 0:
        k = 0                       # one side only: the corner product varies element 0
    out = Table()
    out['detector'] = np.asarray(tab['det_name']).astype(str)
    out[f'zk_{coord}'] = dev + intr
    out[f'zk_intrinsic_{coord}'] = intr
    out[f'thx_{coord}'], out[f'thy_{coord}'] = bare(f'thx_{c}'), bare(f'thy_{c}')
    if coord != 'CCS':
        out['thx_CCS'], out['thy_CCS'] = bare('thx_ccs'), bare('thy_ccs')
    out['wfs_offset'] = np.where(off[:, k] < 0, -1, 0)
    return out, dict(band=str(tab['band'][0]), nollIndices=noll)


def _fam_noll(tables, prefix):
    """FAM Zernike (Noll) order taken from the fits.parquet field-mean column
    names {prefix}_z{j}_c1 -- the target order the CWFS zk are remapped onto so
    a differently-sized CWFS Noll set (e.g. TARTS 25 vs FAM 21) still lines up.

    ``tables`` is the directory holding the phase-1 fits.parquet."""
    import pyarrow.parquet as pq
    try:
        names = pq.ParquetFile(str(tables / 'fits.parquet')).schema.names
    except Exception:
        return None
    js = sorted(int(m.group(1)) for c in names
                if (m := re.match(rf'{re.escape(prefix)}_z(\d+)_c1$', c)))
    return js or None


def parse_collection_ranges(spec):
    """Normalize a variant's collection specification to date-ranged entries.

    A variant may name one collection for every night, or several keyed by
    ``day_obs`` range when a reprocessing covers only part of the span -- the same
    shape the FAM ``danish_1_2`` variant uses for its per-chunk collection overrides.

    Parameters
    ----------
    spec : `str` or `list` [`dict`]
        Either a bare collection name, or a list of
        ``{'day_obs': [lo, hi], 'collection': name}`` entries. ``day_obs`` bounds are
        inclusive, dimensionless date keys (``YYYYMMDD``).

    Returns
    -------
    ranges : `list` [`tuple`]
        ``(day_obs_min, day_obs_max, collection)``, with the bounds None where the
        specification gives no limit. One entry with both bounds None for a bare string.
    """
    if isinstance(spec, str):
        return [(None, None, spec)]
    ranges = []
    for item in spec:
        if isinstance(item, str):
            ranges.append((None, None, item))
            continue
        lo, hi = (item.get('day_obs') or [None, None])[:2]
        ranges.append((None if lo is None else int(lo),
                       None if hi is None else int(hi),
                       item['collection']))
    return ranges


def collection_for_day_obs(ranges, day_obs):
    """The first collection in `ranges` whose ``day_obs`` window contains `day_obs`.

    Parameters
    ----------
    ranges : `list` [`tuple`]
        As `parse_collection_ranges` returns.
    day_obs : `int`
        Night to resolve, a dimensionless ``YYYYMMDD`` date key.

    Returns
    -------
    collection : `str` or `None`
        None when no entry covers the night, which is how a visit outside every
        reprocessing's span is skipped rather than queried against the wrong collection.
    """
    for lo, hi, coll in ranges:
        if (lo is None or day_obs >= lo) and (hi is None or day_obs <= hi):
            return coll
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Either --variant (the cwfs_tables variant, which carries both the collection and
    # its upstream FAM param_set) or the original --param-set plus --wfs-name pair, which
    # reads the same configuration through the external package's param_sets.yaml.
    ap.add_argument('--variant', default=None,
                    help='cwfs_tables variant name (e.g. d12-refitWcs); an alternative '
                         'to --param-set plus --wfs-name')
    ap.add_argument('--param-set', default=None)
    ap.add_argument('--wfs-name', default=None,
                    help='CWFS variant key in the param_set wfs_collections map')
    ap.add_argument('--output-root', default='output')
    # The caller (the Snakefile) owns the output layout and may name directories
    # differently from the param_set / wfs_name keys, so each path this script
    # needs can be supplied directly rather than derived from those keys.
    ap.add_argument('--tables-dir', default=None,
                    help='dir holding the phase-1 fits/visits.parquet '
                         '(default: output/<ps>)')
    ap.add_argument('--out-dir', default=None,
                    help='directory to write into '
                         '(default: output/<ps>/wfs/<wfs-name>)')
    ap.add_argument('--coord-sys', default='OCS', choices=['OCS', 'CCS'])
    ap.add_argument('--dz-prefix', default='z1toz6')
    ap.add_argument('--no-plot', action='store_true')
    args = ap.parse_args()
    coord = args.coord_sys

    param_set, wfs_name = args.param_set, args.wfs_name
    if args.variant:
        if param_set or wfs_name:
            raise SystemExit('--variant is exclusive with --param-set / --wfs-name')
        # The variant names its upstream FAM variant and the key this entry has in that
        # variant's wfs_collections map; the configuration itself is still read below
        # through load_param_sets(), so both routes resolve identically.
        from rubinwork.products import cwfs_tables, fam_tables
        cwfs_cfg = cwfs_tables.variant_config(args.variant)
        wfs_name = cwfs_cfg['upstream_name']
        param_set = fam_tables.variant_config(cwfs_cfg['fam_variant'])['param_set']
    elif not (param_set and wfs_name):
        raise SystemExit('give --variant, or both --param-set and --wfs-name')

    pset = load_param_sets()[param_set]
    repo = pset['butler_repo']
    wfs_map = pset.get('wfs_collections') or {}
    if wfs_name not in wfs_map:
        raise SystemExit(f'param_set {param_set} has no wfs_collections entry '
                         f'{wfs_name!r} (have: {list(wfs_map)})')
    entry = wfs_map[wfs_name]                       # str, or {collection, seq_offset, dataset_type, reader}
    if isinstance(entry, dict):
        wfs_coll = entry.get('collection') or entry['collections']
        seq_offset = int(entry.get('seq_offset', 1))
        dataset_type = entry.get('dataset_type', 'aggregateAOSVisitTableRaw')
        reader = entry.get('reader')               # explicit reader override (e.g. 'unpaired')
        combine_offsets = entry.get('combine_offsets')   # unpaired: concat these seq offsets
        defocused_only = bool(entry.get('defocused_only', False))   # keep only ~3mm half
    else:
        wfs_coll, seq_offset = entry, 1             # bare string -> in-focus (fam+1)
        dataset_type, reader, combine_offsets = 'aggregateAOSVisitTableRaw', None, None
        defocused_only = False
    ps_base = Path(args.output_root) / param_set
    tables = Path(args.tables_dir) if args.tables_dir else ps_base
    out = (Path(args.out_dir) if args.out_dir
           else ps_base / 'wfs' / wfs_name)
    fam_visits = QTable.read(str(tables / 'visits.parquet'))
    print(f'[wfs_mktable] {param_set}: {len(fam_visits)} FAM visits; '
          f'cwfs collection {wfs_coll}')
    if not isinstance(wfs_coll, str):
        for lo, hi, coll in parse_collection_ranges(wfs_coll):
            print(f'  day_obs [{lo}, {hi}] -> {coll}')

    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam
    # One variant can carry several collections keyed by date range, as the FAM
    # `danish_1_2` does per chunk: a reprocessing usually covers one season, and the
    # collections are disjoint in day_obs, so which one holds a visit is a function of its
    # night.  A Butler is opened per collection and cached, since opening one costs
    # seconds and the walk is per visit.
    coll_ranges = parse_collection_ranges(wfs_coll)
    butlers = {}
    # The blitz corner variant lists several undated collections, searched in order.
    blitz_colls = ([c for _, _, c in coll_ranges] if reader == 'blitz_corner' else None)

    def butler_for(day_obs):
        """The Butler whose collection covers `day_obs`, or None if none does."""
        if blitz_colls:
            if 'blitz' not in butlers:
                butlers['blitz'] = Butler(repo, collections=blitz_colls)
            return butlers['blitz']
        coll = collection_for_day_obs(coll_ranges, day_obs)
        if coll is None:
            return None
        if coll not in butlers:
            butlers[coll] = Butler(repo, collections=coll)
        return butlers[coll]

    camera = LsstCam.getCamera()
    has_rot = 'rotator_angle' in fam_visits.colnames
    has_alt = 'alt' in fam_visits.colnames

    # keep a lean, fixed column set — the raw aggregate has many extra scalar
    # columns (e.g. lstsq_cost) whose dtype varies across exposures (float vs
    # all-NaN object), which breaks vstack.  We only need the Zernikes +
    # per-corner positions + detector.
    keep = ['detector', f'zk_{coord}', f'zk_intrinsic_{coord}',
            f'thx_{coord}', f'thy_{coord}',
            f'thx_{coord}_intra', f'thx_{coord}_extra',
            f'thy_{coord}_intra', f'thy_{coord}_extra']
    # also carry CCS positions (for the Z4 CCS MIW component) and the intra/extra
    # centroids (for the per-corner CCD-height Z4) — used by run_wfs_dof_compare
    for extra in ['thx_CCS', 'thy_CCS', 'centroid_x_intra', 'centroid_y_intra',
                  'centroid_x_extra', 'centroid_y_extra', 'wfs_offset',
                  f'zk_avg_{coord}', 'rot_infocus_deg']:
        if extra not in keep:
            keep.append(extra)
    combine = [int(o) for o in combine_offsets] if combine_offsets else None
    fam_noll = _fam_noll(tables, args.dz_prefix)   # target Noll order for the zk remap
    zk_idx, out_noll = None, None                  # set from the first CWFS table's Noll
    donut_tabs, vrows, n_miss = [], [], 0
    n_no_coll = 0
    for v in fam_visits:
        d = int(v['day_obs']); fam_s = int(v['seq_num']); infocus = fam_s + seq_offset
        butler = butler_for(d)
        if butler is None:          # no reprocessing covers this night
            n_no_coll += 1; n_miss += 1; continue
        if reader == 'blitz_corner':                        # Danish 1.3 blitz unpaired
            tbl, meta = get_blitz_corner_zernikes(butler, d, infocus, coord,
                                                  dataset_type=dataset_type)
        elif reader == 'unpaired':                          # TARTS etc.: singular-position AOS table
            offs = combine if combine else [seq_offset]     # concat intra+extra to cover all corners
            parts, meta = [], None
            for off in offs:
                t, m = get_unpaired_zernikes(butler, d, fam_s + off, coord, defocused_only,
                                             dataset_type=dataset_type)
                if t is not None:
                    # filter to the lean `keep` set BEFORE vstack: the raw aggregate
                    # has scalar cols whose dtype varies across exposures (float vs
                    # all-NaN object), which would break the intra+extra vstack.
                    part = t[[c for c in keep if c in t.colnames]]
                    if combine is not None:         # only meaningful when merging intra+extra
                        part['wfs_offset'] = off     # -1 intra, 0 extra — tag before merge
                    parts.append(part); meta = meta or m
            tbl = (None if not parts else
                   parts[0] if len(parts) == 1 else
                   vstack(parts, metadata_conflicts='silent'))
        elif reader == 'aidonut_pairs':                     # AIDonut, per-detector zernikes only
            tbl, meta = get_aidonut_pairs(butler, d, infocus, coord, dataset_type)
        elif dataset_type == 'aggregateZernikesRaw':        # ai_donut: no joined AOS table
            tbl, meta = get_aidonut_zernikes(butler, d, infocus, coord)
        else:
            tbl, meta = get_aggregate_zernikes(butler, d, infocus, coord, camera)
        if tbl is None:
            n_miss += 1; continue
        if out_noll is None and meta.get('nollIndices') is not None:
            cwfs_noll = [int(x) for x in meta['nollIndices']]
            if fam_noll and set(fam_noll) <= set(cwfs_noll) and cwfs_noll != fam_noll:
                zk_idx = [cwfs_noll.index(j) for j in fam_noll]   # subset/reorder (e.g. 25->21)
                out_noll = fam_noll
                print(f'  remapping CWFS Noll (n={len(cwfs_noll)}) -> FAM Noll '
                      f'(n={len(fam_noll)}) {fam_noll}')
            else:
                out_noll = cwfs_noll
        tbl = tbl[[c for c in keep if c in tbl.colnames]]
        if zk_idx is not None:                     # align zk to the FAM Noll order
            for zc in (f'zk_{coord}', f'zk_intrinsic_{coord}', f'zk_avg_{coord}'):
                if zc in tbl.colnames:
                    tbl[zc] = np.asarray(tbl[zc], float)[:, zk_idx]
        rot = float(v['rotator_angle']) if has_rot else np.nan
        alt = float(v['alt']) if has_alt else np.nan
        tbl['day_obs'] = d; tbl['seq_num'] = infocus; tbl['fam_seq_num'] = fam_s
        tbl['rotator_angle'] = rot; tbl['alt'] = alt
        donut_tabs.append(tbl)
        vrows.append(dict(day_obs=d, seq_num=infocus, fam_seq_num=fam_s,
                          rotator_angle=rot, alt=alt, band=meta.get('band', ''),
                          n_donuts=len(tbl)))
    if not donut_tabs:
        raise RuntimeError('No in-focus cwfs aggregate tables found for any '
                           'FAM visit (FAM_seq+1).')
    noll = out_noll
    donuts = vstack(donut_tabs, metadata_conflicts='silent')
    donuts.meta['nollIndices'] = noll          # Zernike order of zk_<coord>
    out.mkdir(parents=True, exist_ok=True)
    donuts.write(str(out / 'donuts.parquet'), format='parquet', overwrite=True)
    vdf = pd.DataFrame(vrows)
    vdf['nollIndices'] = [list(noll) if noll else None] * len(vdf)
    vdf.to_parquet(out / 'visits.parquet')
    print(f'  {len(vrows)} in-focus exposures, {len(donuts)} WFS donuts '
          f'({n_miss} FAM visits had no in-focus cwfs table, of which '
          f'{n_no_coll} fell outside every collection\'s day_obs range); wrote '
          f'donuts.parquet + visits.parquet under {out}')

    if not args.no_plot:
        _validation_plot(donuts, tables, out, coord, args.dz_prefix, noll)


def _to_deg(a):
    a = np.asarray(a, float)
    return np.rad2deg(a) if np.nanmax(np.abs(a)) < 0.1 else a


def _fam_radius_median(fam_donuts_path, coord, inner, outer):
    """Median FAM donut zk per (day_obs, seq_num) within the WFS radial shell
    [inner, outer]°.  Streams the (large) FAM donuts.parquet by row batch."""
    import pyarrow.parquet as pq
    from collections import defaultdict
    zkc, txc, tyc = f'zk_{coord}', f'thx_{coord}', f'thy_{coord}'
    pf = pq.ParquetFile(str(fam_donuts_path))
    acc = defaultdict(list)
    for batch in pf.iter_batches(columns=[zkc, txc, tyc, 'day_obs', 'seq_num'],
                                 batch_size=300000):
        bd = batch.to_pandas()
        r = np.hypot(_to_deg(bd[txc]), _to_deg(bd[tyc]))
        shell = (r >= inner) & (r <= outer)
        if not shell.any():
            continue
        sub = bd.loc[shell]
        zk = np.vstack(sub[zkc].values)
        dd = np.asarray(sub['day_obs']).astype(int)
        ss = np.asarray(sub['seq_num']).astype(int)
        for d, s in set(zip(dd.tolist(), ss.tolist())):
            acc[(d, s)].append(zk[(dd == d) & (ss == s)])
    return {k: np.nanmedian(np.vstack(v), axis=0) for k, v in acc.items()}


def _ordinal_page(pdf, x, pts, line, noll, names, suptitle, pts_lab, line_lab):
    import matplotlib.pyplot as plt
    ncols = 3; nrows = (len(noll) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 2.6 * nrows),
                             layout='constrained', squeeze=False)
    axes = axes.ravel()
    for p, j in enumerate(noll):
        ax = axes[p]
        ax.plot(x, pts[:, p], 'o', ms=3, color='steelblue', label=pts_lab)
        if line is not None:
            ax.plot(x, line[:, p], '-', lw=1.0, color='crimson', alpha=0.8,
                    label=line_lab)
        ax.axhline(0, color='k', lw=0.4, alpha=0.5); ax.grid(alpha=0.3)
        ax.set_title(f'Z{j} {names.get(j, "")}', fontsize=8); ax.tick_params(labelsize=7)
    for p in range(len(noll), len(axes)):
        axes[p].set_visible(False)
    axes[0].legend(fontsize=7, loc='best')
    fig.suptitle(suptitle, fontsize=13)
    pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)


def _scatter_fit_page(pdf, xby, yby, noll, names, suptitle, xlab, ylab):
    """Per-j scatter of y vs x + OLS fit; returns [(j, slope, offset, r, n)]."""
    import matplotlib.pyplot as plt
    ncols = 3; nrows = (len(noll) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.0 * nrows),
                             layout='constrained', squeeze=False)
    axes = axes.ravel(); rows = []
    for p, j in enumerate(noll):
        ax = axes[p]
        x = xby[:, p]; y = yby[:, p]
        m = np.isfinite(x) & np.isfinite(y)
        ttl = f'Z{j} {names.get(j, "")}'
        if int(m.sum()) > 2:
            ax.scatter(x[m], y[m], s=8, alpha=0.5, edgecolors='none')
            lo = float(np.nanmin([x[m].min(), y[m].min()]))
            hi = float(np.nanmax([x[m].max(), y[m].max()]))
            ax.plot([lo, hi], [lo, hi], 'k:', lw=0.8, alpha=0.6)      # unity
            sl, off = np.polyfit(x[m], y[m], 1)
            xf = np.array([x[m].min(), x[m].max()])
            ax.plot(xf, sl * xf + off, 'r-', lw=1.3, alpha=0.9)
            r = float(np.corrcoef(x[m], y[m])[0, 1])
            rows.append(dict(j=j, slope=sl, offset=off, r=r, n=int(m.sum())))
            ttl += f'\nslope={sl:+.2f} off={off:+.3f}μm r={r:+.2f}'
        ax.set_xlabel(xlab, fontsize=7); ax.set_ylabel(ylab, fontsize=7)
        ax.set_title(ttl, fontsize=7.5); ax.tick_params(labelsize=6); ax.grid(alpha=0.3)
    for p in range(len(noll), len(axes)):
        axes[p].set_visible(False)
    fig.suptitle(suptitle, fontsize=13)
    pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
    return rows


def _validation_plot(donuts, tables, out, coord, prefix, noll):
    """WFS↔FAM validation: (0) WFS mean vs FAM k=1 vs ordinal; (A) scatter +
    linear fit of the same; (B) WFS median vs FAM-donut median *at the WFS
    radius* (the apples-to-apples comparison incl. the measured intrinsic +
    k=1..6 field structure) — vs ordinal and as a scatter + fit.

    ``tables`` is the directory holding the phase-1 fits/donuts.parquet; ``out``
    is where the PDF is written."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.backends.backend_pdf import PdfPages
    try:
        from lsst.ts.intrinsic.wavefront.common.zernike_names import NOLL_NAMES
    except Exception:
        NOLL_NAMES = {}
    zk = np.array(donuts[f'zk_{coord}'], dtype=float)      # (n_donuts, n_zern)
    if not noll:
        noll = list(range(4, 4 + zk.shape[1]))
    fam_s = np.asarray(donuts['fam_seq_num']).astype(int)
    dobs = np.asarray(donuts['day_obs']).astype(int)
    keys = sorted(set(zip(dobs.tolist(), fam_s.tolist())))
    x = np.arange(len(keys))
    wfs_mean = np.full((len(keys), len(noll)), np.nan)
    wfs_med = np.full((len(keys), len(noll)), np.nan)
    for i, (d, s) in enumerate(keys):
        m = (dobs == d) & (fam_s == s)
        wfs_mean[i] = np.nanmean(zk[m], axis=0)
        wfs_med[i] = np.nanmedian(zk[m], axis=0)

    # FAM k=1 (field-mean) per image from fits.parquet
    fam_k1 = np.full((len(keys), len(noll)), np.nan)
    fp = tables / 'fits.parquet'
    if fp.exists():
        ft = pd.read_parquet(fp)
        d = {(int(r.day_obs), int(r.seq_num)): r for r in ft.itertuples()}
        for i, (dd, ss) in enumerate(keys):
            r = d.get((dd, ss))
            if r is not None:
                fam_k1[i] = [getattr(r, f'{prefix}_z{j}_c1', np.nan) for j in noll]

    # FAM-donut median at the WFS radius (the careful comparison)
    inner, outer = _wfs_shell()
    fam_rad = np.full((len(keys), len(noll)), np.nan)
    dp = tables / 'donuts.parquet'
    if dp.exists():
        print(f'  computing FAM median in WFS shell [{inner:.4f}, {outer}]° ...')
        med = _fam_radius_median(dp, coord, inner, outer)
        for i, k in enumerate(keys):
            if k in med:
                fam_rad[i] = med[k][:len(noll)]

    with PdfPages(str(out / 'wfs_mktable_validation.pdf')) as pdf:
        _ordinal_page(pdf, x, wfs_mean, fam_k1, noll, NOLL_NAMES,
                      'WFS mean Zernike vs ordinal image  (FAM k=1 overlaid)',
                      'WFS mean', 'FAM k=1')
        rA = _scatter_fit_page(pdf, fam_k1, wfs_mean, noll, NOLL_NAMES,
                               'WFS mean vs FAM k=1  (unity dotted, OLS red)',
                               'FAM k=1 [μm]', 'WFS mean [μm]')
        _ordinal_page(pdf, x, wfs_med, fam_rad, noll, NOLL_NAMES,
                      f'WFS median vs FAM-donut median at WFS radius '
                      f'[{inner:.3f}-{outer}°] vs ordinal',
                      'WFS median', 'FAM @WFS-r')
        rB = _scatter_fit_page(pdf, fam_rad, wfs_med, noll, NOLL_NAMES,
                               f'WFS median vs FAM median @WFS radius '
                               f'[{inner:.3f}-{outer}°]  (unity dotted, OLS red)',
                               'FAM @WFS-r median [μm]', 'WFS median [μm]')
    print('  wrote wfs/wfs_mktable_validation.pdf')
    print('  offsets (WFS = slope·FAM + offset):')
    for tag, rr in (('vs k=1', rA), ('vs FAM@WFS-r', rB)):
        s = '  '.join(f'Z{d["j"]}:{d["offset"]:+.3f}' for d in rr if abs(d['offset']) > 0.02)
        print(f'    {tag}: {s or "(all |offset|<0.02)"}')


def _wfs_shell():
    """(inner, outer)° radial shell of the corner WFS — extra-focal SW0 inner
    corner from cameraGeom (RSP), out to the AOS-online 1.725° limit."""
    try:
        from lsst.obs.lsst import LsstCam
        from lsst.ts.intrinsic.wavefront.ccd_height import wfs_field_radius_range
        inner, _ = wfs_field_radius_range(LsstCam.getCamera())
    except Exception:
        inner = 1.5178
    return float(inner), 1.725


if __name__ == '__main__':
    main()
