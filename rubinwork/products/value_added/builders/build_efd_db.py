#!/usr/bin/env python3
"""Build the value-added telemetry database, one night and one group at a time.

Fetches the slow Engineering Facility Database (EFD) quantities and the value-added
quantities derived from them into the value-added database (the ``value_added`` product's
``v1/live`` build), so that later analysis never re-pays the EFD cost. Consolidated Database (ConsDB) columns are **not**
copied — ConsDB is fast and is read live via `efd_db.join_consdb`.

Usage
-----
One night, every group (do this first, before any backfill)::

    python -m rubinwork.products.value_added.builders.build_efd_db --day-obs 20251102 --groups all

A range, resuming an interrupted run::

    python -m rubinwork.products.value_added.builders.build_efd_db --day-obs 20250415-20260913 --groups all --resume

Add a newly-defined group over nights already built, touching nothing else::

    python -m rubinwork.products.value_added.builders.build_efd_db --day-obs 20250415-20260913 --groups turbulence

Groups
------
``trim``
    Accumulated Active Optics System (AOS) offset, ``MTAOS.logevent_degreeOfFreedom``,
    as-of each visit's ``obs_start``. 50 degrees of freedom (DOF), µm and deg.
``lut``
    Hexapod look-up-table (LUT) baseline, ``MTHexapod.logevent_compensationOffset``,
    salIndex 1 (camera) and 2 (M2). 10 values, µm and deg.
``tweak``
    Value-added: ``Tweak_i = Trim_i - Trim_(i-1)``, exactly 0.0 where the loop applied no
    new correction. Requires ``trim`` in the same pass.
``gradients``
    Value-added: M1M3 bulk thermal gradients [°C/m] from the raw thermocouples, one night
    at a time — a multi-night thermocouple query times out.
``camera``
    Camera-body temperatures [°C], ``lsst.MTCamera.utiltrunk_body``, which is in the
    camera's own InfluxDB database and in no ConsDB table.
``turbulence``
    3D sonic anemometers on ``ESS.airTurbulence`` at salIndex 123–126, the TMA top-ring
    quadrants, as a ±15 s mean about ``obs_start``. Superseded by ``sonic``.
``wind_derived``
    Value-added: ``into_wind_deg = wrap180(wind_dir - azimuth)`` [deg], 0 deg being into
    the wind. Its two ConsDB inputs are stored alongside it, because the wrap convention
    is easy to get wrong.
``hexhist``
    Value-added: hexapod motion history within the night — cumulative and trailing-30-min
    ``|delta dz|`` [µm] and the commanded-move count. Requires ``lut`` and ``trim``.
``twilight``
    Value-added: minutes after evening twilight at 0 deg and at -18 deg solar altitude, and
    the solar altitude at the exposure [deg]. Needs no query of its own — it is a function of
    ``day_obs`` and the exposure time — but is stored so consumers do not each re-solve it.
``sonic``
    3D sonic anemometers on ``ESS.airTurbulence`` at salIndex 110 and 123–126, over the
    exposure itself (``obs_start`` to ``obs_end``): per-axis mean and RMS wind velocity
    [m/s], mean speed magnitude [m/s], sonic temperature [°C]. 110 and 123–126 are also in
    the ConsDB transformed EFD, which agreed to 0.0000 m/s median on two test nights; this
    group keeps the full span and the RMS, which ConsDB does not form.
``psf_shape``
    Value-added from ConsDB per-CCD PSF moments, rotated to the RubinTV Az/El frame: the
    mean and 10/25/50/75/90% points of ``|e|``, ``e1``, ``e2`` over CCDs, and raw
    two-point functions of ``e1e1``, ``e1e2``, ``e2e2`` at 2 and 6 CCD separations
    (`rubinwork.psf_shape`). Reads ConsDB only.
``psf_field``
    Value-added from ConsDB per-CCD PSF moments and higher moments: six-term fits over the
    field, in the Az/El frame, of ellipticity, anisotropy, size, coma, trefoil, e4 and
    kurtosis on 181 CCDs; FWHM percentiles; and the Times Square nightly report's Z1-Z6
    fits of |e| and FWHM (`rubinwork.psf_field`, ``value_added/docs/psf_field.md``).
    Reads ConsDB only.
``louvers``
    Dome louver opening over the exposure, ``MTDome.louvers`` ``positionActual0..33``
    [percent open]: louvers more than 50 percent open, the sum of positions / 100, and the
    names of the open louvers (A..N around the dome, rings 1 to 3).

``m1m3_support``
    M1M3 support over the exposure, from the raw (about 50 Hz) samples inside
    ``obs_start`` to ``obs_end``: mean and RMS of the IMS mirror position relative to the
    cell [um, arcsec], the balance forces and moments [N, N m] and the hardpoint forces and
    net forces and moments [N, N m]; the largest hardpoint |force| [N]; the
    ``detailedState`` at ``obs_start``; and the raise the visit is in (UTC time, minutes
    since, TMA elevation at it [deg]).
``pointing``
    Pointing-model error from the ``rubintv_metadata`` copy of RubinTV's sidecar metadata
    (no query): RubinTV's ``delta Ra``, ``delta Dec`` and unsigned ``delta Rot`` [arcsec],
    encoder-derived boresight minus plate-solved, and the same offset as an angle on the
    sky east and north, and cross-elevation and elevation [arcsec]. Empty for a night not
    yet pushed from the Summit; rerun with ``--groups pointing --refetch`` after a push.

Notes
-----
Nights are independent and each ``(day_obs, group)`` outcome is recorded in ``fetch_log``,
so an interrupted backfill resumes with ``--resume`` and a group that fails leaves NULLs
rather than aborting the night.

A quantity that post-dates the start of the range is NULL for the earlier nights, which is
expected rather than a failure; ``column_coverage`` records each column's true first and
last ``day_obs`` so a reader can tell that from a failed fetch.
"""
import argparse
import pathlib
import sys
import traceback

import numpy as np
import pandas as pd

_ROOT = pathlib.Path(__file__).resolve().parents[4]

from rubinwork.products.value_added import reader as efd_db
from rubinwork.products.value_added import write_manifest
import rubinwork.common.utils as common_utils
from rubinwork.common.ess_telemetry import get_m1m3_gradients_sync
from rubinwork.common.telemetry_clients import make_consdb_client, make_efd_client

DEFAULT_FIRST_DAY_OBS = 20250415
INSTRUMENT = 'lsstcam'


# ---------------------------------------------------------------------------
# Night list and the visit spine
# ---------------------------------------------------------------------------
def parse_day_obs(spec, cdb=None):
    """Expand a ``--day-obs`` specification into a sorted list of nights.

    Parameters
    ----------
    spec : `str`
        A single night (``20251102``), an inclusive range (``20250415-20260913``), or a
        comma list of either.
    cdb : `lsst.summit.utils.ConsDbClient`, optional
        Used to list the nights that actually have exposures within a range, so an
        18-month range does not iterate over empty nights.

    Returns
    -------
    days : `list` [`int`]
    """
    out = set()
    for part in str(spec).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            lo, hi = (int(x) for x in part.split('-', 1))
            if cdb is not None:
                out.update(nights_with_exposures(cdb, lo, hi))
            else:
                raise ValueError('a day_obs range needs a ConsDB client to expand')
        else:
            out.add(int(part))
    return sorted(out)


def nights_with_exposures(cdb, first_day_obs, last_day_obs):
    """Nights in ``[first, last]`` that have at least one LSSTCam exposure.

    Returns
    -------
    days : `list` [`int`]
    """
    q = (f'SELECT DISTINCT day_obs FROM cdb_{INSTRUMENT}.exposure '
         f'WHERE day_obs >= {int(first_day_obs)} AND day_obs <= {int(last_day_obs)} '
         f'ORDER BY day_obs')
    return [int(d) for d in cdb.query(q).to_pandas()['day_obs']]


def visit_spine(cdb, day_obs):
    """The identity block plus the inputs the fetchers need, for one night.

    Parameters
    ----------
    cdb : `lsst.summit.utils.ConsDbClient`
    day_obs : `int`

    Returns
    -------
    df : `pandas.DataFrame`
        One row per exposure: ``visit_id``, ``day_obs``, ``seq_num``, ``obs_start`` (TAI
        ISO-8601), ``mjd`` and ``mjd_end`` [days, TAI, exposure start and end],
        ``azimuth_deg`` and ``wind_dir_deg`` /
        ``wind_speed_ms`` [deg, m/s] from the ConsDB weather station, ``physical_filter``
        and ``img_type``. Ordered by ``seq_num``, which the Tweak and hexapod-history
        derivations rely on.

    Notes
    -----
    This ConsDB read is fast, and the EFD fetchers need ``obs_start`` for their as-of
    lookups regardless, so the spine is re-read per night rather than stored.
    """
    q = (f'SELECT exposure_id AS visit_id, day_obs, seq_num, obs_start, obs_start_mjd, '
         f'obs_end_mjd, azimuth, wind_dir, wind_speed, physical_filter, img_type '
         f'FROM cdb_{INSTRUMENT}.exposure WHERE day_obs = {int(day_obs)} '
         f'ORDER BY seq_num')
    df = cdb.query(q).to_pandas()
    if df.empty:
        return df
    df = df.rename(columns={'obs_start_mjd': 'mjd', 'obs_end_mjd': 'mjd_end',
                            'azimuth': 'azimuth_deg',
                            'wind_dir': 'wind_dir_deg', 'wind_speed': 'wind_speed_ms'})
    for c in ('mjd', 'mjd_end', 'azimuth_deg', 'wind_dir_deg', 'wind_speed_ms'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['obs_start'] = df['obs_start'].astype(str)
    # The dof_telemetry fetchers take an astropy-Table-like object keyed on day_obs/seq_num.
    df['visit_id'] = df['visit_id'].astype('int64')
    return df


class _FitTable:
    """Minimal astropy-Table-like view of the spine, for the `dof_telemetry` fetchers.

    They test membership with ``.colnames`` and index columns with ``[name]``, which a
    DataFrame does not provide identically, so this wraps one rather than converting to a
    real `astropy.table.Table`.
    """

    def __init__(self, df):
        self._df = df

    @property
    def colnames(self):
        return list(self._df.columns)

    def __getitem__(self, key):
        return self._df[key].to_numpy()

    def __len__(self):
        return len(self._df)


# ---------------------------------------------------------------------------
# Group fetchers.  Each takes (spine, ctx) and returns a DataFrame carrying the
# identity block plus its own columns, or None when the group has nothing for the night.
# ---------------------------------------------------------------------------
def fetch_trim(spine, ctx):
    """Trim (accumulated AOS offset) per visit, ``dof0..49`` [µm, deg].

    Also stashes the source event ids on `ctx` so `derive_tweak_group` can distinguish
    "the loop applied no correction" (0.0) from "unknown" (NaN).
    """
    from rubinwork.common.dof_telemetry import fetch_aggregated_dof_for_visits
    trim, info = fetch_aggregated_dof_for_visits(
        _FitTable(spine), efd_client=ctx['efd'], consdb_client=ctx['cdb'])
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    trim = np.asarray(trim, float)
    for i in range(efd_db.N_DOF):
        out[f'dof{i}'] = trim[:, i]
    ctx['trim'] = trim
    ctx['trim_event_ids'] = np.asarray(
        info.get('event_id', np.full(len(spine), np.nan)), float)
    return out


def fetch_lut(spine, ctx):
    """Hexapod LUT baseline per visit, ``lut_dof0..9`` [µm, deg].

    ``lut_dof0..4`` are the M2 hexapod (z, x, y, u, v) at salIndex 2 and ``lut_dof5..9``
    the camera hexapod at salIndex 1; z/x/y are µm and u/v are deg. The value is the
    compensation offset in each hexapod's demand, 0 while compensation is off
    (`rubinwork.common.dof_telemetry._lut_from_events`).
    """
    from rubinwork.common.dof_telemetry import fetch_hexapod_lut_for_visits
    lut, _info = fetch_hexapod_lut_for_visits(
        _FitTable(spine), efd_client=ctx['efd'], consdb_client=ctx['cdb'])
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    lut = np.asarray(lut, float)
    for i in range(efd_db.N_HEX_LUT):
        out[f'lut_dof{i}'] = lut[:, i]
    ctx['lut'] = lut
    return out


def fetch_dlut(spine, ctx):
    """Hexapod LUT minus the nominal LUT, ``dlut_dof0..9`` [µm, deg], and its inputs.

    Re-reads the same ``compensationOffset`` events as `fetch_lut` with their inputs
    (elevation, azimuth, rotation, temperature) and evaluates the nominal LUT of
    `rubinwork.common.hexapod_lut` there, with the visit's ConsDB ``physical_filter`` for
    the filter z offset. ΔLUT is zero wherever the nominal configuration was running, and
    NaN, with its inputs, for a hexapod whose applied LUT is not that event's value:
    compensation was off, so no LUT was applied to compare.
    """
    from rubinwork.common import hexapod_lut
    from rubinwork.common.dof_telemetry import fetch_hexapod_lut_for_visits
    lut, info = fetch_hexapod_lut_for_visits(
        _FitTable(spine), efd_client=ctx['efd'], consdb_client=ctx['cdb'],
        with_inputs=True)
    lut = np.asarray(lut, float)
    if 'lut' in ctx and not np.allclose(lut, ctx['lut'], equal_nan=True):
        raise RuntimeError('dlut: hexapod LUT differs from the lut group')
    applied = np.array(info['event_lut'], float)
    inp = dict(info['inputs'])
    for name, cols in (('m2', slice(0, 5)), ('camera', slice(5, 10))):
        not_applied = ~info['from_event'][name]
        applied[not_applied, cols] = np.nan
        for k in [k for k in inp if k.startswith(name + '_')]:
            inp[k] = np.where(not_applied, np.nan, inp[k])
    filt = spine['physical_filter'].fillna('').astype(str).to_numpy()
    dlut = hexapod_lut.delta_lut_dof(applied, inp, filt)
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    # One input set: the two events read the same mount and rotator and differ only by
    # the compensation update granularity. Temperature is not stored: the term is off.
    for k in ('elevation', 'azimuth', 'rotation'):
        cam, m2 = inp[f'camera_{k}'], inp[f'm2_{k}']
        out[f'lut_{k}_deg'] = np.where(np.isfinite(cam), cam, m2)
    out['lut_physical_filter'] = filt
    for i in range(efd_db.N_HEX_LUT):
        out[f'dlut_dof{i}'] = dlut[:, i]
    return out


def derive_tweak_group(spine, ctx):
    """Tweak per visit, ``tweak_dof0..49`` [µm, deg] — differenced from Trim.

    Requires ``trim`` earlier in the same pass; Trim is not re-read from the database,
    because the derivation also needs the per-visit source event ids, which are not stored.
    """
    from rubinwork.common.dof_telemetry import derive_tweak
    if 'trim' not in ctx:
        raise RuntimeError("group 'tweak' requires 'trim' in the same pass; "
                           "use --groups trim,tweak")
    tweak = derive_tweak(ctx['trim'], ctx['trim_event_ids'])
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    for i in range(efd_db.N_DOF):
        out[f'tweak_dof{i}'] = tweak[:, i]
    return out


def fetch_gradients(spine, ctx):
    """M1M3 bulk thermal gradients per visit [°C/m], one night only.

    Notes
    -----
    A multi-night thermocouple query times out, so this must be called per night. The
    column names are prefixed ``m1m3_`` and suffixed with their units here, while
    `common.ess_telemetry.GRAD_COLS` uses the bare ``x_gradient`` form.

    A night missing one of the four M1M3 cold-junction reference channels yields NaN in
    all four columns rather than failing the night; a missing `ThermocoupleAnalysis`
    means the wrong environment and does fail, since it would NaN out every night.
    """
    import rubinwork.common.ess_telemetry as ess
    if ess.ThermocoupleAnalysis is None:
        raise RuntimeError('lsst.ts.m1m3.utils.ThermocoupleAnalysis is unavailable; '
                           'the gradients group needs the AOS stack environment')
    data = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    data = get_m1m3_gradients_sync(ctx['efd'], data)
    ren = {f'{n}_gradient': f'm1m3_{n}_gradient_c_per_m'
           for n in ('x', 'y', 'z', 'radial')}
    return data.rename(columns=ren)


def fetch_camera_group(spine, ctx):
    """Camera-body temperatures per visit, ``cam_<field>`` [°C] plus ``cam_n_samp``.

    Notes
    -----
    Delegates to ``common.visit_telemetry.fetch_camera``, which builds its own EFD client
    **inside** the coroutine — aiohttp binds a session to the running event loop, so a
    client made outside cannot be used within it.
    """
    from rubinwork.common.visit_telemetry import fetch_camera
    keys = spine[['day_obs', 'seq_num', 'mjd']].copy()
    cam = fetch_camera(keys, verbose=False)
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].merge(
        cam, on=['day_obs', 'seq_num'], how='left')
    return out


def fetch_turbulence(spine, ctx):
    """3D sonic anemometer speeds and temperatures per visit, salIndex 123–126.

    Returns one column per (salIndex, field) averaged over a window around each visit, in
    m/s and °C, plus ``turb<idx>_n_samp``.

    Notes
    -----
    The ConsDB transformed EFD now carries these sensors too, from 2026-02-16; when this
    group was written it did not. The ``sonic`` group supersedes this one.

    The window is centred on ``obs_start`` in UTC. The spine's ``mjd`` is ConsDB
    ``obs_start_mjd``, which is TAI, and the raw EFD index is UTC
    (``aos/docs/telemetry.md`` section 7). Reading the TAI MJD as UTC and also passing
    ``convert_influx_index=True`` put the window 74 s late in builds up to
    ``snapshots/20261016``.

    Averaged over ``PAD_SEC['air_turbulence']`` = 15 s either side of each exposure, not
    the 0.2 s used for the ConsDB-transformed wind: the raw topic publishes at a measured
    5.00 s cadence, so a 0.2 s window lands a sample on only about 4% of exposures.
    """
    import asyncio
    from astropy.time import Time
    from rubinwork.common.telemetry_clients import PAD_SEC

    pad = PAD_SEC.get('air_turbulence', 15.0) / 86400.0
    fields = list(efd_db.TURB_FIELDS)
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    mjd = spine['mjd'].to_numpy(float).copy()
    finite = np.isfinite(mjd)
    mjd[finite] = Time(mjd[finite], format='mjd', scale='tai').utc.mjd

    async def _go():
        client = make_efd_client()
        t0 = Time(np.nanmin(mjd) - pad, format='mjd', scale='utc')
        t1 = Time(np.nanmax(mjd) + pad, format='mjd', scale='utc')
        # A failed query raises, so build_night logs the group as an error and --resume
        # retries it, rather than storing NaN as a successful fetch.
        try:
            df = await client.select_time_series(
                'lsst.sal.ESS.airTurbulence', ['salIndex'] + fields, t0, t1,
                convert_influx_index=False)
        finally:
            for holder in list(vars(client).values()):
                sess = getattr(holder, '_session', None)
                if sess is not None and not getattr(sess, 'closed', True):
                    await sess.close()
        if len(df):
            df = df.copy()
            df['mjd'] = Time(df.index).utc.mjd
        return df

    df = asyncio.run(_go())
    for idx in efd_db.TURB_SALINDEX:
        sub = (df[pd.to_numeric(df['salIndex'], errors='coerce') == idx]
               if len(df) and 'salIndex' in df else pd.DataFrame())
        nsamp, cols = [], {suffix: [] for suffix, _u in efd_db.TURB_FIELDS.values()}
        for m in mjd:
            sl = (sub[(sub.mjd >= m - pad) & (sub.mjd <= m + pad)]
                  if len(sub) and np.isfinite(m) else pd.DataFrame())
            nsamp.append(len(sl))
            for field, (suffix, _u) in efd_db.TURB_FIELDS.items():
                if not len(sl) or field not in sl:
                    cols[suffix].append(np.nan)
                    continue
                x = pd.to_numeric(sl[field], errors='coerce').to_numpy(float)
                good = np.isfinite(x)
                cols[suffix].append(float(np.mean(x[good])) if good.any() else np.nan)
        for suffix, vals in cols.items():
            out[f'turb{idx}_{suffix}'] = vals
        out[f'turb{idx}_n_samp'] = nsamp
    return out


def _close_efd_sessions(client):
    """Close the aiohttp sessions an EFD client holds; it has no close() of its own."""
    async def _close():
        for holder in list(vars(client).values()):
            sess = getattr(holder, '_session', None)
            if sess is not None and not getattr(sess, 'closed', True):
                await sess.close()
    return _close()


def sonic_window_stats(sub, t0, t1):
    """Wind statistics of one sensor's 5 s ``airTurbulence`` samples over a window.

    Parameters
    ----------
    sub : `pandas.DataFrame`
        One salIndex's samples, with ``mjd`` [days, UTC] and the raw fields.
    t0, t1 : `float`
        Window start and end [MJD, UTC].

    Returns
    -------
    out : `dict` [`str`, `float`]
        Keyed by the `efd_db.SONIC_STATS` suffixes.

    Notes
    -----
    Each sample is a 5 s mean (``speed<a>``) with its own standard deviation
    (``speedStdDev<a>``). The RMS about the window mean combines both:
    ``sqrt(mean(sigma^2) + var(means))``. That is the full variance of the velocity over
    the window when every sample covers the same length of time.

    A sample counts when its time stamp is within the window. A window shorter than the
    5 s cadence (a short exposure) can therefore hold no sample, and then the nearest one
    within 5 s of the window centre is used instead.
    """
    out = {k: np.nan for k in efd_db.SONIC_STATS}
    out['n_samp'] = 0
    if not len(sub) or not (np.isfinite(t0) and np.isfinite(t1)):
        return out
    m = sub['mjd'].to_numpy()
    sel = (m >= t0) & (m <= t1)
    if not sel.any():
        mid = 0.5 * (t0 + t1)
        j = int(np.argmin(np.abs(m - mid)))
        if abs(m[j] - mid) * 86400.0 > 5.0:
            return out
        sel = np.zeros(len(m), bool)
        sel[j] = True
    sl = sub[sel]
    out['n_samp'] = int(sel.sum())

    def col(name):
        return pd.to_numeric(sl[name], errors='coerce').to_numpy(float) \
            if name in sl else np.full(len(sl), np.nan)

    for a in range(3):
        mu, sd = col(f'speed{a}'), col(f'speedStdDev{a}')
        if np.isfinite(mu).any():
            out[f'mean_{a}_ms'] = float(np.nanmean(mu))
            var = np.nanvar(mu) + (np.nanmean(sd ** 2) if np.isfinite(sd).any() else 0.0)
            out[f'rms_{a}_ms'] = float(np.sqrt(var))
    for field, key in (('speedMagnitude', 'mag_mean_ms'),
                       ('sonicTemperature', 'sonic_temp_c')):
        v = col(field)
        if np.isfinite(v).any():
            out[key] = float(np.nanmean(v))
    return out


def fetch_sonic(spine, ctx):
    """Sonic-anemometer wind per visit over the exposure itself, salIndex 110 and 123-126.

    Returns ``sonic<idx>_<stat>`` for every `efd_db.SONIC_SALINDEX` and
    `efd_db.SONIC_STATS`: per-axis mean and RMS wind velocity [m/s], mean speed magnitude
    [m/s], sonic temperature [deg C] and the sample count.

    Notes
    -----
    The window is ``obs_start`` to ``obs_end`` converted from TAI to UTC, the time base
    of the raw EFD index. The ``turbulence`` group's ±15 s mean is kept alongside for
    continuity; this group is the one to use for wind during the exposure.
    """
    import asyncio
    from astropy.time import Time

    fields = (['salIndex'] + [f'speed{a}' for a in range(3)]
              + [f'speedStdDev{a}' for a in range(3)]
              + ['speedMagnitude', 'sonicTemperature'])
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    t0 = spine['mjd'].to_numpy(float).copy()
    t1 = spine['mjd_end'].to_numpy(float).copy()
    for t in (t0, t1):
        f = np.isfinite(t)
        t[f] = Time(t[f], format='mjd', scale='tai').utc.mjd
    pad = 10.0 / 86400.0

    async def _go():
        client = make_efd_client()
        try:
            df = await client.select_time_series(
                'lsst.sal.ESS.airTurbulence', fields,
                Time(np.nanmin(t0) - pad, format='mjd', scale='utc'),
                Time(np.nanmax(t1) + pad, format='mjd', scale='utc'),
                convert_influx_index=False)
        finally:
            await _close_efd_sessions(client)
        if len(df):
            df = df.copy()
            df['mjd'] = Time(df.index).utc.mjd
        return df

    df = asyncio.run(_go())
    sal = pd.to_numeric(df['salIndex'], errors='coerce') if len(df) else None
    for idx in efd_db.SONIC_SALINDEX:
        sub = df[sal == idx].sort_values('mjd') if len(df) else pd.DataFrame()
        rows = [sonic_window_stats(sub, a, b) for a, b in zip(t0, t1)]
        for k in efd_db.SONIC_STATS:
            out[f'sonic{idx}_{k}'] = [r[k] for r in rows]
    return out


def louver_window_stats(pos, m, t0, t1, max_gap_s=60.0):
    """Louver opening over one window from the ``MTDome.louvers`` samples.

    Parameters
    ----------
    pos : `numpy.ndarray`
        Shape ``(n_samp, 34)``, louver positions [percent open], telemetry order.
    m : `numpy.ndarray`
        Sample times [MJD, UTC], sorted.
    t0, t1 : `float`
        Window start and end [MJD, UTC].
    max_gap_s : `float`, optional
        With no sample inside the window, the last sample before it is used if it is
        within this many seconds of ``t0``.

    Returns
    -------
    out : `dict`
        ``louvers_n_open``, ``louvers_open_sum``, ``louvers_open_names``,
        ``louvers_n_samp``.

    Notes
    -----
    The telemetry arrives about every 1.5 s and the louvers take 30 s to travel fully, so a
    louver moving during the exposure gives a fractional ``louvers_n_open``.
    """
    out = {'louvers_n_open': np.nan, 'louvers_open_sum': np.nan,
           'louvers_open_names': None, 'louvers_n_samp': 0}
    if not len(m) or not (np.isfinite(t0) and np.isfinite(t1)):
        return out
    sel = (m >= t0) & (m <= t1)
    if not sel.any():
        j = int(np.searchsorted(m, t0, side='right')) - 1
        if j < 0 or (t0 - m[j]) * 86400.0 > max_gap_s:
            return out
        sel = np.zeros(len(m), bool)
        sel[j] = True
    p = pos[sel]
    ok = np.isfinite(p).all(axis=1)
    if not ok.any():
        return out
    p = p[ok]
    opened = p > efd_db.LOUVER_OPEN_PCT
    out['louvers_n_open'] = float(opened.sum(axis=1).mean())
    out['louvers_open_sum'] = float((p.sum(axis=1) / 100.0).mean())
    mid = opened[len(p) // 2]
    out['louvers_open_names'] = ','.join(n for n, o in zip(efd_db.LOUVER_NAMES, mid) if o)
    out['louvers_n_samp'] = int(len(p))
    return out


def fetch_louvers(spine, ctx):
    """Dome louver opening per visit over the exposure, ``MTDome.louvers``.

    Returns ``louvers_n_open`` (louvers more than `efd_db.LOUVER_OPEN_PCT` open),
    ``louvers_open_sum`` (sum of positions / 100, the equivalent number of fully open
    louvers), ``louvers_open_names`` and the sample count. Positions are
    ``positionActual0..33`` [percent open], named by `efd_db.LOUVER_NAMES`.

    Notes
    -----
    The window is ``obs_start`` to ``obs_end`` converted from TAI to UTC. NULL where the
    dome CSC published nothing within 60 s before the exposure.
    """
    import asyncio
    from astropy.time import Time

    n = len(efd_db.LOUVER_NAMES)
    fields = [f'positionActual{i}' for i in range(n)]
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    t0 = spine['mjd'].to_numpy(float).copy()
    t1 = spine['mjd_end'].to_numpy(float).copy()
    for t in (t0, t1):
        f = np.isfinite(t)
        t[f] = Time(t[f], format='mjd', scale='tai').utc.mjd
    pad = 120.0 / 86400.0

    async def _go():
        client = make_efd_client()
        try:
            df = await client.select_time_series(
                'lsst.sal.MTDome.louvers', fields,
                Time(np.nanmin(t0) - pad, format='mjd', scale='utc'),
                Time(np.nanmax(t1) + pad, format='mjd', scale='utc'),
                convert_influx_index=False)
        finally:
            await _close_efd_sessions(client)
        if len(df):
            df = df.copy()
            df['mjd'] = Time(df.index).utc.mjd
            df = df.sort_values('mjd')
        return df

    df = asyncio.run(_go())
    if len(df):
        pos = df[fields].apply(pd.to_numeric, errors='coerce').to_numpy(float)
        m = df['mjd'].to_numpy(float)
    else:
        pos, m = np.empty((0, n)), np.empty(0)
    rows = [louver_window_stats(pos, m, a, b) for a, b in zip(t0, t1)]
    for k in ('louvers_n_open', 'louvers_open_sum', 'louvers_open_names',
              'louvers_n_samp'):
        out[k] = [r[k] for r in rows]
    return out


def _influx_utc(mjd_utc):
    """RFC 3339 UTC time strings for InfluxQL, from MJD [days, UTC]."""
    from astropy.time import Time
    return [s + 'Z' for s in Time(np.asarray(mjd_utc, float), format='mjd', scale='utc').isot]


async def _influx_statements(client, statements, per_request=50, concurrency=4, retries=3):
    """Run InfluxQL statements in multi-statement requests, keeping their order.

    Returns
    -------
    results : `list` [`pandas.DataFrame` or `None`]
        One per statement; `None` when the statement found no points.
    """
    import asyncio
    sem = asyncio.Semaphore(concurrency)
    out = [None] * len(statements)

    async def one(i0):
        batch = statements[i0:i0 + per_request]
        for attempt in range(retries):
            try:
                async with sem:
                    r = await client.influx_client.query('; '.join(batch))
                break
            except Exception:
                if attempt == retries - 1:
                    raise
                await asyncio.sleep(5.0 * (attempt + 1))
        if not isinstance(r, list):
            r = [r]
        if len(r) != len(batch):
            raise RuntimeError(f'{len(batch)} statements returned {len(r)} results')
        for k, res in enumerate(r):
            if isinstance(res, dict) and res:
                out[i0 + k] = next(iter(res.values()))
            elif isinstance(res, pd.DataFrame) and len(res):
                out[i0 + k] = res

    await asyncio.gather(*(one(i) for i in range(0, len(statements), per_request)))
    return out


def m1m3_raise_table(states):
    """Raise time for each ``detailedState`` event, or NaT outside a raised session.

    Parameters
    ----------
    states : `pandas.Series`
        ``detailedState`` [int] indexed by UTC event time, sorted.

    Returns
    -------
    raise_time : `pandas.Series`
        Same index. The time of the RAISING to ACTIVE (6 to 7) or RAISINGENGINEERING to
        ACTIVEENGINEERING (10 to 11) event that opened the session, carried through later
        7 <-> 11 changes; NaT for any other state, or when the opening raise precedes the
        events given.
    """
    out, cur, prev = [], pd.NaT, None
    for t, s in states.items():
        if s in (7, 11) and prev in (6, 10):
            cur = t
        elif not (s in (7, 11) and prev in (7, 11)):
            cur = pd.NaT
        out.append(cur)
        prev = s
    return pd.Series(out, index=states.index, dtype='datetime64[ns, UTC]')


def fetch_m1m3_support(spine, ctx):
    """M1M3 support telemetry per visit, from the samples inside the exposure only.

    Returns the mean and standard deviation (``_rms``) over ``obs_start`` to ``obs_end``
    of every `efd_db.M1M3_SUPPORT_FIELDS` field (IMS mirror position [um, arcsec], balance
    forces and moments [N, N m], hardpoint forces and net forces and moments [N, N m]),
    sample counts, the largest hardpoint |force| [N], the ``detailedState`` at
    ``obs_start``, and the raise this visit falls in: its UTC time, minutes since it and
    the TMA elevation at it [deg].

    Notes
    -----
    The statistics are computed by InfluxDB on the raw samples (about 50 Hz) whose time
    stamps lie in the window, ConsDB ``obs_start``/``obs_end`` converted from TAI to UTC.
    InfluxQL ``stddev`` is the sample standard deviation (n - 1); over the ~1500 samples of
    a 30 s exposure the difference from the population RMS is negligible. Raise columns
    are NULL when the mirror is not raised at ``obs_start``, or when its raise was more than
    14 days before the night.
    """
    import asyncio
    from astropy.time import Time

    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    t0 = spine['mjd'].to_numpy(float).copy()
    t1 = spine['mjd_end'].to_numpy(float).copy()
    for t in (t0, t1):
        f = np.isfinite(t)
        t[f] = Time(t[f], format='mjd', scale='tai').utc.mjd
    ok = np.flatnonzero(np.isfinite(t0) & np.isfinite(t1) & (t1 >= t0))
    a, b = _influx_utc(t0[ok]), _influx_utc(t1[ok])

    statements, keys = [], []
    for topic, (short, _src, fields) in efd_db.M1M3_SUPPORT_FIELDS.items():
        sel = [f'mean("{f}") AS "{f}__mean", stddev("{f}") AS "{f}__rms"'
               for f, *_ in fields]
        sel.append(f'count("{fields[0][0]}") AS "n"')
        if short == 'hp':
            sel += [f'max("measuredForce{i}") AS "hpmax{i}", min("measuredForce{i}") AS "hpmin{i}"'
                    for i in range(6)]
        sel = ', '.join(sel)
        for j, (s0, s1) in enumerate(zip(a, b)):
            statements.append(f'SELECT {sel} FROM "efd"."autogen"."{topic}" '
                              f"WHERE time >= '{s0}' AND time <= '{s1}'")
            keys.append((topic, ok[j]))

    night0 = Time(np.nanmin(t0) - 14.0, format='mjd', scale='utc')
    night1 = Time(np.nanmax(t1), format='mjd', scale='utc')

    async def _go():
        client = make_efd_client()
        try:
            res = await _influx_statements(client, statements)
            st = await client.select_time_series(
                'lsst.sal.MTM1M3.logevent_detailedState', ['detailedState'],
                night0, night1, convert_influx_index=False)
            st = st['detailedState'].astype(int).sort_index() if len(st) else pd.Series(dtype=int)
            rt = m1m3_raise_table(st) if len(st) else pd.Series(dtype='datetime64[ns, UTC]')
            raises = pd.DatetimeIndex(rt.dropna().unique())
            el = []
            if len(raises):
                el = await _influx_statements(client, [
                    'SELECT mean("actualPosition") AS "el" FROM "efd"."autogen".'
                    f'"lsst.sal.MTMount.elevation" WHERE time >= '
                    f"'{(r - pd.Timedelta('10s')).strftime('%Y-%m-%dT%H:%M:%S.%fZ')}' AND time <= "
                    f"'{(r + pd.Timedelta('10s')).strftime('%Y-%m-%dT%H:%M:%S.%fZ')}'"
                    for r in raises])
        finally:
            await _close_efd_sessions(client)
        return res, st, rt, dict(zip(raises, [float(e['el'].iloc[0]) if e is not None else np.nan
                                              for e in el]))

    res, st, rt, el_at = asyncio.run(_go())

    cols = {c[0]: np.full(len(out), np.nan) for c in efd_db.group_columns('m1m3_support')}
    for (topic, i), r in zip(keys, res):
        short, _src, fields = efd_db.M1M3_SUPPORT_FIELDS[topic]
        if r is None:
            cols[f'm1m3_{short}_n_samp'][i] = 0
            continue
        row = pd.to_numeric(r.iloc[0], errors='coerce')     # None (no stddev at n = 1) -> NaN
        for f, stem, scale, _u in fields:
            cols[stem][i] = row.get(f'{f}__mean', np.nan) * scale
            cols[f'{stem}_rms'][i] = row.get(f'{f}__rms', np.nan) * scale
        cols[f'm1m3_{short}_n_samp'][i] = row.get('n', 0)
        if short == 'hp':
            ext = [abs(row.get(f'hp{m}{k}', np.nan)) for k in range(6) for m in ('max', 'min')]
            cols['m1m3_hp_absmax_force'][i] = np.nanmax(ext) if np.isfinite(ext).any() else np.nan

    raise_utc = [None] * len(out)
    if len(st):
        tv = pd.to_datetime(pd.Series(t0), unit='D', origin=pd.Timestamp('1858-11-17'),
                            utc=True)
        k = st.index.searchsorted(tv, side='right') - 1
        for i, kk in enumerate(k):
            if kk < 0 or pd.isna(tv[i]):
                continue
            cols['m1m3_detailed_state'][i] = st.iloc[kk]
            r0 = rt.iloc[kk]
            if pd.notna(r0):
                raise_utc[i] = r0.strftime('%Y-%m-%dT%H:%M:%S.%f')
                cols['m1m3_min_since_raise'][i] = (tv[i] - r0).total_seconds() / 60.0
                cols['m1m3_raise_el_deg'][i] = el_at.get(r0, np.nan)
    del cols['m1m3_raise_utc']
    for c, v in cols.items():
        out[c] = v
    for c in ('m1m3_ims_n_samp', 'm1m3_bal_n_samp', 'm1m3_hp_n_samp', 'm1m3_detailed_state'):
        out[c] = out[c].round().astype('Int64')
    out['m1m3_raise_utc'] = raise_utc
    return out


def fetch_psf_shape(spine, ctx):
    """Per-visit PSF ellipticity statistics from the ConsDB per-CCD moments, Az/El frame.

    See `rubinwork.psf_shape` for the frame and `rubinwork.psf_shape.visit_summary` for
    the statistics. Visits with no per-CCD moments are returned with NaN.
    """
    from rubinwork import psf_shape

    cdb = ctx['cdb']
    day = int(spine['day_obs'].iloc[0])
    q = (f'SELECT c.visit_id, c.detector, q.psf_ixx, q.psf_iyy, q.psf_ixy '
         f'FROM cdb_{INSTRUMENT}.ccdvisit1 c '
         f'JOIN cdb_{INSTRUMENT}.ccdvisit1_quicklook q ON q.ccdvisit_id = c.ccdvisit_id '
         f'JOIN cdb_{INSTRUMENT}.visit1 v ON v.visit_id = c.visit_id '
         f'WHERE v.day_obs = {day}')
    ccd = cdb.query(q).to_pandas()
    rot = cdb.query(
        f'SELECT q.visit_id, q.physical_rotator_angle '
        f'FROM cdb_{INSTRUMENT}.visit1_quicklook q '
        f'JOIN cdb_{INSTRUMENT}.visit1 v ON v.visit_id = q.visit_id '
        f'WHERE v.day_obs = {day}').to_pandas()
    rot = dict(zip(rot['visit_id'].astype('int64'),
                   pd.to_numeric(rot['physical_rotator_angle'], errors='coerce')))
    if 'pos' not in ctx:
        ctx['pos'] = psf_shape.detector_field_angles()
    pos = ctx['pos']
    for c in ('psf_ixx', 'psf_iyy', 'psf_ixy'):
        ccd[c] = pd.to_numeric(ccd[c], errors='coerce')
    ccd = ccd[ccd['detector'].astype(int).isin(pos.keys())]
    ccd['visit_id'] = ccd['visit_id'].astype('int64')
    rows = []
    for vid, g in ccd.groupby('visit_id'):
        r = rot.get(vid, np.nan)
        if not np.isfinite(r):
            continue
        e1, e2 = psf_shape.moments_to_azel(g['psf_ixx'].to_numpy(), g['psf_iyy'].to_numpy(),
                                           g['psf_ixy'].to_numpy(), r)
        xy = np.array([pos[int(d)] for d in g['detector']])
        s = psf_shape.visit_summary(e1, e2, xy[:, 0], xy[:, 1])
        row = {'visit_id': vid, 'psf_n_ccd': s['n_ccd'], 'psf_rot_deg': r}
        for qn in ('e', 'e1', 'e2'):
            for st in ('mean', 'p10', 'p25', 'p50', 'p75', 'p90'):
                row[f'psf_{qn}_azel_{st}'] = s[f'{qn}_{st}']
        for k in psf_shape.XI_SCALES_CCD:
            for c in ('e1e1', 'e1e2', 'e2e2'):
                row[f'psf_xi_{c}_r{k}'] = s[f'xi_{c}_r{k}']
            row[f'psf_xi_npair_r{k}'] = s[f'xi_npair_r{k}']
        rows.append(row)
    res = pd.DataFrame(rows)
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']]
    if res.empty:
        return None
    return out.merge(res, on='visit_id', how='left')


def fetch_psf_field(spine, ctx):
    """Per-visit low-order field fits of the ConsDB per-CCD PSF quantities, Az/El frame.

    Ellipticity, anisotropy, size, coma, trefoil, fourth-order ellipticity and kurtosis
    fit over 181 CCDs, FWHM percentiles, and the nightly report notebook's two Z1-Z6 fits
    (`rubinwork.psf_field`; definitions in ``value_added/docs/psf_field.md``). Visits with
    no per-CCD moments are returned with NaN. Reads ConsDB only.
    """
    from rubinwork import psf_field

    cdb = ctx['cdb']
    day = int(spine['day_obs'].iloc[0])
    cols = ('psf_ixx', 'psf_iyy', 'psf_ixy', 'psf_sigma', 'psf_coma_1', 'psf_coma_2',
            'psf_trefoil_1', 'psf_trefoil_2', 'psf_e4_1', 'psf_e4_2', 'psf_kurtosis')
    q = (f'SELECT c.visit_id, c.detector, {", ".join("q." + c for c in cols)} '
         f'FROM cdb_{INSTRUMENT}.ccdvisit1 c '
         f'JOIN cdb_{INSTRUMENT}.ccdvisit1_quicklook q ON q.ccdvisit_id = c.ccdvisit_id '
         f'JOIN cdb_{INSTRUMENT}.visit1 v ON v.visit_id = c.visit_id '
         f'WHERE v.day_obs = {day}')
    ccd = cdb.query(q).to_pandas()
    rot = cdb.query(
        f'SELECT q.visit_id, q.physical_rotator_angle '
        f'FROM cdb_{INSTRUMENT}.visit1_quicklook q '
        f'JOIN cdb_{INSTRUMENT}.visit1 v ON v.visit_id = q.visit_id '
        f'WHERE v.day_obs = {day}').to_pandas()
    rot = dict(zip(rot['visit_id'].astype('int64'),
                   pd.to_numeric(rot['physical_rotator_angle'], errors='coerce')))
    if 'psf_geom' not in ctx:
        ctx['psf_geom'] = psf_field.camera_geometry()
    geom = ctx['psf_geom']
    for c in cols:
        ccd[c] = pd.to_numeric(ccd[c], errors='coerce')
    ccd['visit_id'] = ccd['visit_id'].astype('int64')
    rows = []
    for vid, g in ccd.groupby('visit_id'):
        r = rot.get(vid, np.nan)
        if not np.isfinite(r) or not np.isfinite(g['psf_ixx']).any():
            continue
        rows.append({'visit_id': vid, **psf_field.visit_metrics(g, float(r), geom)})
    res = pd.DataFrame(rows)
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']]
    if res.empty:
        return None
    return out.merge(res, on='visit_id', how='left')


def derive_wind(spine, ctx):
    """Into-the-wind angle per visit [deg], 0 deg being pointed into the wind.

    ``wind_dir`` from the ConsDB weather station is the direction the wind comes *from*,
    so ``into_wind_deg = wrap180(wind_dir_deg - azimuth_deg)``. Both inputs are stored
    alongside the result for provenance, since the wrap convention is easy to get wrong.
    """
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start',
                 'azimuth_deg', 'wind_dir_deg', 'wind_speed_ms']].copy()
    out['into_wind_deg'] = efd_db.wrap180(
        out['wind_dir_deg'].to_numpy(float) - out['azimuth_deg'].to_numpy(float))
    return out


ON_SKY_IMG_TYPES = ('science', 'acq', 'cwfs')
"""ConsDB ``img_type`` values `derive_hexhist` counts motion over."""


def derive_hexhist(spine, ctx):
    """Hexapod motion history within the night — a heating/hysteresis proxy.

    Returns
    -------
    df : `pandas.DataFrame`
        ``cum_hex_dz_um`` — cumulative ``|delta dz|`` [µm] since the night's first on-sky
        exposure; ``recent_hex_dz_um`` — the same over a trailing 30 minute window [µm];
        ``n_moves_night`` — count of moves so far in the night. NULL on calibration frames.

    Notes
    -----
    The physical camera-hexapod dz is LUT + Trim, neither alone, so this uses
    ``lut_dof5 + dof5`` [µm] and requires both groups in the same pass, or from
    ``--inputs-db``. Only on-sky exposures (`ON_SKY_IMG_TYPES`) are counted, and a step is
    the change between consecutive ones: a night's calibration frames, often taken with
    compensation off, would otherwise add the move to the compensated position (about
    1.9 mm) on some nights and not on others. A move is counted where that sum changes by
    more than ``1e-6`` µm.
    """
    if 'lut' not in ctx or 'trim' not in ctx:
        raise RuntimeError("group 'hexhist' requires 'lut' and 'trim' in the same pass; "
                           "use --groups trim,lut,hexhist")
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    out['cum_hex_dz_um'] = np.nan
    out['recent_hex_dz_um'] = np.nan
    out['n_moves_night'] = pd.array([pd.NA] * len(spine), dtype='Int64')
    sky = spine['img_type'].isin(ON_SKY_IMG_TYPES).to_numpy()
    if not sky.any():
        return out
    dz = (ctx['lut'][:, 5] + ctx['trim'][:, 5])[sky]     # camera hexapod dz, µm
    mjd = spine['mjd'].to_numpy(float)[sky]
    d = np.abs(np.diff(dz, prepend=dz[0]))      # first on-sky exposure: 0.0 by
    d = np.where(np.isfinite(d), d, 0.0)        # construction, not unknown
    out.loc[sky, 'cum_hex_dz_um'] = np.cumsum(d)
    out.loc[sky, 'n_moves_night'] = np.cumsum(d > 1e-6).astype('int64')
    win = 30.0 / (24.0 * 60.0)                          # 30 minutes, in days
    recent = np.full(len(dz), np.nan)
    for i, m in enumerate(mjd):
        if not np.isfinite(m):
            continue
        sel = np.isfinite(mjd) & (mjd <= m) & (mjd >= m - win)
        recent[i] = float(np.sum(d[sel]))
    out.loc[sky, 'recent_hex_dz_um'] = recent
    return out


def derive_twilight(spine, ctx):
    """Time of each exposure relative to the night's evening twilight.

    Returns
    -------
    df : `pandas.DataFrame`
        ``min_after_twilight`` — minutes after geometric sunset, the 0 deg solar altitude an
        observer times the start of the night against [min]; ``min_after_twilight_18deg`` — the
        same against astronomical twilight at -18 deg [min]; ``sun_alt_deg`` — the Sun's
        apparent altitude at the exposure start [deg].

    Notes
    -----
    Derived, not fetched: this is a function of `day_obs` and the exposure time alone, so it
    needs no EFD or ConsDB query beyond the spine already in hand. It is stored anyway because
    every consumer otherwise recomputes it, and because the window used to bracket the evening
    crossing is easy to get wrong — see `common.utils.evening_twilight_mjd`, which solves it.

    The twilight crossing is solved once per night and subtracted from each exposure, so every
    exposure on a night shares one reference epoch.

    The spine's ``mjd`` is TAI while the solar ephemeris is evaluated against UTC, so these
    columns carry the current 37 s TAI-minus-UTC offset. That is 0.6 per cent of a minute and
    these are reported in minutes, so it is left uncorrected — but do not read sub-minute
    meaning into them.
    """
    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    mjd = spine['mjd'].to_numpy(float)
    night = spine['day_obs'].to_numpy(int)
    for col, alt in (('min_after_twilight', 0.0), ('min_after_twilight_18deg', -18.0)):
        out[col] = (mjd - common_utils.evening_twilight_mjd(night, alt_deg=alt)) * 1440.0
    out['sun_alt_deg'] = common_utils.sun_altitude_deg(mjd)
    return out


def fetch_pointing(spine, ctx):
    """Pointing-model error per exposure, from the ``rubintv_metadata`` product.

    Returns
    -------
    df : `pandas.DataFrame` or `None`
        The ``pointing`` columns; `None` if the night is not in ``rubintv_metadata``.

    Notes
    -----
    RubinTV compares the raw WCS (encoder-derived boresight) with the plate-solved WCS:
    ``delta Ra`` is in arcsec of RA, without cos Dec. The sky-frame columns place the
    plate-solved position at (RA - delta Ra, Dec - delta Dec), transform both positions to
    altitude-azimuth at the exposure start (no refraction; only the difference is used)
    and difference them, so the frame convention comes from astropy, not from a
    hand-written parallactic-angle rotation.
    """
    import astropy.units as u
    from astropy.coordinates import AltAz, SkyCoord
    from astropy.time import Time
    from rubinwork.products import rubintv_metadata

    day = int(spine['day_obs'].iloc[0])
    if day not in set(rubintv_metadata.nights()):
        return None
    p = rubintv_metadata.pointing_offsets(day)
    p = p[np.isfinite(p.ra_deg) & np.isfinite(p.dec_deg)]
    df = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start', 'mjd']].merge(
        p, on=['day_obs', 'seq_num'], how='inner')
    df = df[np.isfinite(df.mjd)]
    if df.empty:
        return None
    ra, dec = df.ra_deg.to_numpy(), df.dec_deg.to_numpy()
    dra, ddec = df.delta_ra_arcsec.to_numpy(), df.delta_dec_arcsec.to_numpy()
    frame = AltAz(obstime=Time(df.mjd.to_numpy(), format='mjd', scale='tai'),
                  location=common_utils.rubin_site_location())
    raw = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).transform_to(frame)
    fit = SkyCoord(ra=(ra - dra / 3600.0) * u.deg,
                   dec=(dec - ddec / 3600.0) * u.deg).transform_to(frame)
    daz = (raw.az.deg - fit.az.deg + 180.0) % 360.0 - 180.0
    out = df[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    out['rtv_delta_ra_arcsec'] = dra
    out['rtv_delta_dec_arcsec'] = ddec
    out['rtv_delta_rot_arcsec'] = df.delta_rot_arcsec.to_numpy()
    out['pointing_dra_cosdec_arcsec'] = dra * np.cos(np.deg2rad(dec))
    out['pointing_dxel_arcsec'] = daz * np.cos(np.deg2rad(raw.alt.deg)) * 3600.0
    out['pointing_del_arcsec'] = (raw.alt.deg - fit.alt.deg) * 3600.0
    return out


def colloffset_window_stats(t_cmd, t_chg, t0, t1):
    """Per exposure: index of the last collOffset command at or before `t0`, its age, the
    commands in [`t0`, `t1`), and the same for the hexapod Trim changes.

    Times are MJD [days, UTC], `t_cmd` and `t_chg` sorted. Ages are seconds, NaN where
    nothing precedes `t0`.
    """
    i = np.searchsorted(t_cmd, t0, side='right') - 1
    age = np.where(i >= 0, (t0 - t_cmd[np.clip(i, 0, None)]) * 86400.0, np.nan) \
        if len(t_cmd) else np.full(len(t0), np.nan)
    n_cmd = (np.searchsorted(t_cmd, t1, side='left') - np.searchsorted(t_cmd, t0, side='left'))
    j = np.searchsorted(t_chg, t0, side='right') - 1
    age_chg = np.where(j >= 0, (t0 - t_chg[np.clip(j, 0, None)]) * 86400.0, np.nan) \
        if len(t_chg) else np.full(len(t0), np.nan)
    n_chg = (np.searchsorted(t_chg, t1, side='left') - np.searchsorted(t_chg, t0, side='left'))
    return i, age, n_cmd, age_chg, n_chg


def fetch_colloffset(spine, ctx):
    """MTAOS collimation offset and hexapod Trim timing per visit.

    ``colloff_ca_arcsec``, ``colloff_ce_arcsec``: the last ``MTPtg.command_collOffset``
    at or before ``obs_start``, within `efd_db.COLLOFF_LOOKBACK_DAYS` (NaN if none; MTAOS
    sent none before 2026-05-21). ``colloff_age_s``: seconds since that command.
    ``colloff_n_cmd``: commands during the exposure. ``trim_hex_age_s`` and
    ``trim_hex_n_change``: the same for changes of the hexapod Trim (aggregated DOF 0-9)
    in ``MTAOS.logevent_degreeOfFreedom``; an event that repeats the previous values is
    not a change. ``hex_n_move``: ``MTHexapod.logevent_uncompensatedPosition`` events
    (either hexapod) during the exposure.

    MTAOS logs a new DOF about 20 s before it sends the collOffset and moves the hexapods
    (20261110: medians 20.4 s and 21.1 s over 213 changes), so a Trim change logged during
    an exposure is applied after it; ``colloff_n_cmd`` and ``hex_n_move`` flag a move
    during the exposure.

    Notes
    -----
    ``obs_start`` and ``obs_end`` are TAI and converted to UTC before the comparison; the
    EFD is read with ``convert_influx_index=False`` (index UTC).
    """
    import asyncio
    from astropy.time import Time

    out = spine[['visit_id', 'day_obs', 'seq_num', 'obs_start']].copy()
    t0 = spine['mjd'].to_numpy(float).copy()
    t1 = spine['mjd_end'].to_numpy(float).copy()
    for t in (t0, t1):
        f = np.isfinite(t)
        t[f] = Time(t[f], format='mjd', scale='tai').utc.mjd
    lo = np.nanmin(t0) - efd_db.COLLOFF_LOOKBACK_DAYS
    hi = np.nanmax(t1) + 60.0 / 86400.0
    dof_cols = [f'aggregatedDoF{k}' for k in range(10)]

    async def _go():
        client = make_efd_client()
        try:
            co = await client.select_time_series(
                'lsst.sal.MTPtg.command_collOffset', ['ca', 'ce'],
                Time(lo, format='mjd', scale='utc'), Time(hi, format='mjd', scale='utc'),
                convert_influx_index=False)
            dof = await client.select_time_series(
                'lsst.sal.MTAOS.logevent_degreeOfFreedom', dof_cols,
                Time(lo, format='mjd', scale='utc'), Time(hi, format='mjd', scale='utc'),
                convert_influx_index=False)
            hx = await client.select_time_series(
                'lsst.sal.MTHexapod.logevent_uncompensatedPosition', ['x'],
                Time(np.nanmin(t0), format='mjd', scale='utc'),
                Time(hi, format='mjd', scale='utc'), convert_influx_index=False)
        finally:
            await _close_efd_sessions(client)
        return co, dof, hx

    co, dof, hx = asyncio.run(_go())
    if len(co):
        co = co.sort_index()
        t_cmd = Time(co.index).utc.mjd
        ca, ce = co['ca'].to_numpy(float), co['ce'].to_numpy(float)
    else:
        t_cmd, ca, ce = np.empty(0), np.empty(0), np.empty(0)
    if len(dof):
        dof = dof.sort_index()
        x = dof[dof_cols].to_numpy(float)
        changed = np.r_[True, np.any(np.abs(np.diff(x, axis=0)) > 0, axis=1)]
        t_chg = Time(dof.index[changed]).utc.mjd
    else:
        t_chg = np.empty(0)
    i, age, n_cmd, age_chg, n_chg = colloffset_window_stats(t_cmd, t_chg, t0, t1)
    ok = i >= 0
    out['colloff_ca_arcsec'] = np.nan
    out['colloff_ce_arcsec'] = np.nan
    out.loc[ok, 'colloff_ca_arcsec'] = ca[i[ok]]
    out.loc[ok, 'colloff_ce_arcsec'] = ce[i[ok]]
    out['colloff_age_s'] = age
    out['colloff_n_cmd'] = n_cmd
    out['trim_hex_age_s'] = age_chg
    out['trim_hex_n_change'] = n_chg
    t_hx = np.sort(Time(hx.index).utc.mjd) if len(hx) else np.empty(0)
    out['hex_n_move'] = (np.searchsorted(t_hx, t1, side='left')
                         - np.searchsorted(t_hx, t0, side='left'))
    return out


#: Group name -> (callable, needs_efd). Order matters: `derive_tweak_group` and
#: `derive_hexhist` consume what `fetch_trim` / `fetch_lut` leave on the context.
DERIVED_INPUTS = {'tweak': ('trim',), 'hexhist': ('trim', 'lut')}
"""Base groups each derived group reads from the per-night context, by group name."""

INPUT_COLUMNS = {'trim': [f'dof{i}' for i in range(efd_db.N_DOF)],
                 'lut': [f'lut_dof{i}' for i in range(efd_db.N_HEX_LUT)]}
"""Stored columns of the base groups that ``--inputs-db`` can supply, by context key."""

INPUTS_FROM_DB = ('hexhist',)
"""Derived groups that can take their base groups from ``--inputs-db``. Not ``tweak``: it
also needs the Trim's event ids, which are not stored."""


def load_inputs(inputs_con, spine, groups):
    """Context entries for base groups a requested derived group needs but `groups` lacks.

    Parameters
    ----------
    inputs_con : `duckdb.DuckDBPyConnection`
        Database holding those base groups, e.g. the main database.
    spine : `pandas.DataFrame`
        The night's exposures, in the order the context arrays follow.
    groups : `list` [`str`]
        Groups requested for the night.

    Returns
    -------
    ctx : `dict` [`str`, `numpy.ndarray`]
        Per base group, shape (n_exposures, n_columns), NaN where the database has no row.
    """
    need = {b for g in groups if g in INPUTS_FROM_DB for b in DERIVED_INPUTS[g]
            if b not in groups}
    out = {}
    for b in sorted(need):
        cols = INPUT_COLUMNS[b]
        df = inputs_con.execute(
            f'SELECT visit_id, {", ".join(cols)} FROM visit_telemetry WHERE day_obs = ?',
            [int(spine['day_obs'].iloc[0])]).df()
        out[b] = df.set_index('visit_id').reindex(spine['visit_id'])[cols].to_numpy(float)
    return out

FETCHERS = {
    'trim': (fetch_trim, True),
    'lut': (fetch_lut, True),
    'camera': (fetch_camera_group, False),
    'turbulence': (fetch_turbulence, False),
    'gradients': (fetch_gradients, True),
    'tweak': (derive_tweak_group, False),
    'wind_derived': (derive_wind, False),
    'hexhist': (derive_hexhist, False),
    'twilight': (derive_twilight, False),
    'sonic': (fetch_sonic, False),
    'psf_shape': (fetch_psf_shape, False),
    'louvers': (fetch_louvers, False),
    'm1m3_support': (fetch_m1m3_support, False),
    'dlut': (fetch_dlut, True),
    'pointing': (fetch_pointing, False),
    'psf_field': (fetch_psf_field, False),
    'colloffset': (fetch_colloffset, True),
}


def _retry_5xx(fn, *args, tries=3, wait_s=30.0):
    """Call ``fn(*args)``, retrying an HTTP 5xx error from ConsDB up to `tries` times.

    ConsDB returns transient 502 and 504 errors under load; without a retry one of them
    ends a whole batch shard when it hits the spine query.
    """
    import time

    import requests
    for i in range(tries):
        try:
            return fn(*args)
        except requests.exceptions.HTTPError as e:
            code = getattr(e.response, 'status_code', None)
            if code is None or code < 500 or i == tries - 1:
                raise
            print(f'    ConsDB HTTP {code}; retry {i + 1} of {tries - 1} in {wait_s:.0f} s',
                  flush=True)
            time.sleep(wait_s)


def build_night(con, cdb, efd, day_obs, groups, refetch=False, done=(), verbose=True,
                inputs_con=None):
    """Fetch and store the requested groups for one night.

    Parameters
    ----------
    con : `duckdb.DuckDBPyConnection`
        Writable connection.
    cdb : `lsst.summit.utils.ConsDbClient`
    efd : `lsst_efd_client.EfdClient`
    day_obs : `int`
    groups : `iterable` [`str`]
        Group names, in `efd_db.GROUP_ORDER` order.
    refetch : `bool`, optional
        Fetch groups already recorded ``ok``, overwriting them.
    done : `set` [`tuple`], optional
        ``(day_obs, group)`` pairs to skip, from `efd_db.done_pairs`.
    verbose : `bool`, optional
    inputs_con : `duckdb.DuckDBPyConnection`, optional
        Database to read the base groups of `INPUTS_FROM_DB` groups from when they are not
        requested, so a derived group can be redone without refetching them.

    Returns
    -------
    n_visits : `int`
        Exposures on the night, 0 if none.

    Notes
    -----
    A group that raises is logged with status ``error`` and leaves its columns NULL; the
    remaining groups for the night still run. A base group in `DERIVED_INPUTS` is fetched
    again, even when `done` lists it, if a derived group that needs it runs. A derived group
    whose input group was not requested raises, which is deliberate — a silently wrong Tweak
    is worse than a missing one.
    """
    spine = _retry_5xx(visit_spine, cdb, day_obs)
    if spine.empty:
        if verbose:
            print(f'{day_obs}: no exposures', flush=True)
        for g in groups:
            efd_db.log_fetch(con, day_obs, g, 'empty', 0)
        return 0
    if verbose:
        print(f'{day_obs}: {len(spine)} exposures', flush=True)
    # The identity block alone first, so a night exists in the table even if every group
    # fails -- and, being identity-only, without nulling any group's columns.
    efd_db.upsert_visits(con, spine)
    ctx = {'cdb': cdb, 'efd': efd}
    groups = list(groups)
    if inputs_con is not None:
        ctx.update(load_inputs(inputs_con, spine, groups))
    skip = set() if refetch else {g for g in groups if (int(day_obs), g) in done}
    # A derived group reads its inputs from ctx, not the database, so a base group a
    # running derived group needs is fetched again even if it is already done.
    for g in groups:
        if g not in skip:
            skip -= set(DERIVED_INPUTS.get(g, ()))
    for g in groups:
        if g in skip:
            if verbose:
                print(f'    {g:13s} skipped (already ok)', flush=True)
            continue
        fn, _needs_efd = FETCHERS[g]
        try:
            df = _retry_5xx(fn, spine, ctx)
            n = efd_db.upsert_visits(con, df, g) if df is not None else 0
            efd_db.log_fetch(con, day_obs, g, 'ok' if n else 'empty', n)
            if verbose:
                print(f'    {g:13s} {n} rows', flush=True)
        except Exception as e:
            efd_db.log_fetch(con, day_obs, g, 'error', 0,
                             f'{type(e).__name__}: {e}')
            if verbose:
                print(f'    {g:13s} FAILED {type(e).__name__}: {e}', flush=True)
                traceback.print_exc(limit=3)
    return len(spine)


def main(argv=None):
    """Command-line entry point."""
    p = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--day-obs', required=True,
                   help='single night, inclusive range (20250415-20260913), or a '
                        'comma list of either')
    p.add_argument('--groups', default='all',
                   help="'all' or a comma list: " + ','.join(efd_db.GROUP_ORDER))
    p.add_argument('--resume', action='store_true',
                   help="skip (day_obs, group) pairs already recorded 'ok' or 'empty'")
    p.add_argument('--refetch', action='store_true',
                   help='fetch even pairs already recorded ok, overwriting them')
    p.add_argument('--db', default=None,
                   help='database file; default AOS_EFD_DB, else the current catalog '
                        'build, which is read-only, so a build passes v1/live')
    p.add_argument('--inputs-db', default=None,
                   help='database to read hexhist\'s Trim and LUT from when those groups '
                        'are not requested, e.g. the main database for a shard that '
                        'refetches lut and redoes hexhist without refetching the Trim')
    p.add_argument('--consdb-url', default='auto')
    p.add_argument('--quiet', action='store_true')
    a = p.parse_args(argv)

    if a.groups == 'all':
        groups = list(efd_db.GROUP_ORDER)
    else:
        groups = [g.strip() for g in a.groups.split(',') if g.strip()]
        bad = [g for g in groups if g not in FETCHERS]
        if bad:
            p.error(f'unknown group(s) {bad}; choose from {list(efd_db.GROUP_ORDER)}')
        groups = [g for g in efd_db.GROUP_ORDER if g in groups]   # canonical order

    cdb = make_consdb_client(a.consdb_url)
    days = parse_day_obs(a.day_obs, cdb=cdb)
    if not days:
        p.error(f'no nights matched --day-obs {a.day_obs}')
    # Only connect to the EFD if a requested group actually reads it. The derived groups do
    # not, and the EFD does not resolve from a batch compute node, so a derive-only backfill
    # runs anywhere rather than failing on a client it would never use.
    efd = make_efd_client() if any(FETCHERS[g][1] for g in groups) else None

    con = efd_db.open_db(a.db, create=True)
    inputs_con = efd_db.open_db(a.inputs_db, readonly=True) if a.inputs_db else None
    done = efd_db.done_pairs(con) if a.resume else set()
    print(f'building {len(days)} night(s) {days[0]}..{days[-1]}, '
          f'groups {",".join(groups)}, db {a.db or efd_db.default_db_path()}')
    total = 0
    for day in days:
        total += build_night(con, cdb, efd, day, groups, refetch=a.refetch,
                             done=done, verbose=not a.quiet, inputs_con=inputs_con)
    if inputs_con is not None:
        inputs_con.close()
    n_cov = efd_db.refresh_coverage(con)
    n_rows = con.execute('SELECT COUNT(*) FROM visit_telemetry').fetchone()[0]
    con.close()
    print(f'\n{total} exposures this run; {n_rows} rows in visit_telemetry; '
          f'{n_cov} columns described in column_coverage')
    # Last step of a build: the manifest is what puts it in the catalog.  A SCRATCH
    # database -- --db or AOS_EFD_DB pointing outside the catalog build directory -- gets
    # none, so a reference build can never be mistaken for a registered build.
    write_manifest.finish_build(
        a.db, build_options={'what': 'telemetry', 'day_obs': a.day_obs,
                             'groups': ','.join(groups)})
    return 0


if __name__ == '__main__':
    sys.exit(main())
