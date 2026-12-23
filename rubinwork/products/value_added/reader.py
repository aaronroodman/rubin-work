"""Value-added telemetry database — slow Engineering Facility Database (EFD) reads and
derived quantities, fetched once and stored per visit.

The Consolidated Database (ConsDB), including its transformed-EFD tables, is fast, so
**nothing that lives there is copied here**. This database holds exactly two kinds of
thing:

* **EFD quantities.** Direct EFD access is slow and was scattered across several topics'
  scripts. Each quantity is fetched once into this database, which then becomes the single
  place EFD access happens.
* **Value-added quantities** — expensive or intricate to *compute* rather than to fetch.
  The M1M3 bulk thermal gradients (derived from raw thermocouple telemetry, and fetchable
  only one night at a time) are one; the recovered optical state, needing an
  intrinsic-wavefront subtraction and a sensitivity-matrix singular value decomposition
  (SVD), is another.

Two storage shapes, for two different kinds of quantity:

* `visit_telemetry` is **wide**, one row per exposure. Its groups (Trim, hexapod look-up
  table (LUT), Tweak, gradients, camera-body temperatures, air turbulence, hexapod motion
  history) are each one value per visit per quantity, arrive together from the same
  per-night fetch, and have no variants.
* `optical_state` is **long**, keyed ``(visit_id, variant_id)``. The recovered optical
  state is a *family* of variants along three independent axes — reduction scheme
  (22/12, 50/34), intrinsic-wavefront route (batoid, measured intrinsic wavefront (MIW)),
  and optical path difference (OPD) source version — so a new variant must be rows rather
  than schema. `state_variant` is the registry describing each one.

Import it as the installed product reader — no ``sys.path`` work::

    from rubinwork.products import value_added as efd_db

A shim remains at ``value_added/code/efd_db.py`` and registers *this* module under that
path's name, so the older bare-name ``import efd_db`` after a ``sys.path`` insert of
``value_added/code`` still gives the same objects, not copies. The shim goes in phase 5.

Typical read, EFD columns joined to live ConsDB metadata::

    df = efd_db.visits(day_obs_range=(20251023, None))
    df = efd_db.join_consdb(df)                      # adds band, pointing, temperatures
    st = efd_db.optical_state('v50_34__batoid__consdb_v1')

Notes
-----
`optical_state` requires an explicit `variant` on every read. A long table with a
forgotten variant filter silently multiplies the sample by the variant count, which is the
one failure mode this shape introduces.

Sonic-anemometer and turbulence sensor locations are recorded in ``ts_config_ocs``.
"""
import functools
import os
import pathlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from rubinwork import psf_field as _psf_field

DEFAULT_DB = 'output/aos_efd.duckdb'

PRODUCT = 'value_added'
"""Product name, as it appears in the catalog and in every manifest."""

DB_FILE = 'aos_efd.duckdb'
"""The database file name inside a catalog build directory."""

WORK_DIR = '_work'
"""Scratch subdirectory of a variant, for shards and other intermediates.

Inside the variant directory but **not** a build: nothing under it is registered, so a
shard written here is scratch however deep it sits. `write_manifest.is_catalog_build`
is what enforces that.
"""

PRODUCT_VARIANT = 'v1'
"""The only variant today.

An **incremental** product carries a schema version rather than dated builds (plan
section 5), so the variant is ``v<N>`` and a night's provenance is per row. A column
renamed, removed or redefined starts ``v2``; added columns, added registry rows and
appended nights do not.
"""

TABLES = ('visit_telemetry', 'optical_state', 'fam_dz', 'm1m3_thermal_r2',
          'guider_streak', 'guider_streak_pairs')
"""The data tables a build holds."""

REGISTRIES = ('state_variant', 'fam_variant', 'column_coverage', 'fetch_log')
"""The registry and bookkeeping tables beside the data.

``state_variant`` and ``fam_variant`` describe the variants whose rows are in
``optical_state`` and ``fam_dz``; ``column_coverage`` records each column's units, source
and non-null span; ``fetch_log`` records the telemetry builder's per-night EFD fetches.
"""

TABLE_KEYS = {
    'visit_telemetry': ('visit_id',),
    'optical_state': ('visit_id', 'variant_id'),
    'm1m3_thermal_r2': ('visit_id',),
    'guider_streak': ('visit_id', 'detector'),
    'guider_streak_pairs': ('visit_id', 'detector_a', 'detector_b'),
    'fam_dz': ('visit_id', 'fam_variant_id'),
    'column_coverage': ('column_name',),
    'state_variant': ('variant_id',),
    'fam_variant': ('fam_variant_id',),
    'fetch_log': ('day_obs', 'group_name'),
}
"""Columns that make a row of each table unique, verified on the 3a reference build.

``optical_state`` and ``fam_dz`` are **long** tables keyed on the variant as well as the
visit, which is the point of their shape: a variant is rows, not schema.
"""

# ---------------------------------------------------------------------------
# Column inventory.  Each group is (column, sql_type, units, source) and is the
# single source of truth for both the CREATE TABLE and the column_coverage rows.
# 'units' is free text but must always be filled: a bare number in this database is
# a bug.
# ---------------------------------------------------------------------------
IDENTITY = [
    ('visit_id', 'BIGINT', 'dimensionless (exposure id)', 'consdb_exposure'),
    ('day_obs', 'INTEGER', 'dimensionless (YYYYMMDD)', 'consdb_exposure'),
    ('seq_num', 'INTEGER', 'dimensionless (sequence number)', 'consdb_exposure'),
    ('obs_start', 'VARCHAR', 'TAI ISO-8601 timestamp', 'consdb_exposure'),
]

N_DOF = 50
N_HEX_LUT = 10
# collOffset persists until the next command; look this far back for the one in force.
COLLOFF_LOOKBACK_DAYS = 2.0

#: Camera-body temperature fields, mirroring
#: ``common/visit_telemetry.py:CAM_FIELDS`` so both products carry the
#: same column names. ``DomeXMinusTemp`` is deliberately absent — the sensor read 0 of 3385
#: visits finite while its ``DomeYMinusTemp`` sibling read 98.6%.
CAM_FIELDS = [
    'AverageTemp',
    'CamBodyXPlusTemp', 'CamBodyYPlusTemp', 'CamBodyYMinusTemp',
    'CamHousXPlusTemp', 'CamHousXMinusTemp', 'CamHousYPlusTemp', 'CamHousYMinusTemp',
    'BackFlngXMinusTemp', 'BackFlngYMinusTemp',
    'ShrdRngXPlusTemp', 'ShrdRngXMinusTemp', 'ShrdRngYPlusTemp',
    'L1XMinusTemp', 'L1YMinusTemp', 'L2XPlusTemp', 'L2XMinusTemp', 'L2YPlusTemp',
    'DomeYMinusTemp', 'VPPlenumInTemp',
    'ShtrEboxRtnAirTemp', 'ShtrMtrRtnAirTemp', 'ChgrYMinusRtnAirTemp', 'AmbAirtemp',
]

#: 3D sonic anemometer ESS ``salIndex`` values on the ``lsst.sal.ESS.airTurbulence``
#: topic. 110 is the deployable platform at the top of the stairs; 123–126 are the
#: Telescope Mount Assembly (TMA) top-ring quadrants (-x-y / +x-y / +x+y / -x+y). All five
#: are in the ConsDB transformed EFD as ``mt_salindex<idx>_*``, 123–126 only from
#: 2026-02-16. Locations are recorded in ``ts_config_ocs`` ``ESS/v8/_init.yaml``.
#: The ``sonic`` group (`SONIC_SALINDEX`) supersedes ``turbulence``.
#:
#: Two epochs bound what these columns can contain, both measured against the EFD:
#:
#: * **salIndex 123–126 first report 2026-01-28/29** (``TMA-3D-ANEM-01..04``). Earlier
#:   nights are legitimately NULL, and `column_coverage` reports that as their true
#:   ``first_day_obs``.
#: * **The whole topic goes silent between 2026-07-20 and 2026-07-22**, salIndex 110
#:   included, having reported continuously since April 2025. 123–126 report again by
#:   2026-10-27; 110 had not returned by 2026-11-03.
#:
#: salIndex 201 also appears on this topic from about 2026-01-10; it is ``AuxTel-ESS04``,
#: not a TMA sensor, and is deliberately excluded.
TURB_SALINDEX = (123, 124, 125, 126)

#: ``airTurbulence`` field -> (column suffix, units). The per-axis components are the
#: wind-frame speeds; ``speedMagnitude`` is the 3D magnitude.
TURB_FIELDS = {
    'speed0': ('speed_0_ms', 'm/s'),
    'speed1': ('speed_1_ms', 'm/s'),
    'speed2': ('speed_2_ms', 'm/s'),
    'speedMagnitude': ('speed_mag_ms', 'm/s'),
    'speedMaxMagnitude': ('speed_max_ms', 'm/s'),
    'speedStdDev0': ('speed_std_0_ms', 'm/s'),
    'speedStdDev1': ('speed_std_1_ms', 'm/s'),
    'speedStdDev2': ('speed_std_2_ms', 'm/s'),
    'sonicTemperature': ('sonic_temp_c', 'deg C'),
    'sonicTemperatureStdDev': ('sonic_temp_std_c', 'deg C'),
}

#: ESS ``salIndex`` values read by the ``sonic`` group: the deployable-platform sensor 110
#: and the four TMA top-ring sensors 123-126. Unlike `TURB_SALINDEX` this includes 110, so
#: the raw EFD can be compared with the ConsDB transformed-EFD values for it.
SONIC_SALINDEX = (110, 123, 124, 125, 126)

#: Statistics of the ``sonic`` group per sensor, over the exposure window: column suffix
#: -> units.
SONIC_STATS = {
    **{f'mean_{a}_ms': 'm/s (mean wind velocity component, sensor axis)'
       for a in range(3)},
    **{f'rms_{a}_ms': 'm/s (RMS about the mean, sqrt(mean sigma^2 + var of 5 s means))'
       for a in range(3)},
    'mag_mean_ms': 'm/s (mean of the 5 s speed magnitudes)',
    'sonic_temp_c': 'deg C (mean sonic temperature)',
    'n_samp': 'dimensionless (5 s samples averaged)',
}

#: Dome louver names in the ``MTDome.louvers`` telemetry order (``positionActual0`` to
#: ``positionActual33``), from the ts_xml ``MTDome.Louvers`` enum. Letter is the column
#: around the dome, clockwise seen from inside starting at A on the right of the slit;
#: digit is the ring, 1 lowest and 3 highest. A and N have no ring 3.
LOUVER_NAMES = ('A1', 'A2', 'B1', 'B2', 'B3', 'C1', 'C2', 'C3', 'D1', 'D2', 'D3',
                'E1', 'E2', 'E3', 'F1', 'F2', 'F3', 'G1', 'G2', 'G3', 'H1', 'H2', 'H3',
                'I1', 'I2', 'I3', 'L1', 'L2', 'L3', 'M1', 'M2', 'M3', 'N1', 'N2')

#: A louver counts as open in ``louvers_n_open`` above this position [percent open].
LOUVER_OPEN_PCT = 50.0

#: Hand-kept dome state the EFD does not record (pneumatic louvers).
DOME_INTERVENTIONS_FILE = pathlib.Path(__file__).with_name('dome_interventions.yaml')


@functools.lru_cache(maxsize=1)
def _dome_interventions():
    import yaml

    with open(DOME_INTERVENTIONS_FILE) as f:
        return yaml.safe_load(f)


def pneumatic_louvers_open(day_obs):
    """Number of open pneumatic dome louvers, which have no EFD telemetry.

    Parameters
    ----------
    day_obs : `int` or array-like of `int`
        Observing night(s), ``YYYYMMDD``.

    Returns
    -------
    n_open : `numpy.ndarray` [`int`]
        Open pneumatic louvers per entry [count]; 0 outside the periods listed in
        ``dome_interventions.yaml``. Add to the motorized ``louvers_n_open`` for the
        total.
    """
    day = np.asarray(day_obs, dtype='int64')
    out = np.zeros(day.shape, dtype='int64')
    for p in _dome_interventions()['pneumatic_louvers']:
        inside = (day >= p['first_day_obs']) & (day < p['end_day_obs'])
        out[inside] = p['n_open']
    return out

#: Statistics of the ``psf_shape`` group: per-CCD PSF ellipticity from ConsDB, rotated to
#: the RubinTV Az/El frame (`rubinwork.psf_shape`). Column -> units.
PSF_SHAPE_COLS = (
    [('psf_n_ccd', 'INTEGER', 'dimensionless (CCDs with finite moments)'),
     ('psf_rot_deg', 'DOUBLE', 'deg (ConsDB physical_rotator_angle used for Az/El)')]
    + [(f'psf_{q}_azel_{s}', 'DOUBLE',
        f'dimensionless ({q} over CCDs, Az/El frame{"" if q != "e" else ", |e|"})')
       for q in ('e', 'e1', 'e2')
       for s in ('mean', 'p10', 'p25', 'p50', 'p75', 'p90')]
    + [(f'psf_xi_{c}_r{k}', 'DOUBLE',
        f'dimensionless (raw mean {c[:2]}*{c[2:]} over CCD pairs {k}+/-0.5 CCD apart)')
       for k in (2, 6) for c in ('e1e1', 'e1e2', 'e2e2')]
    + [(f'psf_xi_npair_r{k}', 'INTEGER', f'dimensionless (CCD pairs {k}+/-0.5 CCD apart)')
       for k in (2, 6)])

#: ``m1m3_support`` per-visit statistics over the exposure: EFD topic -> (short name,
#: source tag, [(EFD field, column stem, scale from EFD units, units)]). Each field gives a
#: mean column (the stem) and a ``<stem>_rms`` column (standard deviation about the mean).
M1M3_SUPPORT_FIELDS = {
    'lsst.sal.MTM1M3.imsData': ('ims', 'efd_MTM1M3_imsData', [
        ('xPosition', 'm1m3_ims_x_um', 1e6, 'um'),
        ('yPosition', 'm1m3_ims_y_um', 1e6, 'um'),
        ('zPosition', 'm1m3_ims_z_um', 1e6, 'um'),
        ('xRotation', 'm1m3_ims_rx_arcsec', 3600.0, 'arcsec'),
        ('yRotation', 'm1m3_ims_ry_arcsec', 3600.0, 'arcsec'),
        ('zRotation', 'm1m3_ims_rz_arcsec', 3600.0, 'arcsec'),
    ]),
    'lsst.sal.MTM1M3.appliedBalanceForces': ('bal', 'efd_MTM1M3_appliedBalanceForces', [
        ('fx', 'm1m3_bal_fx', 1.0, 'N'), ('fy', 'm1m3_bal_fy', 1.0, 'N'),
        ('fz', 'm1m3_bal_fz', 1.0, 'N'), ('mx', 'm1m3_bal_mx', 1.0, 'N m'),
        ('my', 'm1m3_bal_my', 1.0, 'N m'), ('mz', 'm1m3_bal_mz', 1.0, 'N m'),
    ]),
    'lsst.sal.MTM1M3.hardpointActuatorData': ('hp', 'efd_MTM1M3_hardpointActuatorData', [
        *[(f'measuredForce{i}', f'm1m3_hp{i + 1}_force', 1.0, 'N') for i in range(6)],
        ('fx', 'm1m3_hp_fx', 1.0, 'N'), ('fy', 'm1m3_hp_fy', 1.0, 'N'),
        ('fz', 'm1m3_hp_fz', 1.0, 'N'), ('mx', 'm1m3_hp_mx', 1.0, 'N m'),
        ('my', 'm1m3_hp_my', 1.0, 'N m'), ('mz', 'm1m3_hp_mz', 1.0, 'N m'),
    ]),
}

#: What each ``m1m3_support`` topic's values mean, for the column descriptions.
_M1M3_MEANING = {
    'ims': 'IMS mirror position relative to the cell, M1M3 frame',
    'bal': 'balance force or moment about the mirror centre of gravity',
    'hp': 'hardpoint measured force, or hardpoint net force or moment about the mirror CG',
}


def _m1m3_support_columns():
    cols = []
    for _topic, (short, src, fields) in M1M3_SUPPORT_FIELDS.items():
        what = _M1M3_MEANING[short]
        for _f, stem, _s, units in fields:
            cols.append((stem, 'DOUBLE', f'{units} ({what}; mean over the exposure)', src))
            cols.append((f'{stem}_rms', 'DOUBLE',
                         f'{units} (standard deviation about the mean over the exposure)',
                         src))
        cols.append((f'm1m3_{short}_n_samp', 'INTEGER',
                     'dimensionless (samples inside the exposure)', src))
    cols += [
        ('m1m3_hp_absmax_force', 'DOUBLE',
         'N (largest |measured force| on any hardpoint during the exposure)',
         'efd_MTM1M3_hardpointActuatorData'),
        ('m1m3_detailed_state', 'INTEGER',
         'dimensionless (MTM1M3 detailedState at obs_start: 7 ACTIVE, 11 ACTIVEENGINEERING)',
         'efd_MTM1M3_logevent_detailedState'),
        ('m1m3_raise_utc', 'VARCHAR',
         'UTC ISO-8601 (end of the raise this visit is in: RAISING to ACTIVE)',
         'efd_MTM1M3_logevent_detailedState'),
        ('m1m3_min_since_raise', 'DOUBLE', 'min (obs_start minus m1m3_raise_utc)',
         'efd_MTM1M3_logevent_detailedState'),
        ('m1m3_raise_el_deg', 'DOUBLE',
         'deg (TMA elevation at the end of the raise, mean over +/-10 s)',
         'efd_MTMount_elevation'),
    ]
    return cols


GROUPS = {
    # --- raw EFD -----------------------------------------------------------
    'trim': (
        [(f'dof{i}', 'DOUBLE',
          'um (z/x/y, bending) or deg (u/v)', 'efd_MTAOS_degreeOfFreedom')
         for i in range(N_DOF)]),
    # No event-id column: dof_telemetry.fetch_hexapod_lut_for_visits returns only a count, so
    # unlike Trim there is no per-visit source event to record.
    'lut': (
        [(f'lut_dof{i}', 'DOUBLE',
          'um (z/x/y) or deg (u/v)', 'efd_MTHexapod_compensationOffset')
         for i in range(N_HEX_LUT)]),
    'camera': (
        [(f'cam_{f}', 'DOUBLE', 'deg C', 'efd_MTCamera_utiltrunk_body')
         for f in CAM_FIELDS]
        + [('cam_n_samp', 'INTEGER', 'dimensionless (samples averaged)',
            'efd_MTCamera_utiltrunk_body')]),
    'turbulence': (
        [(f'turb{idx}_{suffix}', 'DOUBLE', units,
          f'efd_ESS_airTurbulence_idx{idx}')
         for idx in TURB_SALINDEX for suffix, units in TURB_FIELDS.values()]
        + [(f'turb{idx}_n_samp', 'INTEGER', 'dimensionless (samples averaged)',
            f'efd_ESS_airTurbulence_idx{idx}') for idx in TURB_SALINDEX]),
    'sonic': (
        [(f'sonic{idx}_{suffix}', 'INTEGER' if suffix == 'n_samp' else 'DOUBLE', units,
          f'efd_ESS_airTurbulence_idx{idx}')
         for idx in SONIC_SALINDEX for suffix, units in SONIC_STATS.items()]),
    # --- value-added -------------------------------------------------------
    'gradients': (
        [(f'm1m3_{n}_gradient_c_per_m', 'DOUBLE', 'deg C/m',
          'derived_from_efd_M1M3_thermocouples')
         for n in ('x', 'y', 'z', 'radial')]),
    'tweak': (
        [(f'tweak_dof{i}', 'DOUBLE',
          'um (z/x/y, bending) or deg (u/v)', 'derived_from_trim')
         for i in range(N_DOF)]),
    'hexhist': [
        ('cum_hex_dz_um', 'DOUBLE', 'um (cumulative |delta dz| since night start)',
         'derived_from_lut_trim'),
        ('recent_hex_dz_um', 'DOUBLE', 'um (|delta dz| over trailing 30 min)',
         'derived_from_lut_trim'),
        ('n_moves_night', 'INTEGER', 'dimensionless (count of commanded moves)',
         'derived_from_lut_trim'),
    ],
    'wind_derived': [
        ('wind_dir_deg', 'DOUBLE', 'deg (direction wind comes FROM)',
         'consdb_exposure_weather'),
        ('wind_speed_ms', 'DOUBLE', 'm/s', 'consdb_exposure_weather'),
        ('azimuth_deg', 'DOUBLE', 'deg', 'consdb_exposure'),
        ('into_wind_deg', 'DOUBLE', 'deg (0 = pointing into the wind)',
         'derived_wrap180_winddir_minus_az'),
    ],
    'twilight': [
        ('min_after_twilight', 'DOUBLE', 'min (after 0 deg solar altitude, evening)',
         'derived_solar_ephemeris'),
        ('min_after_twilight_18deg', 'DOUBLE',
         'min (after -18 deg solar altitude, evening)', 'derived_solar_ephemeris'),
        ('sun_alt_deg', 'DOUBLE', 'deg (apparent solar altitude at exposure start)',
         'derived_solar_ephemeris'),
    ],
    'psf_shape': [(n, t, u, 'derived_from_consdb_ccdvisit1_quicklook')
                  for n, t, u in PSF_SHAPE_COLS],
    'psf_field': [(n, t, u, 'derived_from_consdb_ccdvisit1_quicklook')
                  for n, (t, u) in _psf_field.column_names().items()],
    'louvers': [
        ('louvers_n_open', 'DOUBLE',
         'dimensionless (mean count of the 34 louvers > 50 percent open)',
         'efd_MTDome_louvers'),
        ('louvers_open_sum', 'DOUBLE',
         'dimensionless (sum of positions / 100: equivalent fully open louvers)',
         'efd_MTDome_louvers'),
        ('louvers_open_names', 'VARCHAR',
         'louver names > 50 percent open at the window centre, comma list',
         'efd_MTDome_louvers'),
        ('louvers_n_samp', 'INTEGER', 'dimensionless (samples averaged)',
         'efd_MTDome_louvers'),
    ],
    'm1m3_support': _m1m3_support_columns(),
    # Hexapod LUT against the nominal LUT (rubinwork.common.hexapod_lut). The inputs are
    # those of the camera hexapod's compensationOffset event (the M2 event's if the camera
    # has none); each hexapod's dlut is evaluated at its own event's inputs.
    'dlut': (
        [(f'lut_{k}_deg', 'DOUBLE', 'deg', 'efd_MTHexapod_compensationOffset')
         for k in ('elevation', 'azimuth', 'rotation')]
        + [('lut_physical_filter', 'VARCHAR', 'dimensionless (filter name)',
            'consdb_exposure')]
        + [(f'dlut_dof{i}', 'DOUBLE', 'um (z/x/y) or deg (u/v)',
            'value_added_hexapod_lut')
           for i in range(N_HEX_LUT)]),
    # Pointing-model error per exposure, from the rubintv_metadata copy of RubinTV's
    # sidecar metadata. Sign as RubinTV: encoder-derived boresight minus plate-solved.
    'pointing': [
        ('rtv_delta_ra_arcsec', 'DOUBLE',
         'arcsec of RA (encoder-derived minus plate-solved; no cos Dec)', 'rubintv_metadata'),
        ('rtv_delta_dec_arcsec', 'DOUBLE',
         'arcsec (encoder-derived minus plate-solved)', 'rubintv_metadata'),
        ('rtv_delta_rot_arcsec', 'DOUBLE',
         'arcsec (size of the relative rotation; unsigned)', 'rubintv_metadata'),
        ('pointing_dra_cosdec_arcsec', 'DOUBLE',
         'arcsec on sky, east positive (encoder-derived minus plate-solved)',
         'derived_from_rubintv_metadata'),
        ('pointing_dxel_arcsec', 'DOUBLE',
         'arcsec on sky, cross-elevation, toward increasing azimuth (encoder-derived '
         'minus plate-solved)', 'derived_from_rubintv_metadata'),
        ('pointing_del_arcsec', 'DOUBLE',
         'arcsec, elevation, up positive (encoder-derived minus plate-solved)',
         'derived_from_rubintv_metadata'),
    ],
    # MTPtg.command_collOffset is a command, not an event: the value in force is the last
    # one sent. Trim timing is from MTAOS.logevent_degreeOfFreedom, hexapod DOF 0-9 only.
    'colloffset': [
        ('colloff_ca_arcsec', 'DOUBLE', 'arcsec (collimation offset ca in force at obs_start)',
         'efd_MTPtg_command_collOffset'),
        ('colloff_ce_arcsec', 'DOUBLE', 'arcsec (collimation offset ce in force at obs_start)',
         'efd_MTPtg_command_collOffset'),
        ('colloff_age_s', 'DOUBLE', 's (obs_start minus the last collOffset command)',
         'efd_MTPtg_command_collOffset'),
        ('colloff_n_cmd', 'INTEGER', 'dimensionless (collOffset commands in the exposure)',
         'efd_MTPtg_command_collOffset'),
        ('trim_hex_age_s', 'DOUBLE',
         's (obs_start minus the last change of the hexapod Trim, DOF 0-9)',
         'efd_MTAOS_degreeOfFreedom'),
        ('trim_hex_n_change', 'INTEGER',
         'dimensionless (changes of the hexapod Trim, DOF 0-9, in the exposure)',
         'efd_MTAOS_degreeOfFreedom'),
        ('hex_n_move', 'INTEGER',
         'dimensionless (hexapod moves, both hexapods, in the exposure)',
         'efd_MTHexapod_uncompensatedPosition'),
    ],
}

#: Groups whose columns live in ``visit_telemetry``, in build order. ``hexhist``
#: depends on ``lut``/``trim`` already being present, so it is last.
GROUP_ORDER = ('trim', 'lut', 'camera', 'turbulence', 'gradients', 'tweak',
               'wind_derived', 'hexhist', 'twilight', 'sonic', 'psf_shape', 'louvers',
               'm1m3_support', 'dlut', 'pointing', 'psf_field', 'colloffset')


def group_columns(group):
    """Column specifications for one group.

    Parameters
    ----------
    group : `str`
        A key of `GROUPS`.

    Returns
    -------
    cols : `list` [`tuple`]
        ``(name, sql_type, units, source)`` per column.
    """
    if group not in GROUPS:
        raise KeyError(f'unknown group {group!r}; choose from {sorted(GROUPS)}')
    return list(GROUPS[group])


def all_columns():
    """Every `visit_telemetry` column specification, identity block first."""
    out = list(IDENTITY)
    seen = {c[0] for c in out}
    for g in GROUP_ORDER:
        for spec in GROUPS[g]:
            if spec[0] not in seen:       # azimuth_deg is shared with the identity read
                out.append(spec)
                seen.add(spec[0])
    return out


# ---------------------------------------------------------------------------
# Connection and schema
# ---------------------------------------------------------------------------
def old_tree_db_path():
    """The database in the pre-phase-3 tree, ``<repo root>/value_added/output/``.

    Returns
    -------
    path : `pathlib.Path`
        ``<repo_root>/value_added/output/aos_efd.duckdb``, whether or not it exists.

    Notes
    -----
    Resolved from the **repository root** rather than from this file's own
    ``parents[N]``. Before phase 3a this module sat in ``value_added/code/`` and used
    ``parents[1]``, which named the topic directory; from
    ``rubinwork/products/value_added/`` that would name the products package instead, so
    the hop count could not simply be adjusted — the anchor had to change. No hardcoded
    ``/sdf`` or ``/home`` path, so it is correct in the RSP notebook, an RSP terminal and
    a Slurm job alike. On the USDF RSP ``value_added/output`` is a symlink into
    ``/sdf/group/rubin`` for disk quota, which this resolution follows transparently.
    """
    from rubinwork.common.utils import repo_root

    return pathlib.Path(repo_root()) / 'value_added' / DEFAULT_DB


def catalog_db_path(variant=PRODUCT_VARIANT, build=None):
    """The database in a catalog build of this product, or `None` if there is none.

    Parameters
    ----------
    variant : `str`, optional
        Product variant; ``'v1'``, the schema version, is the only one today.
    build : `str`, optional
        Build name, or `None` for the variant's ``current`` build.

    Returns
    -------
    path : `pathlib.Path` or `None`
        The build's ``aos_efd.duckdb``, or `None` when the catalog has no complete build
        of that variant or the build holds no database file.
    """
    from .. import catalog

    try:
        build_dir = catalog.path(PRODUCT, variant, build=build or catalog.CURRENT)
    except Exception:
        return None
    path = build_dir / DB_FILE
    return path if path.exists() else None


def default_db_path():
    """Absolute path to the default database file: the catalog first, then the old tree.

    Returns
    -------
    path : `pathlib.Path`
        ``AOS_EFD_DB`` when set; else the catalog's ``current`` build of the ``v1``
        variant; else the old-tree ``<repo_root>/value_added/output/aos_efd.duckdb``,
        whether or not it exists, so a caller that opens a missing database gets an
        error naming a familiar location.

    Notes
    -----
    ``AOS_EFD_DB`` wins over both. It is how a scratch build stays off the catalog
    database, and how a notebook points at an archive copy or back at the old tree.

    The ``current`` build is a snapshot, and its database file is read-only, so a
    builder run with no ``--db`` fails rather than writing into it. Builders write to
    ``v1/live`` through ``--db`` or ``AOS_EFD_DB``.
    """
    env = os.environ.get('AOS_EFD_DB')
    if env:
        return pathlib.Path(env)
    return catalog_db_path() or old_tree_db_path()


def open_db(path=None, readonly=True, create=False):
    """Open the database.

    Parameters
    ----------
    path : `str` or `pathlib.Path`, optional
        Database file; defaults to `default_db_path`.
    readonly : `bool`, optional
        Open read-only (the default). Many readers may share a read-only handle; a
        writer needs exclusive access.
    create : `bool`, optional
        Create the file and schema if absent. Implies ``readonly=False``.

    Returns
    -------
    con : `duckdb.DuckDBPyConnection`

    Raises
    ------
    FileNotFoundError
        If the file does not exist and `create` is false.
    `duckdb.IOException`
        If a writer holds the file. DuckDB's lock is process-wide and excludes readers
        too, so a read-only open fails while a build is running -- track a backfill
        through the builder's own log rather than by querying `fetch_log`.

    Notes
    -----
    Many readers may share the file once no writer is attached.
    """
    import duckdb

    path = pathlib.Path(path) if path is not None else default_db_path()
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        readonly = False
    elif not path.exists():
        raise FileNotFoundError(
            f'no value-added database at {path}\n'
            f'build it with: python value_added/code/build_efd_db.py --day-obs <range>')
    con = duckdb.connect(str(path), read_only=readonly)
    if create:
        create_schema(con)
    return con


def create_schema(con):
    """Create every table and index if not already present.

    Parameters
    ----------
    con : `duckdb.DuckDBPyConnection`
        A writable connection.

    Notes
    -----
    Idempotent, and additive: a column added to `GROUPS` later appears here on the next
    call via ``ALTER TABLE ... ADD COLUMN``, so extending the inventory never requires a
    rebuild.
    """
    cols = all_columns()
    ddl = ',\n  '.join(f'{n} {t}' for n, t, _u, _s in cols)
    con.execute(f'CREATE TABLE IF NOT EXISTS visit_telemetry (\n  {ddl},\n'
                '  PRIMARY KEY (visit_id)\n)')
    # Additive migration for columns introduced after the table was first created.
    have = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'visit_telemetry'").fetchall()}
    for n, t, _u, _s in cols:
        if n not in have:
            con.execute(f'ALTER TABLE visit_telemetry ADD COLUMN {n} {t}')

    con.execute("""
        CREATE TABLE IF NOT EXISTS state_variant (
          variant_id          VARCHAR PRIMARY KEY,
          scheme              VARCHAR,     -- '22_12' | '50_34'
          n_dof               INTEGER,
          n_modes             INTEGER,
          intrinsic_route     VARCHAR,     -- 'batoid' | 'miw'
          intrinsic_ref       VARCHAR,     -- MIW build name, or OFC config version
          opd_source          VARCHAR,
          opd_version         VARCHAR,
          ofc_config_version  VARCHAR,
          created_at          TIMESTAMP,
          notes               VARCHAR
        )""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS optical_state (
          visit_id      BIGINT,
          variant_id    VARCHAR,
          v_modes       DOUBLE[],   -- measured, length n_modes, dimensionless amplitudes
          v_modes_lut   DOUBLE[],   -- hexapod LUT, length n_modes, dimensionless
          v_modes_trim  DOUBLE[],   -- Trim, length n_modes, dimensionless
          dof           DOUBLE[],   -- length 50, um / deg
          n_modes       INTEGER,
          resid_rms_um  DOUBLE,     -- um of wavefront
          ok            BOOLEAN,
          computed_at   TIMESTAMP,
          v_modes_olr   DOUBLE[],   -- open loop (Deviation - Trim), n_modes, dimensionless
          dof_olr       DOUBLE[],   -- open loop (Deviation - Trim), length 50, um / deg
          fwhm_cwfs_arcsec DOUBLE,  -- arcsec, median over the 4 CWFS (NOT focal plane)
          elevation_deg    DOUBLE,  -- deg, ConsDB exposure.altitude
          rotator_angle_deg DOUBLE, -- deg, ConsDB visit1_quicklook.physical_rotator_angle
          PRIMARY KEY (visit_id, variant_id)
        )""")
    # Additive migration, as for visit_telemetry: v_modes_lut and v_modes_trim were added
    # after the table was first created, so that all three v-mode terms are projected in the
    # variant's own scheme rather than the commanded pair being reprojected per analysis.
    # v_modes_olr, dof_olr and fwhm_cwfs_arcsec came later still, with item 2's open-loop
    # arm and its image-quality metric. elevation_deg and rotator_angle_deg came last, for
    # the look-up-table dependence study: they are properties of the visit, not of the
    # variant, so they repeat across variants rather than being a separate table.
    have_os = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'optical_state'").fetchall()}
    for n in ('v_modes_lut', 'v_modes_trim', 'v_modes_olr', 'dof_olr'):
        if n not in have_os:
            con.execute(f'ALTER TABLE optical_state ADD COLUMN {n} DOUBLE[]')
    for n in ('fwhm_cwfs_arcsec', 'elevation_deg', 'rotator_angle_deg'):
        if n not in have_os:
            con.execute(f'ALTER TABLE optical_state ADD COLUMN {n} DOUBLE')
    con.execute("""
        CREATE TABLE IF NOT EXISTS fam_variant (
          fam_variant_id   VARCHAR PRIMARY KEY,
          param_set        VARCHAR,     -- Butler collection + processing variant
          intrinsic_route  VARCHAR,     -- 'batoid' | 'miw'
          intrinsic_ref    VARCHAR,     -- MIW build name (mi_name), or the OFC config version
          prefix           VARCHAR,     -- DZ-fit column prefix: 'z1toz6' | 'z1toz3'
          k_min            INTEGER,     -- focal (field) Zernike order range
          k_max            INTEGER,
          pupil_j          INTEGER[],   -- canonical nollIndices, from the visits sidecar
          scheme           VARCHAR,     -- '50_34' | '22_12'
          n_dof            INTEGER,
          n_modes          INTEGER,
          fits_path        VARCHAR,     -- provenance: which fits.parquet was read
          created_at       TIMESTAMP,
          notes            VARCHAR
        )""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS fam_dz (
          visit_id        BIGINT,      -- the EXTRA-focal member, i.e. fits.parquet's own visit
          fam_variant_id  VARCHAR,
          day_obs         INTEGER,
          seq_num         INTEGER,     -- extra-focal member
          intra_seq_num   INTEGER,     -- seq_num - 1
          acq_seq_num     INTEGER,     -- seq_num + 1, the in-focus member of the triplet
          acq_visit_id    BIGINT,      -- so the join to optical_state is a key lookup
          dz_coeff        DOUBLE[],    -- DZ(k,j) in kj_grid order, um of wavefront
          dz_coeff_err    DOUBLE[],    -- formal errors, um of wavefront
          v_modes         DOUBLE[],    -- projected from dz_coeff, length n_modes, dimensionless
          dof             DOUBLE[],    -- length n_dof, um / deg
          n_modes         INTEGER,
          n_donuts        INTEGER,
          bad_fit         BOOLEAN,
          quality_pass    BOOLEAN,
          computed_at     TIMESTAMP,
          PRIMARY KEY (visit_id, fam_variant_id)
        )""")
    # Quadratic-in-radius M1M3 thermal terms. A separate table rather than more
    # visit_telemetry columns: the reduction is a per-population fit with its own diagnostics
    # (formal error, residual scatter, sensor count) that only mean something together, and a
    # study asking whether the quadratic beats the existing linear gradients wants those
    # diagnostics beside the coefficient rather than three bare columns on the spine.
    con.execute("""
        CREATE TABLE IF NOT EXISTS m1m3_thermal_r2 (
          visit_id              BIGINT PRIMARY KEY,
          day_obs               INTEGER,
          seq_num               INTEGER,
          m1m3_r2_coeff_c       DOUBLE,   -- deg C per unit normalized r^2 amplitude
          m1m3_r2_coeff_c_err   DOUBLE,
          m1m3_r_coeff_c_per_m  DOUBLE,   -- deg C/m, linear ramp fitted beside the quadratic
          m1m3_rms_c            DOUBLE,   -- deg C, residual scatter of the fit
          m1m3_n_sensors        INTEGER,  -- dimensionless (thermocouples used)
          m1m3_mean_temp_c      DOUBLE,   -- deg C, bulk glass temperature
          m1m3_std_temp_c       DOUBLE,   -- deg C, sensor-to-sensor scatter about a flat field
          m1m3_range_temp_c     DOUBLE,   -- deg C, max minus min over the thermocouples
          m1_r2_coeff_c         DOUBLE,
          m1_r2_coeff_c_err     DOUBLE,
          m1_r_coeff_c_per_m    DOUBLE,
          m1_rms_c              DOUBLE,
          m1_n_sensors          INTEGER,
          m1_mean_temp_c        DOUBLE,
          m1_std_temp_c         DOUBLE,
          m1_range_temp_c       DOUBLE,
          m3_r2_coeff_c         DOUBLE,
          m3_r2_coeff_c_err     DOUBLE,
          m3_r_coeff_c_per_m    DOUBLE,
          m3_rms_c              DOUBLE,
          m3_n_sensors          INTEGER,
          m3_mean_temp_c        DOUBLE,
          m3_std_temp_c         DOUBLE,
          m3_range_temp_c       DOUBLE,
          computed_at           TIMESTAMP
        )""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS column_coverage (
          column_name    VARCHAR PRIMARY KEY,
          group_name     VARCHAR,
          source         VARCHAR,
          units          VARCHAR,
          first_day_obs  INTEGER,
          last_day_obs   INTEGER,
          n_non_null     BIGINT,
          updated_at     TIMESTAMP
        )""")
    con.execute("""
        CREATE TABLE IF NOT EXISTS fetch_log (
          day_obs      INTEGER,
          group_name   VARCHAR,
          status       VARCHAR,     -- 'ok' | 'empty' | 'error'
          n_rows       INTEGER,
          error        VARCHAR,
          attempted_at TIMESTAMP,
          git_commit   VARCHAR,     -- rubin-work commit of the fetch; '+dirty' if modified
          PRIMARY KEY (day_obs, group_name)
        )""")
    # Additive: provenance added in phase 3c. Rows fetched before it stay NULL, since
    # their commit was never recorded.
    have_fl = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'fetch_log'").fetchall()}
    if 'git_commit' not in have_fl:
        con.execute('ALTER TABLE fetch_log ADD COLUMN git_commit VARCHAR')
    # Additive migration for m1m3_thermal_r2, as for visit_telemetry: the bulk glass
    # temperature columns were added after the table was first built.
    have_r2 = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'm1m3_thermal_r2'").fetchall()}
    for _c in R2_TABLE_COLS:
        if _c not in have_r2:
            con.execute(f'ALTER TABLE m1m3_thermal_r2 ADD COLUMN {_c} '
                        + ('INTEGER' if _c.endswith('_n_sensors') else 'DOUBLE'))

    con.execute('CREATE INDEX IF NOT EXISTS vt_day_obs ON visit_telemetry (day_obs)')
    con.execute('CREATE INDEX IF NOT EXISTS r2_day_obs ON m1m3_thermal_r2 (day_obs)')
    con.execute('CREATE INDEX IF NOT EXISTS os_variant ON optical_state (variant_id)')
    con.execute('CREATE INDEX IF NOT EXISTS fd_variant ON fam_dz (fam_variant_id)')
    con.execute('CREATE INDEX IF NOT EXISTS fd_day_obs ON fam_dz (day_obs)')
    con.execute('CREATE INDEX IF NOT EXISTS fd_acq ON fam_dz (acq_visit_id)')
    _create_guider_streak_tables(con)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def upsert_visits(con, df, group=None):
    """Insert or update one group's columns for a set of visits.

    Only the identity block and `group`'s own columns are written, so a later group's
    pass over the same visits leaves this group's values intact.

    Parameters
    ----------
    con : `duckdb.DuckDBPyConnection`
        Writable connection.
    df : `pandas.DataFrame`
        Must carry `visit_id` and the identity columns; any of `group`'s columns that are
        absent are written as NULL.
    group : `str`, optional
        A key of `GROUPS`. Omit to write the identity block alone, which establishes the
        night's rows without touching any group's columns — use this before the group
        passes so a night exists even if every fetch fails.

    Returns
    -------
    n : `int`
        Rows written.
    """
    ident = [c[0] for c in IDENTITY]
    gcols = [] if group is None else [c[0] for c in group_columns(group)]
    cols = ident + [c for c in gcols if c not in ident]
    out = pd.DataFrame({c: (df[c] if c in df.columns else np.nan) for c in cols})
    if out.empty:
        return 0
    # Object columns of all-NaN confuse the DuckDB type inference; force the declared type.
    types = {n: t for n, t, _u, _s in all_columns()}
    for c in cols:
        if types.get(c) in ('DOUBLE', 'INTEGER', 'BIGINT'):
            out[c] = pd.to_numeric(out[c], errors='coerce')
        elif types.get(c) == 'VARCHAR':
            out[c] = out[c].astype('object').where(out[c].notna(), None)
    updates = ', '.join(f'{c} = excluded.{c}' for c in cols if c != 'visit_id')
    con.register('_upsert_src', out)
    con.execute(f'INSERT INTO visit_telemetry ({", ".join(cols)}) '
                f'SELECT {", ".join(cols)} FROM _upsert_src '
                f'ON CONFLICT (visit_id) DO UPDATE SET {updates}')
    con.unregister('_upsert_src')
    return len(out)


@functools.lru_cache(maxsize=1)
def _code_commit():
    """The rubin-work commit, with ``+dirty`` when tracked files are modified, or `None`."""
    from ..manifest import git_state

    commit, dirty = git_state()
    if commit is None:
        return None
    return commit + ('+dirty' if dirty else '')


def log_fetch(con, day_obs, group, status, n_rows=0, error=None):
    """Record the outcome of one ``(day_obs, group)`` fetch in `fetch_log`.

    The row carries the fetch time (``attempted_at``, UTC) and the code commit
    (``git_commit``), the provenance plan section 6 asks for.
    """
    con.execute(
        'INSERT INTO fetch_log (day_obs, group_name, status, n_rows, error, attempted_at, '
        'git_commit) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (day_obs, group_name) '
        'DO UPDATE SET status = excluded.status, n_rows = excluded.n_rows, '
        'error = excluded.error, attempted_at = excluded.attempted_at, '
        'git_commit = excluded.git_commit',
        [int(day_obs), group, status, int(n_rows), error,
         datetime.now(timezone.utc), _code_commit()])


def done_pairs(con, status=('ok', 'empty')):
    """``(day_obs, group)`` pairs already recorded with one of `status`.

    Returns
    -------
    pairs : `set` [`tuple`]
        Used by the builder's ``--resume`` to skip work already done.
    """
    q = ', '.join('?' for _ in status)
    rows = con.execute(f'SELECT day_obs, group_name FROM fetch_log '
                       f'WHERE status IN ({q})', list(status)).fetchall()
    return {(int(d), g) for d, g in rows}


def refresh_coverage(con):
    """Rebuild `column_coverage` from the data now in `visit_telemetry`.

    For every column this records the first and last `day_obs` carrying a non-NULL value
    and the non-NULL count, so a reader can tell a quantity that was not yet deployed at
    a given epoch from one whose fetch failed from one that is genuinely NaN.

    Returns
    -------
    n : `int`
        Columns described.
    """
    owner = {}
    for g in GROUP_ORDER:
        for n, _t, _u, _s in GROUPS[g]:
            owner.setdefault(n, g)
    specs = all_columns()
    rows = []
    now = datetime.now(timezone.utc)
    for name, _t, units, source in specs:
        if name == 'visit_id':
            continue
        r = con.execute(
            f'SELECT MIN(day_obs), MAX(day_obs), COUNT({name}) '
            f'FROM visit_telemetry WHERE {name} IS NOT NULL').fetchone()
        rows.append((name, owner.get(name, 'identity'), source, units,
                     None if r[0] is None else int(r[0]),
                     None if r[1] is None else int(r[1]),
                     int(r[2] or 0), now))
    con.execute('DELETE FROM column_coverage')
    con.executemany(
        'INSERT INTO column_coverage (column_name, group_name, source, units, '
        'first_day_obs, last_day_obs, n_non_null, updated_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?)', rows)
    return len(rows)


# ---------------------------------------------------------------------------
# Optical-state variants
# ---------------------------------------------------------------------------
def variant_id(scheme, intrinsic_route, opd_version):
    """Canonical variant name, e.g. ``v50_34__batoid__consdb_v1``.

    Parameters
    ----------
    scheme : `str`
        ``'22_12'`` or ``'50_34'`` — the degree-of-freedom (DOF) count and the number of
        retained v-modes.
    intrinsic_route : `str`
        ``'batoid'`` or ``'miw'``.
    opd_version : `str`
        Tag for the measured-OPD provenance, e.g. ``'consdb_v1'``. A reprocessing of the
        measured Zernikes becomes a new value here, so old and new coexist.

    Returns
    -------
    vid : `str`
    """
    return f'v{scheme}__{intrinsic_route}__{opd_version}'


def register_variant(con, scheme, intrinsic_route, opd_version, n_dof, n_modes,
                     intrinsic_ref=None, opd_source='consdb_ccdvisit1_quicklook',
                     ofc_config_version='v13', notes=None):
    """Register a variant in `state_variant`, returning its `variant_id`.

    Idempotent: re-registering an existing variant updates its descriptive fields and
    leaves its `optical_state` rows untouched.
    """
    vid = variant_id(scheme, intrinsic_route, opd_version)
    con.execute(
        'INSERT INTO state_variant (variant_id, scheme, n_dof, n_modes, '
        'intrinsic_route, intrinsic_ref, opd_source, opd_version, '
        'ofc_config_version, created_at, notes) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) '
        'ON CONFLICT (variant_id) DO UPDATE SET scheme = excluded.scheme, '
        'n_dof = excluded.n_dof, n_modes = excluded.n_modes, '
        'intrinsic_route = excluded.intrinsic_route, '
        'intrinsic_ref = excluded.intrinsic_ref, opd_source = excluded.opd_source, '
        'opd_version = excluded.opd_version, '
        'ofc_config_version = excluded.ofc_config_version, notes = excluded.notes',
        [vid, scheme, int(n_dof), int(n_modes), intrinsic_route, intrinsic_ref,
         opd_source, opd_version, ofc_config_version,
         datetime.now(timezone.utc), notes])
    return vid


def upsert_optical_state(con, vid, visit_ids, v_modes, dof, resid_rms_um=None, ok=None,
                         v_modes_lut=None, v_modes_trim=None, v_modes_olr=None,
                         dof_olr=None, fwhm_cwfs_arcsec=None, elevation_deg=None,
                         rotator_angle_deg=None):
    """Write one variant's recovered state for a set of visits.

    Parameters
    ----------
    con : `duckdb.DuckDBPyConnection`
        Writable connection.
    vid : `str`
        Variant id, already registered via `register_variant`.
    visit_ids : `array_like` [`int`]
        Length n.
    v_modes : `numpy.ndarray`
        Measured optical state, shape (n, n_modes) [dimensionless v-mode amplitudes].
    dof : `numpy.ndarray`
        Shape (n, 50), µm and deg.
    resid_rms_um : `array_like` [`float`], optional
        Per-visit recovery residual, µm of wavefront.
    ok : `array_like` [`bool`], optional
        False where the recovery was under-determined or NaN-poisoned. Defaults to rows
        whose v-modes are all finite.
    v_modes_lut : `numpy.ndarray`, optional
        Hexapod look-up-table (LUT) commanded state projected in this variant's scheme,
        shape (n, n_modes) [dimensionless]. NULL where not supplied.
    v_modes_trim : `numpy.ndarray`, optional
        Trim commanded state in the same scheme and units.
    v_modes_olr : `numpy.ndarray`, optional
        Open-loop v-modes, ``(n, n_modes)`` [dimensionless] — the state that would have
        been present with the loop open, ``Deviation - Trim``.
    dof_olr : `numpy.ndarray`, optional
        Open-loop DOF, ``(n, 50)`` [µm, deg], same sign convention.
    fwhm_cwfs_arcsec : `array_like` [`float`], optional
        PSF FWHM contribution of the residual wavefront left by this scheme's correction,
        median over the **four corner sensors** [arcsec].
    elevation_deg : `array_like` [`float`], optional
        Telescope elevation [deg], ConsDB ``exposure.altitude``.
    rotator_angle_deg : `array_like` [`float`], optional
        Camera rotator angle [deg], ConsDB ``visit1_quicklook.physical_rotator_angle``.

    Returns
    -------
    n : `int`
        Rows written.

    Notes
    -----
    **The four hexapod tilt entries of ``dof`` and ``dof_olr`` are in deg, not arcsec**
    — DOF 3, 4 (M2 hexapod rx, ry) and 8, 9 (camera hexapod rx, ry). That is the unit the
    shipped normalization weights use, so the allowed range `r_j` is 0.12 deg for M2 and
    0.24 deg for the camera. `lsst.ts.intrinsic.wavefront.ofc_svd.DOF_UNITS_50` labels the
    same entries arcsec, so a comparison against anything built on that convention — the
    bounce-test results in particular — must scale these four by 3600 arcsec/deg. The other
    46 entries are µm in both conventions.

    All v-mode terms are stored in the variant's own scheme, so an analysis forming
    ``LUT + Trim - measured`` never mixes projection bases. `ok` describes the measured
    recovery only; the commanded terms are NULL rather than false when unavailable.

    ``elevation_deg`` and ``rotator_angle_deg`` are properties of the visit rather than of
    the variant, so they carry the same value in every variant's row for a given visit.
    They are stored here, not in `visit_telemetry`, because they come from ConsDB alongside
    the wavefront rather than from the Engineering Facility Database.

    Two sign conventions coexist and must not be confused. ``dof`` and ``v_modes`` are the
    deviation-recovered state; ``dof_olr`` and ``v_modes_olr`` are the **open-loop** state
    ``Deviation - Trim``. The visit's *optical state* is ``Trim - Deviation``, the
    negative of the stored OLR columns. See `aos/code/open_loop.py`.

    ``fwhm_cwfs_arcsec`` is a median over the four corner wavefront sensors, **not** over
    the focal plane, because four corners do not determine a Double Zernike field. It is
    therefore not comparable with any `aos_fwhm.fp_fwhm` number, which medians a DZ field
    over a focal-plane grid to 1.75 deg.

    ``resid_rms_um`` means different things per variant — the subspace residual for the
    truncated schemes, the achieved residual for the range-bounded one. The variant's
    `state_variant.notes` records which.
    """
    v_modes = np.atleast_2d(np.asarray(v_modes, float))
    dof = np.atleast_2d(np.asarray(dof, float))
    visit_ids = np.asarray(visit_ids).astype('int64')
    n, n_modes = v_modes.shape
    if len(visit_ids) != n or len(dof) != n:
        raise ValueError(f'length mismatch: {len(visit_ids)} visit_ids, {n} v_modes '
                         f'rows, {len(dof)} dof rows')

    def _opt(a, name):
        """Validate an optional (n, n_modes) block, returning a list of row values."""
        if a is None:
            return [None] * n
        a = np.atleast_2d(np.asarray(a, float))
        if a.shape != (n, n_modes):
            raise ValueError(f'{name} has shape {a.shape}, expected {(n, n_modes)}; the '
                             f'commanded terms must be projected in the same scheme as the '
                             f'measured state')
        return [a[i].tolist() for i in range(n)]

    lut_rows = _opt(v_modes_lut, 'v_modes_lut')
    trim_rows = _opt(v_modes_trim, 'v_modes_trim')
    olr_rows = _opt(v_modes_olr, 'v_modes_olr')
    if dof_olr is None:
        dof_olr_rows = [None] * n
    else:
        d_olr = np.atleast_2d(np.asarray(dof_olr, float))
        if d_olr.shape != (n, 50):
            raise ValueError(f'dof_olr has shape {d_olr.shape}, expected {(n, 50)}')
        dof_olr_rows = [d_olr[i].tolist() for i in range(n)]
    def _scalar(a, name):
        """Validate an optional per-visit scalar, NULL where non-finite."""
        if a is None:
            return [None] * n
        v = np.asarray(a, float).ravel()
        if len(v) != n:
            raise ValueError(f'{name} has {len(v)} values, expected {n}')
        return [None if not np.isfinite(x) else float(x) for x in v]

    fwhm_rows = _scalar(fwhm_cwfs_arcsec, 'fwhm_cwfs_arcsec')
    elev_rows = _scalar(elevation_deg, 'elevation_deg')
    rot_rows = _scalar(rotator_angle_deg, 'rotator_angle_deg')
    if ok is None:
        ok = np.isfinite(v_modes).all(axis=1)
    if resid_rms_um is None:
        resid_rms_um = np.full(n, np.nan)
    now = datetime.now(timezone.utc)
    rows = [(int(visit_ids[i]), vid, v_modes[i].tolist(), lut_rows[i], trim_rows[i],
             dof[i].tolist(), int(n_modes), float(resid_rms_um[i]), bool(ok[i]), now,
             olr_rows[i], dof_olr_rows[i], fwhm_rows[i], elev_rows[i], rot_rows[i])
            for i in range(n)]
    con.executemany(
        'INSERT INTO optical_state (visit_id, variant_id, v_modes, v_modes_lut, '
        'v_modes_trim, dof, n_modes, resid_rms_um, ok, computed_at, v_modes_olr, '
        'dof_olr, fwhm_cwfs_arcsec, elevation_deg, rotator_angle_deg) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) '
        'ON CONFLICT (visit_id, variant_id) DO UPDATE SET v_modes = excluded.v_modes, '
        'v_modes_lut = excluded.v_modes_lut, v_modes_trim = excluded.v_modes_trim, '
        'dof = excluded.dof, n_modes = excluded.n_modes, '
        'resid_rms_um = excluded.resid_rms_um, ok = excluded.ok, '
        'computed_at = excluded.computed_at, v_modes_olr = excluded.v_modes_olr, '
        'dof_olr = excluded.dof_olr, '
        'fwhm_cwfs_arcsec = excluded.fwhm_cwfs_arcsec, '
        'elevation_deg = excluded.elevation_deg, '
        'rotator_angle_deg = excluded.rotator_angle_deg', rows)
    return n


def fam_variant_id(param_set, intrinsic_route, prefix, scheme):
    """Canonical FAM-fit variant name, e.g. ``fam__<param_set>__batoid__z1toz6__50_34``.

    Parameters
    ----------
    param_set : `str`
        Butler collection paired with a processing variant, as used in ``aos/output/``.
    intrinsic_route : `str`
        ``'batoid'`` for the design intrinsic, ``'miw'`` for a Measured Intrinsic Wavefront
        build.
    prefix : `str`
        Double Zernike (DZ) fit column prefix in ``fits.parquet`` — ``'z1toz6'`` or
        ``'z1toz3'``, which fixes the focal (field) Zernike orders the fit spans.
    scheme : `str`
        Degree-of-freedom (DOF) and v-mode counts, ``'50_34'`` or ``'22_12'``.

    Returns
    -------
    fvid : `str`
    """
    return f'fam__{param_set}__{intrinsic_route}__{prefix}__{scheme}'


def register_fam_variant(con, param_set, intrinsic_route, prefix, scheme, k_min, k_max,
                         pupil_j, n_dof, n_modes, intrinsic_ref=None, fits_path=None,
                         notes=None):
    """Register a FAM Double Zernike (DZ) fit variant in `fam_variant`.

    Parameters
    ----------
    con : `duckdb.DuckDBPyConnection`
        Writable connection.
    param_set, intrinsic_route, prefix, scheme
        As in `fam_variant_id`.
    k_min, k_max : `int`
        Inclusive range of focal (field) Zernike orders the DZ fit spans.
    pupil_j : `array_like` [`int`]
        Canonical pupil Noll indices, read from ``visits.parquet``'s ``nollIndices``.
    n_dof, n_modes : `int`
        Optical Feedback Control (OFC) degrees of freedom and retained v-modes.
    intrinsic_ref : `str`, optional
        MIW build name for ``intrinsic_route='miw'``, or the OFC config version.
    fits_path : `str`, optional
        The ``fits.parquet`` that was read, kept as provenance.
    notes : `str`, optional

    Returns
    -------
    fvid : `str`
        The variant id.

    Notes
    -----
    Idempotent, as `register_variant`: re-registering updates the descriptive fields and
    leaves the `fam_dz` rows untouched.
    """
    fvid = fam_variant_id(param_set, intrinsic_route, prefix, scheme)
    con.execute(
        'INSERT INTO fam_variant (fam_variant_id, param_set, intrinsic_route, '
        'intrinsic_ref, prefix, k_min, k_max, pupil_j, scheme, n_dof, n_modes, '
        'fits_path, created_at, notes) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) '
        'ON CONFLICT (fam_variant_id) DO UPDATE SET param_set = excluded.param_set, '
        'intrinsic_route = excluded.intrinsic_route, '
        'intrinsic_ref = excluded.intrinsic_ref, prefix = excluded.prefix, '
        'k_min = excluded.k_min, k_max = excluded.k_max, pupil_j = excluded.pupil_j, '
        'scheme = excluded.scheme, n_dof = excluded.n_dof, n_modes = excluded.n_modes, '
        'fits_path = excluded.fits_path, notes = excluded.notes',
        [fvid, param_set, intrinsic_route, intrinsic_ref, prefix, int(k_min), int(k_max),
         [int(j) for j in pupil_j], scheme, int(n_dof), int(n_modes),
         str(fits_path) if fits_path is not None else None,
         datetime.now(timezone.utc), notes])
    return fvid


def upsert_fam_dz(con, fvid, df, dz_coeff, v_modes, dof, dz_coeff_err=None):
    """Write one FAM variant's per-pair Double Zernike (DZ) fit and its projection.

    Parameters
    ----------
    con : `duckdb.DuckDBPyConnection`
        Writable connection.
    fvid : `str`
        FAM variant id, already registered via `register_fam_variant`.
    df : `pandas.DataFrame`
        One row per FAM extra/intra-focal pair, carrying `visit_id`, `day_obs`, `seq_num`
        and optionally `n_donuts`, `bad_fit` and `quality_pass`. The `seq_num` is the
        **extra-focal** member, so `intra_seq_num` and `acq_seq_num` are derived as
        ``seq_num - 1`` and ``seq_num + 1``.
    dz_coeff : `numpy.ndarray`
        Shape (n, n_kj), DZ coefficients in ``kj_grid`` order [µm of wavefront].
    v_modes : `numpy.ndarray`
        Shape (n, n_modes), projected from `dz_coeff` [dimensionless amplitudes].
    dof : `numpy.ndarray`
        Shape (n, n_dof) [µm and deg].
    dz_coeff_err : `numpy.ndarray`, optional
        Formal errors matching `dz_coeff` [µm of wavefront]. NULL where not supplied.

    Returns
    -------
    n : `int`
        Rows written.

    Notes
    -----
    `dz_coeff` column order is the variant's ``kj_grid`` — recoverable from `fam_variant`'s
    `k_min`, `k_max` and `pupil_j` — so the array is never indexed by hand; use the
    `fam_dz` reader's ``wide=True`` expansion instead.

    The triplet is ordered intra-focal, extra-focal, in-focus `acq` in ascending `seq_num`,
    so the in-focus member is ``seq_num + 1`` and `acq_visit_id` is formed from it by the
    ``day_obs * 100000 + seq_num`` visit-id convention.
    """
    dz_coeff = np.atleast_2d(np.asarray(dz_coeff, float))
    v_modes = np.atleast_2d(np.asarray(v_modes, float))
    dof = np.atleast_2d(np.asarray(dof, float))
    n, n_modes = v_modes.shape
    if not (len(df) == n == len(dz_coeff) == len(dof)):
        raise ValueError(f'length mismatch: {len(df)} df rows, {len(dz_coeff)} dz_coeff, '
                         f'{n} v_modes, {len(dof)} dof')
    if dz_coeff_err is None:
        err_rows = [None] * n
    else:
        e = np.atleast_2d(np.asarray(dz_coeff_err, float))
        if e.shape != dz_coeff.shape:
            raise ValueError(f'dz_coeff_err has shape {e.shape}, expected '
                             f'{dz_coeff.shape}')
        err_rows = [e[i].tolist() for i in range(n)]

    day_obs = np.asarray(df['day_obs']).astype('int64')
    seq = np.asarray(df['seq_num']).astype('int64')
    vid = np.asarray(df['visit_id']).astype('int64')
    acq_seq = seq + 1
    acq_vid = day_obs * 100000 + acq_seq

    def _col(name, default, cast):
        if name not in df.columns:
            return [default] * n
        return [cast(v) for v in np.asarray(df[name])]

    n_donuts = _col('n_donuts', None, lambda v: None if v is None else int(v))
    bad_fit = _col('bad_fit', None, lambda v: None if v is None else bool(v))
    q_pass = _col('quality_pass', None, lambda v: None if v is None else bool(v))

    now = datetime.now(timezone.utc)
    rows = [(int(vid[i]), fvid, int(day_obs[i]), int(seq[i]), int(seq[i] - 1),
             int(acq_seq[i]), int(acq_vid[i]), dz_coeff[i].tolist(), err_rows[i],
             v_modes[i].tolist(), dof[i].tolist(), int(n_modes), n_donuts[i],
             bad_fit[i], q_pass[i], now) for i in range(n)]
    con.executemany(
        'INSERT INTO fam_dz (visit_id, fam_variant_id, day_obs, seq_num, intra_seq_num, '
        'acq_seq_num, acq_visit_id, dz_coeff, dz_coeff_err, v_modes, dof, n_modes, '
        'n_donuts, bad_fit, quality_pass, computed_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) '
        'ON CONFLICT (visit_id, fam_variant_id) DO UPDATE SET '
        'day_obs = excluded.day_obs, seq_num = excluded.seq_num, '
        'intra_seq_num = excluded.intra_seq_num, acq_seq_num = excluded.acq_seq_num, '
        'acq_visit_id = excluded.acq_visit_id, dz_coeff = excluded.dz_coeff, '
        'dz_coeff_err = excluded.dz_coeff_err, v_modes = excluded.v_modes, '
        'dof = excluded.dof, n_modes = excluded.n_modes, '
        'n_donuts = excluded.n_donuts, bad_fit = excluded.bad_fit, '
        'quality_pass = excluded.quality_pass, computed_at = excluded.computed_at', rows)
    return n


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def _day_obs_clause(day_obs_range, col='day_obs'):
    if day_obs_range is None:
        return '', []
    lo, hi = day_obs_range
    parts, params = [], []
    if lo is not None:
        parts.append(f'{col} >= ?')
        params.append(int(lo))
    if hi is not None:
        parts.append(f'{col} <= ?')
        params.append(int(hi))
    return (' WHERE ' + ' AND '.join(parts)) if parts else '', params


def visits(day_obs_range=None, columns=None, con=None, db_path=None):
    """Read `visit_telemetry` — the EFD and value-added columns.

    Parameters
    ----------
    day_obs_range : `tuple`, optional
        ``(first, last)`` inclusive; either may be None for an open end.
    columns : `iterable` [`str`], optional
        Columns to read. Defaults to all. The identity block is always included.
    con : `duckdb.DuckDBPyConnection`, optional
        Existing connection; one is opened read-only if omitted.
    db_path : `str` or `pathlib.Path`, optional
        Database file, when `con` is omitted.

    Returns
    -------
    df : `pandas.DataFrame`
        One row per exposure, ordered by `day_obs`, `seq_num`.

    Notes
    -----
    ConsDB metadata — band, image type, science program, pointing, transformed-EFD
    temperatures and wind — is deliberately **not** stored here. Attach it with
    `join_consdb`.
    """
    own = con is None
    con = con or open_db(db_path, readonly=True)
    try:
        if columns is None:
            sel = '*'
        else:
            want = [c[0] for c in IDENTITY] + [c for c in columns
                                               if c not in {i[0] for i in IDENTITY}]
            sel = ', '.join(want)
        where, params = _day_obs_clause(day_obs_range)
        return con.execute(f'SELECT {sel} FROM visit_telemetry{where} '
                           f'ORDER BY day_obs, seq_num', params).df()
    finally:
        if own:
            con.close()


#: Coefficient / diagnostic columns of `m1m3_thermal_r2`, excluding the identity block.
#: The order must match the table's column order: `upsert_m1m3_thermal_r2` builds a
#: positional ``INSERT ... SELECT``, so a suffix added here must be added to the DDL in
#: `create_schema` at the same place within each population's block.
R2_TABLE_COLS = tuple(
    f'{p}_{suffix}' for p in ('m1m3', 'm1', 'm3')
    for suffix in ('r2_coeff_c', 'r2_coeff_c_err', 'r_coeff_c_per_m', 'rms_c', 'n_sensors',
                   'mean_temp_c', 'std_temp_c', 'range_temp_c'))


def upsert_m1m3_thermal_r2(con, df):
    """Insert or replace quadratic M1M3 thermal terms for a set of visits.

    Parameters
    ----------
    con : `duckdb.DuckDBPyConnection`
        Writable connection.
    df : `pandas.DataFrame`
        Must carry ``visit_id``, ``day_obs``, ``seq_num`` and the columns of
        `R2_TABLE_COLS`; any missing coefficient column is written as NULL.

    Returns
    -------
    n : `int`
        Rows written.
    """
    if df is None or not len(df):
        return 0
    cols = ['visit_id', 'day_obs', 'seq_num'] + list(R2_TABLE_COLS)
    out = pd.DataFrame({c: (df[c] if c in df.columns else np.nan) for c in cols})
    out['computed_at'] = pd.Timestamp.utcnow().tz_localize(None)
    con.register('_r2_tmp', out)
    con.execute('DELETE FROM m1m3_thermal_r2 WHERE visit_id IN '
                '(SELECT visit_id FROM _r2_tmp)')
    # Name the target columns explicitly. A bare ``INSERT ... SELECT`` matches by position,
    # and an additive migration appends new columns after ``computed_at``, so the physical
    # order of a migrated table is not the DDL order.
    named = cols + ['computed_at']
    con.execute(f'INSERT INTO m1m3_thermal_r2 ({", ".join(named)}) SELECT '
                + ', '.join(named) + ' FROM _r2_tmp')
    con.unregister('_r2_tmp')
    return len(out)


def m1m3_thermal_r2(day_obs_range=None, columns=None, con=None, db_path=None):
    """Read the quadratic-in-radius M1M3 thermal terms.

    Parameters
    ----------
    day_obs_range : `tuple`, optional
        ``(first, last)`` inclusive; either may be None for an open end.
    columns : `iterable` [`str`], optional
        Coefficient columns to read, from `R2_TABLE_COLS`. Defaults to all. ``visit_id``,
        ``day_obs`` and ``seq_num`` are always included.
    con : `duckdb.DuckDBPyConnection`, optional
        Existing connection; one is opened read-only if omitted.
    db_path : `str` or `pathlib.Path`, optional
        Database file, when `con` is omitted.

    Returns
    -------
    df : `pandas.DataFrame`
        One row per exposure that has a fit, ordered by ``day_obs``, ``seq_num``. The three
        coefficient columns are in °C per unit normalized quadratic amplitude; see
        `m1m3_thermal_r2.py` for what the normalization is and how to convert to °C/m².

    Notes
    -----
    Join to `visits` on ``visit_id``. The coefficient is the radial curvature the constant,
    linear and depth terms of the same fit cannot express, so it is **not** a replacement for
    ``m1m3_radial_gradient_c_per_m`` -- the two answer different questions and the study
    compares them rather than substituting one for the other.
    """
    own = con is None
    con = con or open_db(db_path, readonly=True)
    try:
        want = ['visit_id', 'day_obs', 'seq_num']
        want += [c for c in (columns if columns is not None else R2_TABLE_COLS)
                 if c not in want]
        where, params = _day_obs_clause(day_obs_range)
        return con.execute(f'SELECT {", ".join(want)} FROM m1m3_thermal_r2{where} '
                           f'ORDER BY day_obs, seq_num', params).df()
    finally:
        if own:
            con.close()


def variants(con=None, db_path=None):
    """The `state_variant` registry as a DataFrame."""
    own = con is None
    con = con or open_db(db_path, readonly=True)
    try:
        return con.execute('SELECT * FROM state_variant ORDER BY variant_id').df()
    finally:
        if own:
            con.close()


def optical_state(variant, day_obs_range=None, wide=True, ok_only=True,
                  con=None, db_path=None):
    """Read one optical-state variant.

    Parameters
    ----------
    variant : `str`
        Variant id — **required**. There is deliberately no default: `optical_state` is a
        long table, and a forgotten variant filter would silently multiply the sample by
        the number of variants.
    day_obs_range : `tuple`, optional
        ``(first, last)`` inclusive.
    wide : `bool`, optional
        Expand the list columns into scalars (the default): `v_modes` into ``v1..vN``,
        `dof` into ``dof0..dof49``, and — where they were stored — `v_modes_lut` and
        `v_modes_trim` into ``v1_lut..vN_lut`` and ``v1_trim..vN_trim``.
    ok_only : `bool`, optional
        Keep only rows whose recovery succeeded (the default).
    con, db_path
        As in `visits`.

    Returns
    -------
    df : `pandas.DataFrame`
        One row per visit, with `visit_id`, `day_obs`, `seq_num`, the measured v-mode
        amplitudes (dimensionless), the commanded hexapod-LUT and Trim v-mode amplitudes
        (dimensionless) where present, and the recovered DOF in µm and deg.

    Raises
    ------
    KeyError
        If `variant` is not registered in `state_variant`.

    Notes
    -----
    The ``_lut`` and ``_trim`` columns are absent for variants built before the commanded
    terms were stored. When present they are projected in the variant's own scheme, so
    `v1 - v1_lut - v1_trim` mixes no bases; see `upsert_optical_state`.

    The ``_olr`` columns (``v1_olr``…, ``dof0_olr``…) are the **open-loop** state
    ``Deviation - Trim``; the visit's optical state is their negative. ``fwhm_cwfs_arcsec``
    is a median over the four corner sensors, not the focal plane. Both are absent for
    variants built before item 2 added them.
    """
    own = con is None
    con = con or open_db(db_path, readonly=True)
    try:
        known = [r[0] for r in con.execute(
            'SELECT variant_id FROM state_variant').fetchall()]
        if variant not in known:
            raise KeyError(f'variant {variant!r} is not registered; '
                           f'known variants: {known or "(none)"}')
        where, params = _day_obs_clause(day_obs_range, 'v.day_obs')
        clause = where or ' WHERE TRUE'
        if ok_only:
            clause += ' AND s.ok'
        df = con.execute(
            'SELECT s.visit_id, v.day_obs, v.seq_num, s.v_modes, s.v_modes_lut, '
            's.v_modes_trim, s.v_modes_olr, s.dof, s.dof_olr, s.n_modes, '
            's.fwhm_cwfs_arcsec, s.elevation_deg, s.rotator_angle_deg, '
            's.resid_rms_um, s.ok FROM optical_state s '
            'JOIN visit_telemetry v USING (visit_id) '
            f'{clause} AND s.variant_id = ? ORDER BY v.day_obs, v.seq_num',
            params + [variant]).df()
    finally:
        if own:
            con.close()
    if not wide or df.empty:
        return df
    nm = int(df['n_modes'].iloc[0])
    vm = np.vstack([np.asarray(x, float) for x in df['v_modes']])
    dd = np.vstack([np.asarray(x, float) for x in df['dof']])
    for j in range(nm):
        df[f'v{j + 1}'] = vm[:, j]
    for j in range(dd.shape[1]):
        df[f'dof{j}'] = dd[:, j]
    # The commanded terms are NULL for variants built before they were stored, so expand them
    # only where present and leave the columns absent otherwise rather than fabricating NaNs
    # that would look like a failed projection.
    for src, tag in (('v_modes_lut', 'lut'), ('v_modes_trim', 'trim'),
                     ('v_modes_olr', 'olr')):
        present = df[src].notna()
        if not present.any():
            continue
        arr = np.full((len(df), nm), np.nan)
        arr[present.to_numpy()] = np.vstack(
            [np.asarray(x, float) for x in df.loc[present, src]])
        for j in range(nm):
            df[f'v{j + 1}_{tag}'] = arr[:, j]
    present = df['dof_olr'].notna()
    if present.any():
        arr = np.full((len(df), 50), np.nan)
        arr[present.to_numpy()] = np.vstack(
            [np.asarray(x, float) for x in df.loc[present, 'dof_olr']])
        for j in range(50):
            df[f'dof{j}_olr'] = arr[:, j]
    return df.drop(columns=['v_modes', 'v_modes_lut', 'v_modes_trim', 'v_modes_olr',
                            'dof', 'dof_olr'])


def fam_variants(con=None, db_path=None):
    """Read the `fam_variant` registry.

    Parameters
    ----------
    con, db_path
        As in `visits`.

    Returns
    -------
    df : `pandas.DataFrame`
        One row per registered FAM Double Zernike (DZ) fit variant.
    """
    own = con is None
    con = con or open_db(db_path, readonly=True)
    try:
        return con.execute('SELECT * FROM fam_variant ORDER BY fam_variant_id').df()
    finally:
        if own:
            con.close()


def fam_dz(variant, day_obs_range=None, wide=True, good_only=True,
           con=None, db_path=None):
    """Read one FAM Double Zernike (DZ) fit variant.

    Parameters
    ----------
    variant : `str`
        FAM variant id — **required**, as in `optical_state`: `fam_dz` is a long table and a
        forgotten variant filter would silently multiply the sample by the variant count.
    day_obs_range : `tuple`, optional
        ``(first, last)`` inclusive.
    wide : `bool`, optional
        Expand the list columns into scalars (the default): `dz_coeff` into
        ``dz_k<k>_j<j>`` in µm of wavefront, its errors into ``dz_k<k>_j<j>_err``,
        `v_modes` into ``v1..vN`` (dimensionless) and `dof` into ``dof0..dof<n-1>``
        (µm and deg). The ``(k, j)`` names come from the variant's own `k_min`, `k_max` and
        `pupil_j`, so no analysis indexes the stored array by position.
    good_only : `bool`, optional
        Drop rows flagged `bad_fit` (the default). Rows with a NULL flag are kept, since the
        flag is optional at write time.
    con, db_path
        As in `visits`.

    Returns
    -------
    df : `pandas.DataFrame`
        One row per FAM extra/intra-focal pair, keyed by the **extra-focal** `visit_id`,
        carrying `intra_seq_num` and `acq_seq_num` for the other two members of the
        ``intra, extra, acq`` triplet and `acq_visit_id` for the join to `optical_state`.

    Raises
    ------
    KeyError
        If `variant` is not registered in `fam_variant`.

    Notes
    -----
    The DZ index convention is ``k`` for the focal (field) Zernike order and ``j`` for the
    pupil Noll index, matching the ``<prefix>_z<j>_c<k>`` columns of ``fits.parquet`` and
    the ``kj_grid`` column order the coefficients are stored in.
    """
    own = con is None
    con = con or open_db(db_path, readonly=True)
    try:
        reg = con.execute(
            'SELECT k_min, k_max, pupil_j, n_modes, n_dof FROM fam_variant '
            'WHERE fam_variant_id = ?', [variant]).fetchall()
        if not reg:
            known = [r[0] for r in con.execute(
                'SELECT fam_variant_id FROM fam_variant').fetchall()]
            raise KeyError(f'FAM variant {variant!r} is not registered; '
                           f'known variants: {known or "(none)"}')
        k_min, k_max, pupil_j, _n_modes, _n_dof = reg[0]
        where, params = _day_obs_clause(day_obs_range, 'day_obs')
        clause = where or ' WHERE TRUE'
        if good_only:
            clause += ' AND (bad_fit IS NULL OR NOT bad_fit)'
        df = con.execute(
            'SELECT visit_id, day_obs, seq_num, intra_seq_num, acq_seq_num, acq_visit_id, '
            'dz_coeff, dz_coeff_err, v_modes, dof, n_modes, n_donuts, bad_fit, '
            'quality_pass FROM fam_dz '
            f'{clause} AND fam_variant_id = ? ORDER BY day_obs, seq_num',
            params + [variant]).df()
    finally:
        if own:
            con.close()
    if not wide or df.empty:
        return df
    # kj_grid order, as build_ofc_svd lays it out: pupil j fastest within focal order k.
    kj = [(k, int(j)) for k in range(int(k_min), int(k_max) + 1)
          for j in [int(x) for x in pupil_j]]
    # Built as one block and concatenated once: expanding 126 DZ terms plus 34 v-modes plus
    # 50 DOF column by column fragments the frame badly enough for pandas to warn.
    wide_cols = {}
    for src, suffix in (('dz_coeff', ''), ('dz_coeff_err', '_err')):
        present = df[src].notna()
        if not present.any():
            continue
        arr = np.full((len(df), len(kj)), np.nan)
        arr[present.to_numpy()] = np.vstack(
            [np.asarray(x, float) for x in df.loc[present, src]])
        for ci, (k, j) in enumerate(kj):
            wide_cols[f'dz_k{k}_j{j}{suffix}'] = arr[:, ci]
    nm = int(df['n_modes'].iloc[0])
    vm = np.vstack([np.asarray(x, float) for x in df['v_modes']])
    for m in range(nm):
        wide_cols[f'v{m + 1}'] = vm[:, m]
    dd = np.vstack([np.asarray(x, float) for x in df['dof']])
    for m in range(dd.shape[1]):
        wide_cols[f'dof{m}'] = dd[:, m]
    df = df.drop(columns=['dz_coeff', 'dz_coeff_err', 'v_modes', 'dof'])
    return pd.concat([df, pd.DataFrame(wide_cols, index=df.index)], axis=1)


def compare_variants(variant_a, variant_b, day_obs_range=None, n_modes=1,
                     con=None, db_path=None):
    """Self-join two variants on `visit_id` for a variant-vs-variant comparison.

    Parameters
    ----------
    variant_a, variant_b : `str`
        Variant ids.
    day_obs_range : `tuple`, optional
    n_modes : `int`, optional
        How many leading v-modes to return per variant, as ``v1_a``/``v1_b``, ... in µm
        of wavefront.
    con, db_path
        As in `visits`.

    Returns
    -------
    df : `pandas.DataFrame`
        Visits present in **both** variants, one row each.
    """
    own = con is None
    con = con or open_db(db_path, readonly=True)
    try:
        sel = ', '.join(f'a.v_modes[{j + 1}] AS v{j + 1}_a, '
                        f'b.v_modes[{j + 1}] AS v{j + 1}_b' for j in range(n_modes))
        where, params = _day_obs_clause(day_obs_range, 'v.day_obs')
        clause = where or ' WHERE TRUE'
        return con.execute(
            f'SELECT a.visit_id, v.day_obs, v.seq_num, {sel} '
            'FROM optical_state a JOIN optical_state b USING (visit_id) '
            'JOIN visit_telemetry v USING (visit_id) '
            f'{clause} AND a.variant_id = ? AND b.variant_id = ? '
            'ORDER BY v.day_obs, v.seq_num',
            params + [variant_a, variant_b]).df()
    finally:
        if own:
            con.close()


def coverage(con=None, db_path=None):
    """The `column_coverage` table as a DataFrame.

    Returns
    -------
    df : `pandas.DataFrame`
        Per column: owning group, source, units, first and last `day_obs` with a
        non-NULL value, and the non-NULL count. A column whose quantity post-dates the
        start of the build shows its true `first_day_obs`, which is what distinguishes
        "not yet deployed" from "fetch failed".
    """
    own = con is None
    con = con or open_db(db_path, readonly=True)
    try:
        return con.execute('SELECT * FROM column_coverage '
                           'ORDER BY group_name, column_name').df()
    finally:
        if own:
            con.close()


def fetch_status(day_obs_range=None, con=None, db_path=None):
    """The `fetch_log` as a DataFrame, for auditing a backfill."""
    own = con is None
    con = con or open_db(db_path, readonly=True)
    try:
        where, params = _day_obs_clause(day_obs_range)
        return con.execute(f'SELECT * FROM fetch_log{where} '
                           f'ORDER BY day_obs, group_name', params).df()
    finally:
        if own:
            con.close()


# ---------------------------------------------------------------------------
# Live ConsDB join
# ---------------------------------------------------------------------------
#: ConsDB column groups available to `join_consdb`. ConsDB is fast, so these are read
#: live at analysis time rather than copied into the database.
CONSDB_GROUPS = ('meta', 'thermal', 'wind', 'iq')


#: Air temperatures `join_consdb` fills with `interpolate_within_night` [°C]. These are
#: the sensors that enter the temperature *differences* studies ask for, where a single
#: missing sensor costs the whole difference.
INTERPOLATED_AIR_COLS = ('m1m3_air_temp', 'm2_air_temp', 'cam_air_temp', 'outside_temp')


def join_consdb(df, groups=CONSDB_GROUPS, cdb=None, consdb_url='auto',
                instrument='lsstcam'):
    """Attach live ConsDB columns to a `visits` result, merging on `visit_id`.

    Parameters
    ----------
    df : `pandas.DataFrame`
        A `visits` result, carrying `visit_id`, `day_obs` and `seq_num`.
    groups : `iterable` [`str`], optional
        Which ConsDB column groups to attach, from `CONSDB_GROUPS`: exposure metadata
        (band, image type, science program, pointing), transformed-EFD temperatures,
        transformed-EFD wind, and image quality.
    cdb : `lsst.summit.utils.ConsDbClient`, optional
        Existing client; one is made if omitted.
    consdb_url : `str`, optional
        Passed to `common.telemetry_clients.make_consdb_client`.
    instrument : `str`, optional

    Returns
    -------
    df : `pandas.DataFrame`
        `df` with the requested ConsDB columns added, plus the derived
        ``truss_temp_mean_c`` [°C] where its two inputs are present, and
        ``truss_temp_mean_c_interpolated`` marking the visits where that value was
        filled by interpolation. Each column of `INTERPOLATED_AIR_COLS` is filled the
        same way and carries its own ``<col>_interpolated`` flag.

    Notes
    -----
    ``truss_temp_mean_c`` is computed here rather than stored, so the definition — the
    mean of the +X+Y and -X-Y Telescope Mount Assembly (TMA) truss resistance
    thermometers — lives in one place and stays identical to the Full Array Mode
    analysis it is compared against. Both thermometers drop out together on about 11% of
    science exposures, so the column is then filled by `interpolate_within_night`, which
    interpolates in time inside one ``day_obs`` and leaves a night with no valid sample
    entirely NaN. The four ESS air temperatures are filled the same way, because a
    difference between two of them is lost whenever either sensor drops out and the
    losses compound. An interpolated air temperature is **inferred, not measured** —
    check the ``_interpolated`` flag before treating one as an observation.

    Image-quality columns arrive from ConsDB as object dtype and are coerced with
    `pandas.to_numeric`; a non-numeric entry becomes NaN rather than propagating as a
    string.
    """
    from rubinwork.common import consdb_efd as ace
    from rubinwork.common.telemetry_clients import make_consdb_client

    groups = tuple(groups)
    bad = [g for g in groups if g not in CONSDB_GROUPS]
    if bad:
        raise ValueError(f'unknown ConsDB group(s) {bad}; choose from {CONSDB_GROUPS}')
    if df.empty:
        return df
    cdb = cdb or make_consdb_client(consdb_url)
    visit_ids = df['visit_id'].astype('int64').tolist()
    out = df

    if 'meta' in groups:
        days = sorted(set(int(d) for d in df['day_obs']))
        day_list = ', '.join(str(d) for d in days)
        # physical_rotator_angle lives on visit1_quicklook, not exposure, so this is a
        # join within cdb_<instrument> -- same-database, which the ConsDB server handles.
        q = (f'SELECT e.exposure_id AS visit_id, e.band, e.img_type, e.science_program, '
             f'e.exp_time, e.altitude, e.azimuth, e.wind_dir, e.wind_speed, '
             f'e.obs_start_mjd, q.physical_rotator_angle '
             f'FROM cdb_{instrument}.exposure e '
             f'LEFT JOIN cdb_{instrument}.visit1_quicklook q '
             f'  ON q.visit_id = e.exposure_id '
             f'WHERE e.day_obs IN ({day_list})')
        meta = cdb.query(q).to_pandas()
        meta = meta.rename(columns={
            'exp_time': 'exp_time_sec', 'altitude': 'altitude_deg',
            'azimuth': 'azimuth_deg_consdb',
            'physical_rotator_angle': 'rotator_angle_deg',
            'wind_dir': 'wind_dir_deg_consdb', 'wind_speed': 'wind_speed_ms_consdb'})
        out = out.merge(meta, on='visit_id', how='left')

    if 'thermal' in groups or 'wind' in groups:
        want = {}
        if 'thermal' in groups:
            want.update(ace.TEMP_COLS)
        if 'wind' in groups:
            want.update(ace.WIND_COLS)
        tel = ace.fetch_scalars_pivoted(cdb, visit_ids, hexapod=False)
        if tel is not None and len(tel):
            # fetch_scalars_pivoted returns raw ConsDB column names indexed by
            # exposure_id; rename to the TEMP_COLS/WIND_COLS short names here.
            tel = tel.rename(columns=want)
            if 'visit_id' not in tel.columns:
                tel = tel.reset_index().rename(columns={'exposure_id': 'visit_id',
                                                        'index': 'visit_id'})
            tel['visit_id'] = tel['visit_id'].astype('int64')
            keep = ['visit_id'] + [c for c in want.values() if c in tel.columns]
            out = out.merge(tel[keep], on='visit_id', how='left')

    if 'iq' in groups:
        days = sorted(set(int(d) for d in df['day_obs']))
        day_list = ', '.join(str(d) for d in days)
        q = (f'SELECT v.visit_id, v.psf_sigma_median, v.psf_area_median, '
             f'v.seeing_zenith_500nm_median '
             f'FROM cdb_{instrument}.visit1_quicklook v '
             f'JOIN cdb_{instrument}.visit1 e ON e.visit_id = v.visit_id '
             f'WHERE e.day_obs IN ({day_list})')
        try:
            iq = cdb.query(q).to_pandas()
            for c in iq.columns:
                if c != 'visit_id':
                    iq[c] = pd.to_numeric(iq[c], errors='coerce')
            out = out.merge(iq, on='visit_id', how='left')
        except Exception as e:
            print(f'(ConsDB image-quality columns unavailable '
                  f'[{type(e).__name__}: {e}])')

    a, b = 'tma_truss_temp_pxpy', 'tma_truss_temp_mxmy'
    if a in out.columns and b in out.columns:
        out['truss_temp_mean_c'] = 0.5 * (pd.to_numeric(out[a], errors='coerce')
                                          + pd.to_numeric(out[b], errors='coerce'))
        out = interpolate_within_night(out, 'truss_temp_mean_c')
    # The ESS air sensors drop out on roughly a tenth of exposures, and any difference
    # formed from two of them loses a visit when either side is missing, so the losses
    # compound. Filled the same way as the truss, with the same provenance flag.
    for _c in INTERPOLATED_AIR_COLS:
        if _c in out.columns:
            out = interpolate_within_night(out, _c)
    return out


def interpolate_within_night(df, col, time_col=None, flag=True):
    """Fill gaps in a per-visit telemetry column by interpolating in time within a night.

    Parameters
    ----------
    df : `pandas.DataFrame`
        One row per visit, carrying `day_obs`, `col`, and a time or sequence column.
    col : `str`
        Column to fill, in whatever unit it already carries; the filled values are in
        that same unit.
    time_col : `str`, optional
        Column to interpolate against. Defaults to the first of ``obs_start_mjd`` [day],
        ``obs_start`` or ``seq_num`` [dimensionless] present in `df`.
    flag : `bool`, optional
        Also write ``<col>_interpolated``, `True` where a value was filled.

    Returns
    -------
    df : `pandas.DataFrame`
        A copy of `df` with `col` filled where a night has valid samples on both sides,
        or on one side within that night, and the flag column when `flag` is set.

    Notes
    -----
    Interpolation is strictly **within** one ``day_obs`` and does not extrapolate past
    the night's first or last valid sample, so a night with no valid sample at all is
    left entirely NaN rather than being filled from a neighbouring night. That is the
    intended behaviour: the alternative — imputing a global median — substitutes a value
    from the wrong night and biases the whole night by the difference, whereas a NaN
    stays visible to any consumer that drops or flags it.

    For the Telescope Mount Assembly truss temperature the gaps are scattered single
    exposures where the Consolidated Database aggregation window caught no resistance-
    thermometer sample. The temperature drifts at about 0.22 °C per hour and the median
    gap to the nearest visit carrying a value is under a minute, so the interpolation
    error is a few thousandths of a °C.
    """
    if col not in df.columns or 'day_obs' not in df.columns:
        return df
    out = df.copy()
    if time_col is None:
        for c in ('obs_start_mjd', 'obs_start', 'seq_num'):
            if c in out.columns:
                time_col = c
                break
    if time_col is None:
        return out

    y = pd.to_numeric(out[col], errors='coerce')
    missing = y.isna()
    if flag:
        out[f'{col}_interpolated'] = False
    if not missing.any():
        return out

    t = out[time_col]
    # obs_start is a timestamp; np.interp needs a float abscissa.
    t = (pd.to_datetime(t, errors='coerce').astype('int64').astype(float)
         if not pd.api.types.is_numeric_dtype(t) else pd.to_numeric(t, errors='coerce'))

    filled = y.copy()
    for _, idx in out.groupby('day_obs').groups.items():
        sub_y, sub_t = y.loc[idx], t.loc[idx]
        good = sub_y.notna() & sub_t.notna()
        need = sub_y.isna() & sub_t.notna()
        if not good.any() or not need.any():
            continue
        order = sub_t[good].argsort()
        tg = sub_t[good].to_numpy()[order]
        yg = sub_y[good].to_numpy()[order]
        tn = sub_t[need].to_numpy()
        # np.interp clamps outside the range; mask those so no extrapolation survives.
        vals = np.interp(tn, tg, yg)
        inside = (tn >= tg[0]) & (tn <= tg[-1])
        vals = np.where(inside, vals, np.nan)
        filled.loc[sub_y.index[need]] = vals

    out[col] = filled
    if flag:
        out[f'{col}_interpolated'] = missing & filled.notna()
    return out


def wrap180(angle_deg):
    """Wrap an angle to (-180, 180] degrees.

    Parameters
    ----------
    angle_deg : `array_like`
        Angle in degrees.

    Returns
    -------
    wrapped : `numpy.ndarray`
        Angle in degrees on (-180, 180].
    """
    return (np.asarray(angle_deg, float) + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# Catalog access.  A build of this product is one DuckDB file, so `load` hands back a
# read-only connection rather than a DataFrame: the tables are 2.8 GB together and every
# reader here already takes a `con`.
# ---------------------------------------------------------------------------
def build_dir(variant=PRODUCT_VARIANT, build=None):
    """Where a build of `variant` is written, whether or not it exists yet.

    `rubinwork.products.catalog.path` resolves only builds already on disk; a builder
    needs the path to write into.

    Parameters
    ----------
    variant : `str`, optional
        Product variant, ``'v1'`` by default.
    build : `str`, optional
        Build name. `None` gives the variant directory itself, which is what an
        incremental product's ``live`` layout hangs off.

    Returns
    -------
    build_dir : `pathlib.Path`
        A directory under the products root. Not created.
    """
    from .. import catalog

    root = catalog.products_root() / PRODUCT / variant
    return root / build if build else root


def connect(variant=PRODUCT_VARIANT, build=None, readonly=True):
    """Open a catalog build of this product read-only.

    Parameters
    ----------
    variant : `str`, optional
        Product variant, ``'v1'`` by default.
    build : `str`, optional
        Build name, or `None` for the variant's ``current`` build.
    readonly : `bool`, optional
        Open read-only, the default. DuckDB's file lock excludes readers while a writer
        is open, so a study must never open a build for writing.

    Returns
    -------
    con : `duckdb.DuckDBPyConnection`
        A connection to the build's ``aos_efd.duckdb``.

    Raises
    ------
    `rubinwork.products.catalog.ProductNotFound`
        If the catalog has no complete build of that variant, or the build holds no
        database file.

    Notes
    -----
    This is the **catalog** route. `open_db` with no argument opens the same ``current``
    build, through `default_db_path`, unless ``AOS_EFD_DB`` is set.

    Examples
    --------
    >>> con = connect()                                   # doctest: +SKIP
    >>> st = optical_state('v50_34__miw__consdb_v1', con=con)   # doctest: +SKIP
    """
    from .. import catalog

    path = catalog_db_path(variant, build)
    if path is None:
        raise catalog.ProductNotFound(
            f'no complete {PRODUCT} build of variant {variant!r}'
            + (f' build {build!r}' if build else ' (current)')
            + f'; the database in the old tree is {old_tree_db_path()}')
    return open_db(path, readonly=readonly)


def load(variant=PRODUCT_VARIANT, build=None):
    """A read-only connection to a catalog build. Alias of `connect`.

    Every other product's ``load`` returns data; this one returns a **connection**,
    because a build is one 2.8 GB DuckDB file rather than a few parquet tables, and
    because every read function in this module already takes a ``con``.

    Parameters
    ----------
    variant : `str`, optional
        Product variant, ``'v1'`` by default.
    build : `str`, optional
        Build name, or `None` for ``current``.

    Returns
    -------
    con : `duckdb.DuckDBPyConnection`
        A read-only connection.
    """
    return connect(variant, build)


# ---------------------------------------------------------------------------
# Guider readout streaks: guider_streak and guider_streak_pairs
# ---------------------------------------------------------------------------
# Built from the guider_streaks product by build_guider_streak.py. Band columns are
# <quantity>_<stat>_<lo>_<hi>_<unit>: quantity xc (serial-direction centroid), xw (its RMS
# width), pxc (pseudo-centroid on star-free columns, the control) in mas, flux in percent;
# stat rms (band RMS) or excess (band RMS above the white floor).
GUIDER_STREAK_BANDS = ((10, 20), (20, 40), (40, 60), (60, 100), (100, 250), (400, 600),
                       (20, 150))
_GS_UNITS = {'xc': 'mas', 'xw': 'mas', 'pxc': 'mas', 'flux': 'pct'}

GUIDER_STREAK_COLS = (
    [('visit_id', 'BIGINT'), ('detector', 'INTEGER'), ('day_obs', 'INTEGER'),
     ('seq_num', 'INTEGER'), ('det_name', 'VARCHAR'), ('amp', 'VARCHAR'),
     ('ser_axis', 'VARCHAR'),       # DVCS axis of the serial direction, x or y
     ('ser_sign', 'INTEGER'),       # +1 if the amplifier column increases with it
     ('fp_x_mm', 'DOUBLE'), ('fp_y_mm', 'DOUBLE'),   # star, focal-plane frame [mm]
     ('side', 'VARCHAR'),           # hi: rows above the star, same cycle; lo: below, previous
     ('n_slow_rows', 'INTEGER'), ('n_open', 'INTEGER'),
     ('roirows', 'INTEGER'), ('roicols', 'INTEGER'), ('roimilli', 'INTEGER'),
     ('roirow', 'INTEGER'), ('roicol', 'INTEGER'), ('star_row', 'INTEGER'),
     ('star_col', 'INTEGER'),
     ('t_line_ms', 'DOUBLE'), ('nyquist_hz', 'DOUBLE'), ('seg_len_max', 'INTEGER'),
     ('flux_rate_adu_s', 'DOUBLE'),     # 15 x 15 px box, median open stamp / ROIMILLI
     ('peak_adu', 'DOUBLE'),            # median-stamp peak above bias
     ('peak_frac_sat', 'DOUBLE'),       # peak_max over the amplifier saturation level
     ('xw_med_arcsec', 'DOUBLE'),       # median streak RMS width, +/- 4 columns
     ('psf_sigma_arcsec', 'DOUBLE'),    # ConsDB visit psf_sigma_median x 0.2 arcsec/px
     ('xc_e_equiv', 'DOUBLE'),          # xc_excess_20_150^2 / (2 psf_sigma^2), dimensionless
     ('n_corrupt_closed', 'INTEGER'),
     ('r40_bitflip_night', 'BOOLEAN')]  # R40 guider on 20261126-20261201
    + [(f'{q}_{stat}', 'DOUBLE') for q, u in _GS_UNITS.items()
       for stat in (f'floor_{u}_rthz', 'peak_hz', f'peak_asd_{u}_rthz')]
    + [(f'{q}_{stat}_{lo}_{hi}_{u}', 'DOUBLE') for q, u in _GS_UNITS.items()
       for stat in ('rms', 'excess') for lo, hi in GUIDER_STREAK_BANDS]
    + [('computed_at', 'TIMESTAMP')])
"""Columns of `guider_streak`, in table order: one row per selected guide-star streak."""

GUIDER_STREAK_PAIR_COLS = (
    [('visit_id', 'BIGINT'), ('day_obs', 'INTEGER'), ('seq_num', 'INTEGER'),
     ('detector_a', 'INTEGER'), ('detector_b', 'INTEGER'),
     ('det_a', 'VARCHAR'), ('det_b', 'VARCHAR'), ('side_a', 'VARCHAR'), ('side_b', 'VARCHAR'),
     ('ser_axis_a', 'VARCHAR'), ('ser_axis_b', 'VARCHAR'),
     ('ser_sign_a', 'INTEGER'), ('ser_sign_b', 'INTEGER'),
     ('axes_parallel', 'BOOLEAN'),      # serial axes along the same DVCS axis
     ('sep_mm', 'DOUBLE'),              # star separation in the focal plane [mm]
     ('seg_len', 'INTEGER'), ('overlap_rows', 'INTEGER'), ('n_seg', 'INTEGER')]
    + [(f'{q}_{stat}_{lo}_{hi}{u}', 'DOUBLE') for q in ('xc', 'pxc')
       for stat, u in (('coh', ''), ('phase', '_deg'))
       for lo, hi in GUIDER_STREAK_BANDS[:-1]]
    + [('computed_at', 'TIMESTAMP')])
"""Columns of `guider_streak_pairs`: band magnitude-squared coherence (dimensionless) and
cross-spectrum phase (deg, a minus b) of two streaks of one visit over their shared time
spans; ``detector_a < detector_b``."""


def _create_guider_streak_tables(con):
    for table, cols, key in (('guider_streak', GUIDER_STREAK_COLS, 'visit_id, detector'),
                             ('guider_streak_pairs', GUIDER_STREAK_PAIR_COLS,
                              'visit_id, detector_a, detector_b')):
        body = ',\n  '.join(f'{c} {t}' for c, t in cols)
        con.execute(f'CREATE TABLE IF NOT EXISTS {table} (\n  {body},\n  '
                    f'PRIMARY KEY ({key}))')
        con.execute(f'CREATE INDEX IF NOT EXISTS {table}_day_obs ON {table} (day_obs)')


def upsert_guider_streak_night(con, table, day_obs, df):
    """Replace one night's rows of `guider_streak` or `guider_streak_pairs`.

    Parameters
    ----------
    con : `duckdb.DuckDBPyConnection`
        Writable connection.
    table : `str`
        ``'guider_streak'`` or ``'guider_streak_pairs'``.
    day_obs : `int`
        The night; its rows are deleted first, so a night with no streaks leaves none.
    df : `pandas.DataFrame`
        Rows; columns not in the table schema are dropped, missing ones written NULL.

    Returns
    -------
    n : `int`
        Rows written.
    """
    cols = [c for c, _ in (GUIDER_STREAK_COLS if table == 'guider_streak'
                           else GUIDER_STREAK_PAIR_COLS)]
    con.execute(f'DELETE FROM {table} WHERE day_obs = ?', [int(day_obs)])
    if df is None or not len(df):
        return 0
    out = pd.DataFrame({c: (df[c] if c in df.columns else None) for c in cols
                        if c != 'computed_at'})
    out['computed_at'] = pd.Timestamp.utcnow().tz_localize(None)
    con.register('_gs_tmp', out)
    con.execute(f'INSERT INTO {table} ({", ".join(cols)}) SELECT {", ".join(cols)} '
                'FROM _gs_tmp')
    con.unregister('_gs_tmp')
    return len(out)


def _read_table(table, day_obs_range, columns, con, db_path):
    own = con is None
    con = con or open_db(db_path, readonly=True)
    try:
        sel = ', '.join(columns) if columns else '*'
        where, params = _day_obs_clause(day_obs_range)
        return con.execute(f'SELECT {sel} FROM {table}{where} ORDER BY visit_id',
                           params).df()
    finally:
        if own:
            con.close()


def guider_streak(day_obs_range=None, columns=None, con=None, db_path=None):
    """Read `guider_streak`: one row per selected guide-star readout streak.

    Parameters
    ----------
    day_obs_range : `tuple`, optional
        ``(first, last)`` inclusive; either may be None for an open end.
    columns : `iterable` [`str`], optional
        Columns to read (`GUIDER_STREAK_COLS`); all by default.
    con : `duckdb.DuckDBPyConnection`, optional
        Existing connection; one is opened read-only if omitted.
    db_path : `str` or `pathlib.Path`, optional
        Database file, when `con` is omitted.

    Returns
    -------
    df : `pandas.DataFrame`
        Keyed ``(visit_id, detector)``; join `visits` on ``visit_id``. Band columns are
        ``<q>_rms_<lo>_<hi>_<unit>`` and ``<q>_excess_<lo>_<hi>_<unit>`` for the
        serial-direction centroid ``xc``, width ``xw`` and control ``pxc`` [mas] and the
        fractional flux ``flux`` [percent].
    """
    return _read_table('guider_streak', day_obs_range, columns, con, db_path)


def guider_streak_pairs(day_obs_range=None, columns=None, con=None, db_path=None):
    """Read `guider_streak_pairs`: band coherence of two streaks of one visit.

    Parameters
    ----------
    day_obs_range : `tuple`, optional
        ``(first, last)`` inclusive; either may be None for an open end.
    columns : `iterable` [`str`], optional
        Columns to read (`GUIDER_STREAK_PAIR_COLS`); all by default.
    con : `duckdb.DuckDBPyConnection`, optional
        Existing connection; one is opened read-only if omitted.
    db_path : `str` or `pathlib.Path`, optional
        Database file, when `con` is omitted.

    Returns
    -------
    df : `pandas.DataFrame`
        Keyed ``(visit_id, detector_a, detector_b)``. ``xc_coh_<lo>_<hi>`` is the band
        magnitude-squared coherence (dimensionless; about 1 / ``n_seg`` with none) and
        ``xc_phase_<lo>_<hi>_deg`` the cross-spectrum phase, a minus b; ``pxc_*`` the
        star-free control.
    """
    return _read_table('guider_streak_pairs', day_obs_range, columns, con, db_path)
