"""`build_efd_db.derive_hexhist` counts camera-hexapod motion over on-sky exposures only."""
import numpy as np
import pandas as pd

from rubinwork.products.value_added import reader as efd_db
from rubinwork.products.value_added.builders import build_efd_db as B


def _spine(img_types, mjd0=61000.0):
    n = len(img_types)
    return pd.DataFrame({'visit_id': np.arange(1, n + 1), 'day_obs': [20251116] * n,
                         'seq_num': np.arange(1, n + 1),
                         'obs_start': [f'2025-11-17T01:0{i}:00' for i in range(n)],
                         'mjd': mjd0 + np.arange(n) / 1440.0, 'img_type': img_types})


def _ctx(lut_z, trim_z):
    lut, trim = np.zeros((len(lut_z), 10)), np.zeros((len(trim_z), 50))
    lut[:, 5], trim[:, 5] = lut_z, trim_z
    return {'lut': lut, 'trim': trim}


def test_calibration_frames_are_skipped_and_null():
    # Darks with compensation off (LUT 0), then on-sky with the LUT on.
    spine = _spine(['dark', 'dark', 'science', 'acq', 'flat', 'science'])
    out = B.derive_hexhist(spine, _ctx([0, 0, -1900, -1900, 0, -1950],
                                       [0, 0, 10, 20, 20, 20]))
    np.testing.assert_allclose(out['cum_hex_dz_um'].to_numpy(float),
                               [np.nan, np.nan, 0.0, 10.0, np.nan, 60.0])
    assert out['n_moves_night'].tolist()[2:4] == [0, 1]
    assert out['n_moves_night'].isna().tolist() == [True, True, False, False, True, False]
    np.testing.assert_allclose(out['recent_hex_dz_um'].to_numpy(float)[[2, 3, 5]],
                               [0.0, 10.0, 60.0])


def test_night_without_on_sky_exposures_is_all_null(tmp_path):
    spine = _spine(['bias', 'dark'])
    out = B.derive_hexhist(spine, _ctx([0, 0], [0, 0]))
    assert out[['cum_hex_dz_um', 'recent_hex_dz_um', 'n_moves_night']].isna().all().all()
    con = efd_db.open_db(str(tmp_path / 'db.duckdb'), readonly=False, create=True)
    efd_db.create_schema(con)
    assert efd_db.upsert_visits(con, out, 'hexhist') == 2
    assert con.execute('SELECT count(n_moves_night) FROM visit_telemetry').fetchone()[0] == 0
    con.close()
