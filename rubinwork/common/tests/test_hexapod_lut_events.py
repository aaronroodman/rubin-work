"""`dof_telemetry._lut_from_events`: the LUT offset in a hexapod's demand per visit."""
import numpy as np
import pandas as pd

from rubinwork.common.dof_telemetry import _lut_from_events


def _t(s):
    return pd.Timestamp(s, tz='UTC')


def _frame(rows):
    """Events as ``[(time, z), ...]`` -> a frame with column ``z``."""
    return pd.DataFrame({'z': [z for _, z in rows]},
                        index=pd.DatetimeIndex([_t(t) for t, _ in rows]))


def _series(rows):
    return pd.Series([v for _, v in rows], index=pd.DatetimeIndex([_t(t) for t, _ in rows]),
                     dtype=object)


def _run(visits, comp, uncomp, offset, mode, state):
    return _lut_from_events(pd.DatetimeIndex([_t(t) for t in visits]), _frame(comp),
                            _frame(uncomp), _frame(offset), _series(mode), _series(state),
                            fields=('z',))


def test_compensation_lost_on_restart_gives_zero_after_the_next_move():
    # 2025-05-04: the hexapod restarts at 23:02:30 and its next move carries no offset.
    lut, src, _rows, from_event = _run(
        visits=['2025-05-04 22:59:33', '2025-05-04 23:03:24', '2025-05-05 01:04:27'],
        comp=[('2025-05-04 21:21:39.000', 2074.6), ('2025-05-04 23:03:14', -2680.9),
              ('2025-05-05 01:03:57.000', -1206.4)],
        uncomp=[('2025-05-04 09:20:10', 0.0), ('2025-05-04 23:03:14', -2680.9),
                ('2025-05-05 00:59:00', -1847.7)],
        offset=[('2025-05-04 21:21:39.001', 2074.6), ('2025-05-05 01:03:57.001', 641.3)],
        mode=[('2025-05-04 21:13:55', True), ('2025-05-04 23:02:30', False),
              ('2025-05-05 01:03:53', True)],
        state=[('2025-05-04 23:02:30', 1), ('2025-05-04 23:02:44', 2)])
    np.testing.assert_allclose(lut[:, 0], [2074.6, 0.0, 641.3], atol=1e-9)
    assert list(src) == ['demand'] * 3
    assert list(from_event) == [True, False, True]


def test_missing_position_events_fall_back_to_the_offset_event():
    # 2026-12-06: no position events all night, while the offsets are published.
    lut, src, _rows, from_event = _run(
        visits=['2026-12-07 00:37:32'],
        comp=[('2026-12-06 09:05:44', 0.0)], uncomp=[('2026-12-06 09:00:27', 0.0)],
        offset=[('2026-12-07 00:36:00', -1932.2)],
        mode=[('2026-12-06 19:25:29', True)], state=[('2026-12-06 19:20:00', 2)])
    np.testing.assert_allclose(lut[:, 0], [-1932.2])
    assert list(src) == ['event'] and list(from_event) == [True]


def test_fault_without_mode_event_counts_as_off_when_positions_are_missing():
    lut, src, _rows, from_event = _run(
        visits=['2026-04-24 23:01:44'], comp=[], uncomp=[],
        offset=[('2026-04-24 22:30:00', -1906.8)],
        mode=[('2026-04-24 22:14:34', True)],
        state=[('2026-04-24 22:39:47', 3), ('2026-04-24 22:40:26', 2)])
    np.testing.assert_allclose(lut[:, 0], [0.0])
    assert list(src) == ['off'] and list(from_event) == [False]


def test_no_events_is_nan():
    lut, src, rows, from_event = _run(visits=['2026-01-01 01:00:00'], comp=[], uncomp=[],
                                      offset=[], mode=[], state=[])
    assert np.isnan(lut).all() and list(src) == ['none'] and rows[0] == -1
    assert not from_event.any()
