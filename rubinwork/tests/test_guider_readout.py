import numpy as np
import pytest

from rubinwork.guider_readout import (
    N_ROWS, GuiderTiming, line_time, readout_duration, row_dwell, shift_times,
    star_crossing)

T = GuiderTiming()


@pytest.mark.parametrize("roirow", [0, 17, 900, 1800])
def test_readout_does_not_depend_on_roirow(roirow):
    # Every cycle shifts 2000 rows, which is what keeps the guiders in sync.
    assert readout_duration(T, roirow, 200, 200) == pytest.approx(
        readout_duration(T, 900, 200, 200), rel=1e-12)


def test_measured_periods():
    # Stamp periods fitted from STMPTIME, seconds.
    assert readout_duration(T, 500, 200, 200) + 0.050 == pytest.approx(0.22202, abs=2e-4)
    assert readout_duration(T, 500, 400, 400) + 0.200 == pytest.approx(0.59675, abs=1e-3)


def test_shift_times_end_at_readout_duration():
    s = shift_times(T, 300, 200, 200)
    assert len(s) == N_ROWS + 1
    assert np.all(np.diff(s) > 0)
    assert s[-1] == pytest.approx(readout_duration(T, 300, 200, 200))


@pytest.mark.parametrize("j", [0, 57, 199])
def test_packet_path_is_contiguous(j):
    roirow, period = 640, 0.222
    s = shift_times(T, roirow, 200, 200)
    y = np.arange(N_ROWS)
    t_in, t_out = row_dwell(j, y, roirow, period, s)
    # The packet moves down: leaving row y is arriving at row y - 1.
    assert np.allclose(t_out[1:], t_in[:-1])
    # It enters the serial register when its line is read.
    assert t_out[0] == pytest.approx(s[roirow + j + 1])


def test_star_crossing_regions():
    roirow, s_star = 100, 60
    tm, dwell, in_cycle = star_crossing(s_star, roirow, 200, 200, 0.222)
    assert dwell[s_star] > 0.049                       # integration
    assert np.allclose(dwell[s_star + 1:s_star + roirow], T.t_fast_row)
    assert dwell[s_star + roirow] > 2e-3              # parked during the register flush
    assert np.allclose(dwell[s_star + roirow + 1:], line_time(T, 200))
    assert not in_cycle[:s_star + 1].any() and in_cycle[s_star + 1:].all()
    assert np.all(np.diff(tm) > 0)
