"""Time-ordered model of the LSSTCam guider ROI readout.

The guider REBs run ``ReadGuider`` from the focal-plane sequencer file
(``FP_ITL_3s_cp_v2_10.seq``). In the amplifier readout frame (output node at the lower
left; parallel shifts move charge down, toward row 0, serial shifts move it left) one
cycle is:

1. integration for ``ROIMILLI``, with no parallel clocks: charge stays put;
2. ``ROIROW`` fast parallel shifts, which bring the ROI's first row to row 0;
3. ``ROIFLUSH`` serial-register flushes;
4. ``ROIROWS`` slow lines: one parallel shift into the serial register, then
   ``ROICOL`` fast serial shifts, ``ROICOLS`` pixel reads and the remaining fast serial
   shifts;
5. ``2000 - ROIROW - ROIROWS`` fast parallel shifts.

Every cycle shifts all 2000 rows, so every guider takes the same time and the next
integration starts as soon as the cycle ends. Every charge packet therefore crosses each
CCD row exactly once on its way down. A packet read as stamp row ``j`` crossed rows below
``ROIROW + j`` during its own cycle and rows above it during the previous cycle, so a
star at a fixed row deposits light in each packet at one well-defined time. That is the
streak this module puts on a time axis.

Times are in seconds from ``STMPTIME`` of the stamp that reads the packet, which is the
start of that stamp's readout (the end of its integration). Rows are amplifier-frame
rows, 0 next to the serial register.
"""

from dataclasses import dataclass

import numpy as np

__all__ = [
    "GuiderTiming",
    "line_time",
    "shift_times",
    "readout_duration",
    "row_dwell",
    "star_crossing",
    "fit_stamp_clock",
]

N_ROWS = 2000


@dataclass(frozen=True)
class GuiderTiming:
    """Sequencer timing constants of the guider readout, all in seconds.

    The defaults for the slices come from the micro-code of ``FP_ITL_3s_cp_v2_10.seq``,
    except `t_pixel` and `t_fast_serial`, which are solved from the measured stamp
    periods (222.02 ms for 200 x 200 px at 50 ms, 596.75 ms for 400 x 400 px at 200 ms);
    the micro-code gives 2.48e-6 s and 0.88e-6 s.

    Attributes
    ----------
    t_fast_row : `float`
        One fast parallel shift, ``ParallelFlushG``.
    t_row_transfer : `float`
        One slow parallel shift, ``TransferLine``.
    t_flush_pixel : `float`
        The single ``FlushPixel`` at the start of each slow line.
    t_pixel : `float`
        One pixel read, ``ReadPixel``.
    t_fast_serial : `float`
        One fast serial shift, ``FastFlushPixel``.
    n_serial : `int`
        Serial shifts per line: 509 columns plus 3 to the output node.
    n_flush_pixels : `int`
        ``ReadPixel`` calls per ``FlushRegister``.
    """

    t_fast_row: float = 13.5e-6
    t_row_transfer: float = 56.0e-6
    t_flush_pixel: float = 1.214e-6
    t_pixel: float = 1.93e-6
    t_fast_serial: float = 0.91e-6
    n_serial: int = 512
    n_flush_pixels: int = 576


def line_time(timing, roicols):
    """Duration of one slow ROI line, in seconds.

    Parameters
    ----------
    timing : `GuiderTiming`
        Sequencer timing.
    roicols : `int`
        ``ROICOLS``, pixels read per line.

    Returns
    -------
    t_line : `float`
        Seconds per line.
    """
    return (timing.t_row_transfer + timing.t_flush_pixel + roicols * timing.t_pixel
            + (timing.n_serial - roicols) * timing.t_fast_serial)


def shift_times(timing, roirow, roirows, roicols, roiflush=2):
    """Time of each parallel shift in one readout, in seconds from its start.

    Parameters
    ----------
    timing : `GuiderTiming`
        Sequencer timing.
    roirow, roirows, roicols : `int`
        ``ROIROW``, ``ROIROWS``, ``ROICOLS`` from the ``guider_raw`` header.
    roiflush : `int`, optional
        ``ROIFLUSH``, serial-register flushes before the first line.

    Returns
    -------
    s : `numpy.ndarray`
        Shape ``(2001,)``. ``s[n]`` is the time at which the ``n``-th parallel shift of
        the cycle completes, for ``n = 1 .. 2000``; ``s[0] = 0`` is the readout start.
    """
    post = N_ROWS - roirow - roirows
    if post < 0:
        raise ValueError(f"ROIROW + ROIROWS = {roirow + roirows} exceeds {N_ROWS} rows")
    t_flush = roiflush * timing.n_flush_pixels * timing.t_pixel
    t_line = line_time(timing, roicols)
    s = np.empty(N_ROWS + 1)
    s[0] = 0.0
    n = np.arange(1, roirow + 1)
    s[1:roirow + 1] = n * timing.t_fast_row
    t0 = roirow * timing.t_fast_row + t_flush
    lines = np.arange(roirows)
    s[roirow + 1:roirow + roirows + 1] = t0 + lines * t_line + timing.t_row_transfer
    t1 = t0 + roirows * t_line
    m = np.arange(1, post + 1)
    s[roirow + roirows + 1:] = t1 + m * timing.t_fast_row
    return s


def readout_duration(timing, roirow, roirows, roicols, roiflush=2):
    """Duration of one ``ReadGFrame``, in seconds.

    Parameters
    ----------
    timing : `GuiderTiming`
        Sequencer timing.
    roirow, roirows, roicols : `int`
        ROI geometry from the header.
    roiflush : `int`, optional
        ``ROIFLUSH``.

    Returns
    -------
    duration : `float`
        Seconds. The stamp period is this plus ``ROIMILLI``.
    """
    post = N_ROWS - roirow - roirows
    return (roirow * timing.t_fast_row
            + roiflush * timing.n_flush_pixels * timing.t_pixel
            + roirows * line_time(timing, roicols) + post * timing.t_fast_row)


def row_dwell(j, y, roirow, period, s):
    """When the packet read as stamp row ``j`` sat at amplifier row ``y``.

    Parameters
    ----------
    j : `int` or `numpy.ndarray`
        Stamp row(s), 0 .. ``ROIROWS - 1``.
    y : `int` or `numpy.ndarray`
        Amplifier row(s), 0 .. 1999. Broadcast against `j`.
    roirow : `int`
        ``ROIROW``.
    period : `float`
        Stamp period, seconds (fitted from ``STMPTIME``, `fit_stamp_clock`).
    s : `numpy.ndarray`
        Shift times from `shift_times`.

    Returns
    -------
    t_in, t_out : `numpy.ndarray`
        Arrival and departure times, seconds from the readout start of the stamp that
        reads the packet. Negative times are in the previous cycle. At ``y = ROIROW + j``
        the interval includes the integration.
    """
    j, y = np.broadcast_arrays(np.asarray(j), np.asarray(y))
    y0 = roirow + j
    t_in = np.empty(j.shape)
    t_out = np.empty(j.shape)
    below = y < y0
    n = y0[below] - y[below]
    t_in[below] = s[n]
    t_out[below] = s[n + 1]
    above = y > y0
    n = y0[above] + N_ROWS - y[above]
    t_in[above] = s[n] - period
    t_out[above] = s[n + 1] - period
    at = y == y0
    t_in[at] = s[N_ROWS] - period
    t_out[at] = s[1]
    return t_in, t_out


def star_crossing(star_row, roirow, roirows, roicols, period, timing=GuiderTiming(),
                  roiflush=2):
    """Time and dwell of each stamp row's crossing of the star's row.

    Parameters
    ----------
    star_row : `float`
        Star centroid row in the stamp (amplifier frame), pixels.
    roirow, roirows, roicols : `int`
        ROI geometry from the header.
    period : `float`
        Stamp period, seconds.
    timing : `GuiderTiming`, optional
        Sequencer timing.
    roiflush : `int`, optional
        ``ROIFLUSH``.

    Returns
    -------
    t_mid : `numpy.ndarray`
        Shape ``(roirows,)``. Mid-time of each row's dwell at the star's row, seconds from
        the stamp's ``STMPTIME``.
    dwell : `numpy.ndarray`
        Dwell time at the star's row, seconds: ``t_fast_row`` for fast shifts, the line
        time for slow ones, longer for the flush and for the star's own row.
    in_cycle : `numpy.ndarray` of `bool`
        True where the crossing was in the stamp's own cycle (rows above the star).
    """
    s = shift_times(timing, roirow, roirows, roicols, roiflush)
    y = roirow + int(np.round(star_row))
    j = np.arange(roirows)
    t_in, t_out = row_dwell(j, np.full_like(j, y), roirow, period, s)
    return 0.5 * (t_in + t_out), t_out - t_in, j > y - roirow


def fit_stamp_clock(stmp_seconds):
    """Fit the stamp clock: readout start of stamp k = t0 + k * period.

    ``STMPTIME`` is rounded to 1 ms and scatters 0.3-0.9 ms rms about a straight line, so
    the fitted clock is a better time for each stamp than its own ``STMPTIME``.

    Parameters
    ----------
    stmp_seconds : `numpy.ndarray`
        ``STMPTIME`` of each stamp, seconds from any fixed origin.

    Returns
    -------
    t0 : `float`
        Fitted readout start of stamp 0, seconds, same origin as the input.
    period : `float`
        Stamp period, seconds.
    rms : `float`
        RMS of the ``STMPTIME`` residuals about the fit, seconds. Period and rms are NaN
        for fewer than two stamps.
    """
    t = np.asarray(stmp_seconds, dtype=float)
    if len(t) < 2:
        return (float(t[0]) if len(t) else np.nan), np.nan, np.nan
    k = np.arange(len(t))
    period, t0 = np.polyfit(k, t, 1)
    res = t - (t0 + period * k)
    return t0, period, float(np.std(res))
