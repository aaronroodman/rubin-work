"""Science visits taken while a hexapod had lost its compensation (its LUT).

For each night: the hexapod state changes, the compensation commands and the scripts that
sent them; and, per science or acq visit, the measured hexapod z against the LUT plus Trim
stored in value_added and against the corrected LUT of
`rubinwork.common.dof_telemetry.fetch_hexapod_lut_for_visits`. Writes one PDF and
``report.md`` into a ``compensation_loss`` run of this study.

Usage
-----
    python aos/hexapod_lut_check/code/compensation_loss.py --day-obs 20261109,20260424
"""
import argparse
import textwrap

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.time import Time, TimeDelta
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork.common import study_run
from rubinwork.common.dof_telemetry import _run_coro, fetch_hexapod_lut_for_visits
from rubinwork.common.telemetry_clients import make_consdb_client, make_efd_client
from rubinwork.common.utils import nmad
from rubinwork.products.value_added import reader

STUDY = 'aos/hexapod_lut_check'
HEXAPODS = (('camera', 1, 5), ('M2', 2, 0))   # name, salIndex, DOF index of z
SCIENCE = ('science', 'acq')
STATE_NAMES = {1: 'DISABLED', 2: 'ENABLED', 3: 'FAULT', 4: 'OFFLINE', 5: 'STANDBY'}
C_STORED, C_NEW, C_MEAS = '#f47230', '#257de0', '#3a3a3a'


def exposures(cdb, day_obs):
    """ConsDB exposures of one night, with obs_start converted from TAI to UTC."""
    q = ('SELECT exposure_id AS visit_id, day_obs, seq_num, obs_start, img_type, '
         'science_program, observation_reason FROM cdb_lsstcam.exposure '
         f'WHERE day_obs = {int(day_obs)} ORDER BY seq_num')
    df = cdb.query(q).to_pandas()
    # obs_start is TAI; the EFD index is UTC.
    df['t_utc'] = pd.to_datetime(Time(list(df['obs_start'].astype(str)), scale='tai').utc.isot,
                                 utc=True)
    return df


def events(efd, index, t0, t1):
    """State changes, compensationMode events and setCompensationMode commands, UTC."""
    def q(topic, cols):
        df = _run_coro(efd.select_time_series(f'lsst.sal.MTHexapod.{topic}', cols, t0, t1,
                                              index=index, convert_influx_index=False))
        return df.sort_index() if len(df) else df
    rows = []
    for t, r in q('logevent_summaryState', ['summaryState']).iterrows():
        rows.append((t, 'state', STATE_NAMES.get(int(r.summaryState), str(r.summaryState))))
    for t, r in q('logevent_compensationMode', ['enabled']).iterrows():
        rows.append((t, 'compensationMode', 'on' if r.enabled else 'off'))
    for t, r in q('command_setCompensationMode', ['enable', 'private_identity']).iterrows():
        rows.append((t, 'setCompensationMode',
                     f"{'on' if r.enable else 'off'} from {r.private_identity}"))
    ev = pd.DataFrame(rows, columns=['t', 'kind', 'what']).sort_values('t')
    return ev.reset_index(drop=True)


def script_paths(efd, ev):
    """Script path for each ``Script:N`` identity in `ev`, from ``ScriptQueue.logevent_script``."""
    out = {}
    for t, what in zip(ev['t'], ev['what']):
        if 'Script:' not in what:
            continue
        sal = int(what.split('Script:')[1].split()[0])
        tt = Time(t.to_pydatetime(), scale='utc')
        df = _run_coro(efd.select_time_series(
            'lsst.sal.ScriptQueue.logevent_script', ['scriptSalIndex', 'path'],
            tt - TimeDelta(1800, format='sec'), tt + TimeDelta(60, format='sec'),
            convert_influx_index=False))
        hit = df[df['scriptSalIndex'] == sal] if len(df) else df
        out[sal] = str(hit['path'].iloc[0]) if len(hit) else '?'
    return out


def measured_z(efd, index, times):
    """Median measured hexapod z over the first 2 s of each exposure [µm]."""
    z = np.full(len(times), np.nan)
    for i, t in enumerate(times):
        tt = Time(t.to_pydatetime(), scale='utc')
        df = _run_coro(efd.select_time_series(
            'lsst.sal.MTHexapod.application', ['position2'], tt, tt + TimeDelta(2, format='sec'),
            index=index, convert_influx_index=False))
        if len(df):
            z[i] = float(np.median(df['position2']))
    return z


def night_table(cdb, efd, day_obs):
    """Per-visit table of one night; science and acq visits carry measured z."""
    exp = exposures(cdb, day_obs)
    stored = reader.visits((day_obs, day_obs), columns=['lut_dof0', 'lut_dof5', 'dof0', 'dof5'])
    df = exp.merge(stored.drop(columns=['day_obs', 'seq_num', 'obs_start'], errors='ignore'),
                   on='visit_id', how='left')
    lut, info = fetch_hexapod_lut_for_visits(Table.from_pandas(df[['day_obs', 'seq_num']]),
                                             efd_client=efd, consdb_client=cdb)
    sci = df['img_type'].isin(SCIENCE).to_numpy()
    for name, index, k in HEXAPODS:
        df[f'{name}_new_lut'] = lut[:, k]
        df[f'{name}_source'] = info['source'][name.lower()]
        df[f'{name}_stored_lut'] = df[f'lut_dof{k}']
        df[f'{name}_trim'] = df[f'dof{k}']
        z = np.full(len(df), np.nan)
        z[sci] = measured_z(efd, index, list(df.loc[sci, 't_utc']))
        df[f'{name}_measured'] = z
        df[f'{name}_lost'] = np.abs(df[f'{name}_new_lut']) < 1e-6
    return df


def lost_runs(df, name):
    """Runs of consecutive science/acq visits with no LUT offset applied."""
    s = df[df['img_type'].isin(SCIENCE)].sort_values('t_utc')
    lost = s[f'{name}_lost'].to_numpy()
    runs, i = [], 0
    while i < len(s):
        if lost[i]:
            j = i
            while j + 1 < len(s) and lost[j + 1]:
                j += 1
            runs.append(s.iloc[i:j + 1])
            i = j + 1
        else:
            i += 1
    return runs


def stats(df, name):
    s = df[df['img_type'].isin(SCIENCE)]
    lost = s[s[f'{name}_lost']]
    r_new = s[f'{name}_measured'] - (s[f'{name}_new_lut'] + s[f'{name}_trim'])
    r_old = s[f'{name}_measured'] - (s[f'{name}_stored_lut'] + s[f'{name}_trim'])
    err = (lost[f'{name}_stored_lut'] - lost[f'{name}_new_lut']).abs()
    return dict(n_sci=int((s.img_type == 'science').sum()), n_acq=int((s.img_type == 'acq').sum()),
                lost_sci=int((lost.img_type == 'science').sum()),
                lost_acq=int((lost.img_type == 'acq').sum()),
                lost_stored_nan=int(lost[f'{name}_stored_lut'].isna().sum()),
                err_med=float(np.nanmedian(err)) if len(err) else np.nan,
                err_max=float(np.nanmax(err)) if err.notna().any() else np.nan,
                nmad_new=float(nmad(r_new.dropna())), nmad_old=float(nmad(r_old.dropna())),
                n_new_gt5=int((r_new.abs() > 5).sum()), n_old_gt5=int((r_old.abs() > 5).sum()),
                n_meas=int(r_new.notna().sum()))


def event_lines(ev, paths):
    lines = []
    for t, kind, what in zip(ev['t'], ev['kind'], ev['what']):
        if 'Script:' in what:
            sal = int(what.split('Script:')[1].split()[0])
            what = f'{what} ({paths.get(sal, "?")})'
        lines.append(f'{t:%m-%d %H:%M:%S}  {kind:19s} {what}')
    return lines


def text_page(pdf, title, body, mono=False):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.94, title, fontsize=15, weight='bold', va='top')
    wrapped = []
    for para in body:
        wrapped += (textwrap.wrap(para, 120) if not mono else [para]) or ['']
    fig.text(0.05, 0.88, '\n'.join(wrapped), fontsize=8.5 if mono else 10, va='top',
             family='monospace' if mono else None, linespacing=1.4)
    pdf.savefig(fig)
    plt.close(fig)


def _gapped(t, y, gap_min=20):
    """Insert NaN where consecutive visits are more than `gap_min` apart, to break lines."""
    t, y = pd.Series(t).reset_index(drop=True), pd.Series(y).reset_index(drop=True)
    cut = np.flatnonzero(t.diff().dt.total_seconds().to_numpy() > 60 * gap_min)
    tt, yy = list(t), list(y)
    for i in cut[::-1]:
        tt.insert(i, t[i - 1] + (t[i] - t[i - 1]) / 2)
        yy.insert(i, np.nan)
    return tt, yy


def night_figure(pdf, df, day_obs):
    s = df[df['img_type'].isin(SCIENCE)].sort_values('t_utc')
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)
    for col, (name, _index, _k) in enumerate(HEXAPODS):
        ax, axr = axes[0, col], axes[1, col]
        for run in lost_runs(df, name):
            for a in (ax, axr):
                a.axvspan(run['t_utc'].iloc[0], run['t_utc'].iloc[-1], color='0.88', lw=0)
        ax.plot(*_gapped(s['t_utc'], s[f'{name}_stored_lut'] + s[f'{name}_trim']), '-',
                color=C_STORED, lw=2, label='stored LUT + Trim')
        ax.plot(*_gapped(s['t_utc'], s[f'{name}_new_lut'] + s[f'{name}_trim']), '-',
                color=C_NEW, lw=2, label='corrected LUT + Trim')
        ax.plot(s['t_utc'], s[f'{name}_measured'], 'o', color=C_MEAS, ms=3, label='measured z')
        ax.set_ylabel(f'{name} hexapod z [µm]')
        ax.set_title(f'{name} hexapod z, measured and LUT + Trim', fontsize=11)
        r_old = s[f'{name}_measured'] - (s[f'{name}_stored_lut'] + s[f'{name}_trim'])
        r_new = s[f'{name}_measured'] - (s[f'{name}_new_lut'] + s[f'{name}_trim'])
        axr.plot(s['t_utc'], r_old, 'o', color=C_STORED, ms=3, label='stored LUT')
        axr.plot(s['t_utc'], r_new, 'o', color=C_NEW, ms=3, label='corrected LUT')
        axr.axhline(0, color='0.5', lw=0.8)
        axr.set_ylabel(f'measured − (LUT + Trim) [µm]')
        axr.set_title(f'{name} hexapod z residual', fontsize=11)
        axr.xaxis.set_major_locator(mdates.HourLocator(interval=2, tz='UTC'))
        axr.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz='UTC'))
        axr.set_xlabel('time [UTC]')
        if col == 0:
            ax.legend(fontsize=8, loc='best')
            axr.legend(fontsize=8, loc='best')
    fig.suptitle(f'Hexapod z for science and acq visits, day_obs {day_obs}; grey = no LUT '
                 'offset applied', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    pdf.savefig(fig)
    plt.close(fig)


def example_rows(df, name, n_science=12):
    """Science visits inside each lost run, and two science/acq visits either side."""
    s = df[df['img_type'].isin(SCIENCE)].sort_values('t_utc').reset_index(drop=True)
    keep = set()
    for run in lost_runs(df, name):
        i0 = s.index[s['visit_id'] == run['visit_id'].iloc[0]][0]
        i1 = s.index[s['visit_id'] == run['visit_id'].iloc[-1]][0]
        inside = [i for i in range(i0, i1 + 1) if s.loc[i, 'img_type'] == 'science']
        if len(inside) > n_science:
            inside = [inside[k] for k in np.linspace(0, len(inside) - 1, n_science).astype(int)]
        keep |= set(range(max(0, i0 - 2), i0)) | set(inside) | set(range(i1 + 1, min(len(s), i1 + 3)))
    t = s.loc[sorted(keep)]
    return pd.DataFrame({
        'seq': t['seq_num'], 'time UTC': t['t_utc'].dt.strftime('%H:%M:%S'),
        'type': t['img_type'], 'reason': t['observation_reason'].str.slice(0, 14),
        'LUT lost': t[f'{name}_lost'].map({True: 'yes', False: ''}),
        'measured z': t[f'{name}_measured'],
        'stored LUT': t[f'{name}_stored_lut'], 'corrected LUT': t[f'{name}_new_lut'],
        'Trim': t[f'{name}_trim'],
        'stored LUT + Trim': t[f'{name}_stored_lut'] + t[f'{name}_trim'],
        'corrected LUT + Trim': t[f'{name}_new_lut'] + t[f'{name}_trim']}).round(1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--day-obs', default='20261109,20260424', help='comma list of nights')
    a = p.parse_args(argv)
    nights = [int(x) for x in a.day_obs.split(',')]
    run = study_run(STUDY, 'compensation_loss')
    cdb, efd = make_consdb_client('auto'), make_efd_client()

    results = []
    for d in nights:
        df = night_table(cdb, efd, d)
        df.to_parquet(run.path / f'visits_{d}.parquet')
        t0 = Time(df['t_utc'].min().to_pydatetime(), scale='utc') - TimeDelta(3600, format='sec')
        t1 = Time(df['t_utc'].max().to_pydatetime(), scale='utc') + TimeDelta(3600, format='sec')
        evs = {name: events(efd, index, t0, t1) for name, index, _k in HEXAPODS}
        paths = {}
        for ev in evs.values():
            paths.update(script_paths(efd, ev))
        results.append((d, df, evs, paths, {name: stats(df, name) for name, _i, _k in HEXAPODS}))

    md = ['# Science visits taken with a hexapod LUT lost', '',
          'Hexapod z in µm; times UTC. "Stored" is value_added `lut_dof` (current build); '
          '"corrected" is `fetch_hexapod_lut_for_visits`, the compensation offset in the '
          "hexapod's demand. Measured z is `MTHexapod.application.position2`, median over the "
          'first 2 s of each exposure.', '']
    summary = [
        'A hexapod demand is its uncompensated position (the Trim) plus the compensation '
        'offset (the LUT), the offset only while compensation is on. The hexapod drops '
        'compensation whenever it leaves ENABLED, through a FAULT or a restart, often with no '
        'compensationMode event, and it stays off until a script re-enables it. The value_added '
        'LUT is the last compensationOffset event, which keeps its old value through such a '
        'period. The corrected LUT is the offset actually in the demand.', '']
    for d, df, evs, paths, st in results:
        for name, _i, _k in HEXAPODS:
            s = st[name]
            line = (f'{d}, {name} hexapod: {s["lost_sci"]} of {s["n_sci"]} science and '
                    f'{s["lost_acq"]} of {s["n_acq"]} acq visits had no LUT offset applied')
            if s['lost_sci'] + s['lost_acq']:
                line += (f'; stored LUT wrong by median {s["err_med"]:.1f} µm, max '
                         f'{s["err_max"]:.1f} µm ({s["lost_stored_nan"]} stored NaN)')
            line += (f'. Measured z − (LUT + Trim), nMAD over {s["n_meas"]} visits: stored '
                     f'{s["nmad_old"]:.2f} µm ({s["n_old_gt5"]} beyond 5 µm), corrected '
                     f'{s["nmad_new"]:.2f} µm ({s["n_new_gt5"]} beyond 5 µm).')
            summary.append(line)
            md.append('- ' + line)
    md.append('')

    with PdfPages(run.path / 'compensation_loss.pdf') as pdf:
        text_page(pdf, 'Science visits taken with a hexapod LUT lost', summary)
        for d, df, evs, paths, st in results:
            body = [f'day_obs {d}. Hexapod events (UTC), {Time(df.t_utc.min().to_pydatetime()).isot[:16]} '
                    f'minus 1 h to {Time(df.t_utc.max().to_pydatetime()).isot[:16]} plus 1 h:', '']
            md += [f'## {d}', '', '```']
            for name, _i, _k in HEXAPODS:
                lines = [f'{name} hexapod:'] + ['  ' + x for x in event_lines(evs[name], paths)]
                body += lines + ['']
                md += lines + ['']
            md += ['```', '']
            body += ['Next page: top, hexapod z for science and acq visits, measured (dots), '
                     'stored LUT + Trim (orange) and corrected LUT + Trim (blue); bottom, '
                     'measured z minus each. Grey spans: visits with no LUT offset in the demand.']
            text_page(pdf, f'{d}: what happened', body, mono=True)
            night_figure(pdf, df, d)
            for name, _i, _k in HEXAPODS:
                if not lost_runs(df, name):
                    continue
                ex = example_rows(df, name)
                text_page(pdf, f'{d}, {name} hexapod: visits around each lost period [µm]',
                          ex.to_string(index=False).split('\n'), mono=True)
                md += [f'### {d}, {name} hexapod [µm]', '', ex.to_markdown(index=False), '']
    (run.path / 'report.md').write_text('\n'.join(md) + '\n')
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
