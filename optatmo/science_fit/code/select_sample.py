"""Choose the science-visit sample for the fitting campaign from the survey table.

i-band science visits (``i_39``, the MIW and model filter), 30 s exposures, with
``cwfs_science`` Zernikes and a ConsDB camera rotator angle. Up to ``--per-night``
visits per night, spread in PSF FWHM: the night's visits are sorted by FWHM and
taken at evenly spaced ranks. Writes ``sample_visits.txt`` (one visit id per line)
and ``sample.parquet`` to a ``sample`` study run.

    python optatmo/science_fit/code/select_sample.py \\
        --survey optatmo/science_fit/output/20261202_survey/visits.parquet --per-night 5
"""
import argparse

import numpy as np
import pandas as pd

from rubinwork.common import study_run


def select(df, per_night):
    sci = df[(df.img_type.str.lower() == 'science') & (df.physical_filter == 'i_39')
             & (df.exp_time == 30.0) & df.has_cwfs & df.physical_rotator_angle.notna()
             & df.psf_sigma_median.notna()].copy()
    sci['fwhm_asec'] = 2.355 * 0.2 * sci.psf_sigma_median
    picks = []
    for _, g in sci.groupby('day_obs'):
        g = g.sort_values('fwhm_asec')
        k = min(per_night, len(g))
        idx = np.unique(np.round(np.linspace(0, len(g) - 1, k)).astype(int))
        picks.append(g.iloc[idx])
    return pd.concat(picks, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--survey', required=True, help='survey run visits.parquet')
    ap.add_argument('--per-night', type=int, default=5)
    args = ap.parse_args()
    s = select(pd.read_parquet(args.survey), args.per_night)
    run = study_run('optatmo/science_fit', 'sample')
    s.to_parquet(run.path / 'sample.parquet', index=False)
    (run.path / 'sample_visits.txt').write_text(
        '\n'.join(str(int(v)) for v in s.visit) + '\n')
    print(f'{len(s)} visits (count) on {s.day_obs.nunique()} nights; FWHM quantiles '
          f'{s.fwhm_asec.quantile([.1, .5, .9]).round(2).tolist()} arcsec (10/50/90 %)')
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
