"""Choose a good-seeing science-visit sample, as adjacent pairs, from the survey table.

i-band science visits (``i_39``), 30 s exposures, with ``cwfs_science`` Zernikes, a
ConsDB camera rotator angle, donut blur FWHM below ``--blur-max`` and a
``preliminary_visit_image`` on at least ``--min-images`` detectors (the star stamps are
cut from those images; ``count_visit_images.py`` counts them). A night with at
most ``--per-night`` such visits is taken whole. A larger night gives ``per_night / 2``
pairs of consecutive visits (sequence numbers differing by one), spread evenly through
the night; visits that already have a fit come first and count toward the night. Two
back-to-back visits share the optics but not the atmosphere, so their difference
measures the fit scatter. Writes ``sample_visits.txt`` and ``sample.parquet`` to a
``good_seeing_sample`` study run.

    python optatmo/science_fit/code/select_good_seeing.py \\
        --survey optatmo/science_fit/output/20261202_survey/visits.parquet \\
        --image-counts optatmo/science_fit/output/20261229_image_counts/image_counts.parquet
"""
import argparse

import numpy as np
import pandas as pd

from rubinwork.common import study_run
from rubinwork.products.optatmo_fits import reader


def spread(n, k):
    """``k`` evenly spaced indices into ``range(n)`` (all of them if ``k >= n``)."""
    return np.unique(np.round(np.linspace(0, n - 1, min(k, n))).astype(int))


def pick_night(g, per_night, fitted):
    """Visits chosen from one night's good-seeing visits ``g``."""
    g = g.sort_values('seq_num')
    if len(g) <= per_night:
        return g.assign(pair=-1)
    keep = g[g.visit.isin(fitted)].assign(pair=-1)
    rest = g[~g.visit.isin(fitted)]
    seq, vis = rest.seq_num.to_numpy(), rest.visit.to_numpy()
    pairs, i = [], 0
    while i < len(seq) - 1:
        if seq[i + 1] - seq[i] == 1:
            pairs.append((vis[i], vis[i + 1]))
            i += 2
        else:
            i += 1
    n_pairs = max((per_night - len(keep)) // 2, 0)
    chosen = [pairs[j] for j in spread(len(pairs), n_pairs)] if pairs and n_pairs else []
    pair_of = {v: k for k, p in enumerate(chosen) for v in p}
    out = pd.concat([keep, rest[rest.visit.isin(pair_of)].assign(
        pair=lambda d: d.visit.map(pair_of))])
    short = per_night - len(out)
    if short > 0:                       # too few adjacent pairs: fill with single visits
        left = rest[~rest.visit.isin(pair_of)]
        out = pd.concat([out, left.iloc[spread(len(left), short)].assign(pair=-1)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--survey', required=True, help='survey run visits.parquet')
    ap.add_argument('--blur-max', type=float, default=0.8, help='donut blur FWHM (arcsec)')
    ap.add_argument('--per-night', type=int, default=28)
    ap.add_argument('--image-counts', required=True, help='image_counts.parquet')
    ap.add_argument('--min-images', type=int, default=150, help='detectors (count)')
    ap.add_argument('--fits-variant', default='d14s-se22_12-ftf')
    args = ap.parse_args()
    df = pd.read_parquet(args.survey).merge(pd.read_parquet(args.image_counts),
                                            on='visit', how='left')
    sci = df[(df.img_type.str.lower() == 'science') & (df.physical_filter == 'i_39')
             & (df.exp_time == 30.0) & df.has_cwfs & df.physical_rotator_angle.notna()
             & (df.donut_blur_fwhm < args.blur_max)
             & (df.n_images >= args.min_images)].copy()
    fitted = {int(v) for v in reader.visits(args.fits_variant)}
    s = pd.concat([pick_night(g, args.per_night, fitted)
                   for _, g in sci.groupby('day_obs')], ignore_index=True)
    s = s.sort_values('visit').reset_index(drop=True)
    s['fitted'] = s.visit.isin(fitted)
    run = study_run('optatmo/science_fit', 'good_seeing_sample')
    s.to_parquet(run.path / 'sample.parquet', index=False)
    (run.path / 'sample_visits.txt').write_text(
        '\n'.join(str(int(v)) for v in s.visit) + '\n')
    print(f'{len(s)} visits (count) on {s.day_obs.nunique()} nights; '
          f'{(s.pair >= 0).sum()} in adjacent pairs; {s.fitted.sum()} already fitted; '
          f'donut blur quantiles '
          f'{s.donut_blur_fwhm.quantile([.1, .5, .9]).round(2).tolist()} arcsec (10/50/90 %)')
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
