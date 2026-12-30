"""Count the detectors with a ``preliminary_visit_image`` for each visit of the survey.

The star stamps of ``psf_star_moments`` are cut from these images, and a visit can have
a full ``single_visit_star`` catalog entry while only a few detectors have an image.
Writes ``image_counts.parquet`` (``visit``, ``n_images``) to an ``image_counts`` study
run, for the i-band science nights of the survey table.

    python optatmo/science_fit/code/count_visit_images.py \\
        --survey optatmo/science_fit/output/20261202_survey/visits.parquet
"""
import argparse
from collections import Counter

import pandas as pd
from lsst.daf.butler import Butler

from rubinwork.common import study_run

COLLECTION = 'LSSTCam/runs/nightlyValidation'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--survey', required=True, help='survey run visits.parquet')
    args = ap.parse_args()
    df = pd.read_parquet(args.survey)
    days = sorted(df[(df.img_type.str.lower() == 'science')
                     & (df.physical_filter == 'i_39')].day_obs.unique())
    butler = Butler('/repo/main', collections=COLLECTION)
    counts = Counter()
    for day in days:
        refs = butler.query_datasets(
            'preliminary_visit_image', limit=None, explain=False,
            where=f"instrument='LSSTCam' and day_obs={int(day)} and band='i'")
        counts.update(r.dataId['visit'] for r in refs)
    out = pd.DataFrame({'visit': list(counts), 'n_images': list(counts.values())})
    run = study_run('optatmo/science_fit', 'image_counts')
    out.to_parquet(run.path / 'image_counts.parquet', index=False)
    print(f'{len(out)} visits (count) on {len(days)} nights; '
          f'{(out.n_images < 150).sum()} with images on fewer than 150 detectors')
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
