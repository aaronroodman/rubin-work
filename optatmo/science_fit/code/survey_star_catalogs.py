"""Survey which visits have PSF star catalogs in the Butler, for the science fit.

Lists every visit with a ``single_visit_star`` in a collection (default
``LSSTCam/runs/nightlyValidation``), joins the ConsDB visit and quicklook columns
(band, program, airmass, processed CCDs, PSF size, rotator angle) and flags the
visits that also have science CWFS Zernikes in ``cwfs_science``. Writes
``visits.parquet`` and ``survey.pdf`` to a ``survey`` study run.

    python optatmo/science_fit/code/survey_star_catalogs.py
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402

CWFS_VARIANT = 'd14-sparse_rso1224'
VISIT_COLS = ['visit_id', 'day_obs', 'seq_num', 'band', 'physical_filter', 'exp_time',
              'img_type', 'science_program', 'observation_reason', 'airmass', 'altitude',
              'azimuth']
QL_COLS = ['n_inputs', 'n_psf_star_total', 'psf_sigma_median',
           'seeing_zenith_500nm_median', 'physical_rotator_angle', 'donut_blur_fwhm',
           'aos_fwhm']


def star_catalog_visits(collection, repo='/repo/main'):
    """Visit ids with a ``single_visit_star`` in `collection`."""
    from lsst.daf.butler import Butler
    b = Butler(repo)
    with b.query() as q:
        refs = list(q.datasets('single_visit_star', collections=collection)
                    .where("instrument='LSSTCam'"))
    return sorted({int(r.dataId['visit']) for r in refs})


def consdb_columns(visits):
    from rubinwork.common.telemetry_clients import make_consdb_client
    cdb = make_consdb_client(url='auto')
    out = []
    for i in range(0, len(visits), 2000):
        ids = ','.join(str(v) for v in visits[i:i + 2000])
        q = (f"SELECT {', '.join('v1.' + c for c in VISIT_COLS)}, "
             f"{', '.join('ql.' + c for c in QL_COLS)} "
             f"FROM cdb_lsstcam.visit1 v1 LEFT JOIN cdb_lsstcam.visit1_quicklook ql "
             f"ON v1.visit_id = ql.visit_id WHERE v1.visit_id IN ({ids})")
        out.append(cdb.query(q).to_pandas())
    df = pd.concat(out, ignore_index=True).rename(columns={'visit_id': 'visit'})
    for c in ['exp_time', 'airmass', 'altitude', 'azimuth'] + QL_COLS:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def cwfs_visits():
    from rubinwork.products import cwfs_science
    raft = cwfs_science.load_table('raft_visits', CWFS_VARIANT)
    key = 'visit' if 'visit' in raft.columns else 'visit_id'
    return set(raft[key].astype(np.int64))


def survey_pages(df, pdf):
    sci = df[df.img_type.str.lower() == 'science']
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    fig.suptitle(f'Visits with single_visit_star: {len(df)} (count), science '
                 f'{len(sci)}, with cwfs_science {CWFS_VARIANT}: '
                 f'{int(sci.has_cwfs.sum())}', fontsize=11)
    per_night = sci.groupby('day_obs').size()
    nights = pd.to_datetime(per_night.index.astype(str))
    axes[0, 0].bar(nights, per_night.values, width=1.0)
    axes[0, 0].set_ylabel('science visits per night (count)')
    axes[0, 0].set_xlabel('day_obs')
    band = sci.band.value_counts().reindex(list('ugrizy')).fillna(0)
    axes[0, 1].bar(band.index, band.values)
    axes[0, 1].set_ylabel('science visits (count)')
    axes[0, 1].set_xlabel('band')
    fwhm = 2.355 * 0.2 * sci.psf_sigma_median
    axes[1, 0].hist(fwhm.dropna(), bins=np.linspace(0.4, 2.0, 81))
    axes[1, 0].set_xlabel('PSF FWHM, ConsDB psf_sigma_median x 2.355 x 0.2 (arcsec)')
    axes[1, 0].set_ylabel('science visits (count)')
    axes[1, 1].hist(sci.n_inputs.dropna(), bins=np.arange(0, 192, 2))
    axes[1, 1].set_xlabel('processed CCDs, ConsDB n_inputs (count)')
    axes[1, 1].set_ylabel('science visits (count)')
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    prog = sci.science_program.value_counts().head(25)
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.barh(prog.index[::-1], prog.values[::-1])
    ax.set_xlabel('science visits (count)')
    ax.set_title('Science visits with single_visit_star, top 25 science_program')
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--collection', default='LSSTCam/runs/nightlyValidation')
    args = ap.parse_args()
    run = study_run('optatmo/science_fit', 'survey')
    visits = star_catalog_visits(args.collection)
    print(f'{len(visits)} visits with single_visit_star in {args.collection}', flush=True)
    df = consdb_columns(visits)
    df['has_cwfs'] = df.visit.astype(np.int64).isin(cwfs_visits())
    df['collection'] = args.collection
    df.to_parquet(run.path / 'visits.parquet', index=False)
    with PdfPages(run.path / 'survey.pdf') as pdf:
        survey_pages(df, pdf)
    sci = df[df.img_type.str.lower() == 'science']
    print(f'science {len(sci)}; with cwfs_science {int(sci.has_cwfs.sum())}; '
          f'nights {sci.day_obs.nunique()}; i band {int((sci.band == "i").sum())}')
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
