"""Model star images from the corner wavefront alone and compare them with the data.

A frame check of the whole fit apparatus on a strongly aberrated visit. Nothing is fitted
to the stars: the v-mode amplitudes come from the ConsDB corner Zernikes
(`rubinwork.optatmo.vmode_fit.cwfs_vmode_amps` on the `StateEstimator` basis, as the fit's
initial state), the wavefront at each star is MIW + v-modes at its OCS position, and the
atmosphere is a round von Kármán of FWHM ConsDB ``donut_blur_fwhm``. The Fraunhofer model
image (`JaxOptAtmoPSF.psf`, OCS axes) is mapped back to the CCD pixel frame (= DVCS) by the
inverse of the DVCS-to-OCS map, shifted to the star's centroid, scaled to its flux and
compared.

Three frame hypotheses, each used for the stars, the corner positions and the MIW:

- ``nominal``: DVCS to CCS swap, then rotation by +rotator (the fit's convention);
- ``sign_flip``: swap, rotation by -rotator;
- ``no_swap``: rotation only (the 2026-08 frame bug).

Residual metric per star: sum((data - model)**2) / sum(data**2) (dimensionless).
Writes ``frame_check.pdf`` and ``residuals.csv`` to a ``frame_check_model`` run.

    python optatmo/psf_vs_cwfs/code/frame_check_model.py --visit 2026051800364 \\
        --stars optatmo/psf_vs_cwfs/output/20261203_frame_check_gallery/stars.parquet
"""
import argparse

import jax
jax.config.update('jax_enable_x64', True)
import galsim  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork import aos_state  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.optatmo import frames, staged_fit  # noqa: E402
from rubinwork.optatmo.config import load_config  # noqa: E402
from rubinwork.optatmo.cwfs_corners import fetch_consdb_corners  # noqa: E402
from rubinwork.optatmo.jax_optatmo import JaxOptAtmoPSF  # noqa: E402
from rubinwork.optatmo.miw import MIWCalib  # noqa: E402
from rubinwork.optatmo.vmode_basis import unit_basis, vmode_basis  # noqa: E402
from rubinwork.optatmo.vmode_fit import build_vmode_design, cwfs_vmode_amps  # noqa: E402

COLL = 'LSSTCam/runs/nightlyValidation'
MIW_COLL = 'u/gmegias/calib/DM-55048/intrinsicZernikes.v3'
HALF = 25
HYPOTHESES = {'nominal': (True, 1), 'sign_flip': (True, -1), 'no_swap': (False, 1)}


def to_ocs(x, y, rot_rad, swap, sign):
    """DVCS field angle to OCS under one frame hypothesis (same units in and out)."""
    if swap:
        x, y = frames.dvcs_to_ccs_field(x, y)
    return frames.rotate_field(x, y, rot_rad, sign)


def map_matrix(rot_rad, swap, sign):
    """2x2 M with q_ocs = M q_dvcs."""
    cols = [np.array(to_ocs(1.0, 0.0, rot_rad, swap, sign), float),
            np.array(to_ocs(0.0, 1.0, rot_rad, swap, sign), float)]
    return np.column_stack(cols)


def visit_meta(visit):
    from rubinwork.common.telemetry_clients import make_consdb_client
    cdb = make_consdb_client(url='auto')
    q = (f"SELECT ql.physical_rotator_angle, ql.donut_blur_fwhm FROM "
         f"cdb_lsstcam.visit1_quicklook ql WHERE ql.visit_id = {int(visit)}")
    r = cdb.query(q).to_pandas().iloc[0]
    return float(r.physical_rotator_angle), float(r.donut_blur_fwhm)


def corner_table(zk_row, rot_rad, swap, sign, cam):
    import lsst.geom as geom
    from lsst.afw.cameraGeom import FIELD_ANGLE, PIXELS
    recs = []
    for det in aos_state.CORNERS:
        d = cam[int(det)]
        fa = d.getTransform(PIXELS, FIELD_ANGLE).applyForward(
            geom.Point2D(d.getBBox().getCenter()))
        tx, ty = to_ocs(fa.getX(), fa.getY(), rot_rad, swap, sign)
        rec = {'detector': d.getName(), 'thx_OCS': float(tx), 'thy_OCS': float(ty)}
        for i, noll in enumerate(aos_state.ZK_NOLL):
            col = f'z{noll}_{d.getName()}'
            rec[f'ztot_{i}'] = float(zk_row[col]) if col in zk_row.index else np.nan
        recs.append(rec)
    return pd.DataFrame(recs)


def data_stamp(b, visit, r):
    exp = b.get('preliminary_visit_image', collections=COLL, instrument='LSSTCam',
                visit=visit, detector=int(r.detector))
    xi, yi = int(round(r.x)), int(round(r.y))
    im = exp.image.array[yi - HALF:yi + HALF + 1, xi - HALF:xi + HALF + 1].astype(float)
    edge = np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]])
    im = im - np.median(edge)
    yy, xx = np.indices(im.shape)
    w = np.clip(im, 0, None)
    cx, cy = (w * xx).sum() / w.sum() - HALF, (w * yy).sum() / w.sum() - HALF
    return im, cx, cy


def model_stamp(model, z, fwhm, M, cx, cy, flux):
    img = np.asarray(model.psf(z, np.array([fwhm, 0.0, 0.0])))
    obj = galsim.InterpolatedImage(galsim.Image(img, scale=0.2), normalization='flux')
    J = np.linalg.inv(M)                      # new(u) = old(J^-1 u) = old(M u)
    obj = obj.transform(J[0, 0], J[0, 1], J[1, 0], J[1, 1]).shift(cx * 0.2, cy * 0.2)
    out = obj.drawImage(nx=2 * HALF + 1, ny=2 * HALF + 1, scale=0.2, method='no_pixel').array
    # Re-centre on the data centroid after drawing (the model's own centroid is not 0).
    yy, xx = np.indices(out.shape)
    w = np.clip(out, 0, None)
    mx, my = (w * xx).sum() / w.sum() - HALF, (w * yy).sum() / w.sum() - HALF
    obj = obj.shift((cx - mx) * 0.2, (cy - my) * 0.2)
    out = obj.drawImage(nx=2 * HALF + 1, ny=2 * HALF + 1, scale=0.2, method='no_pixel').array
    return out * flux / out.sum()


def grid_page(pdf, stars, data, models, title):
    fig = plt.figure(figsize=(11, 10))
    span = 1.9
    for _, r in stars.iterrows():
        key = int(r.detector)
        w = 0.075
        x0 = 0.5 + 0.44 * r.field_x_deg / span - w
        y0 = 0.47 + 0.44 * r.field_y_deg / span - w / 2
        vmax = data[key].max()
        for k, (im, lab) in enumerate(((data[key], 'data'), (models[key], 'model'))):
            ax = fig.add_axes([x0 + k * w, y0, w, w])
            ax.imshow(np.arcsinh(im / (0.02 * vmax)), origin='lower', cmap='gray_r',
                      vmin=0, vmax=np.arcsinh(50))
            ax.set_xticks([]); ax.set_yticks([])
            if k == 0:
                ax.set_title(f'{r.det_name}', fontsize=5, pad=1, loc='left')
    fig.text(0.5, 0.97, title, ha='center', fontsize=9)
    fig.text(0.5, 0.01, 'each pair: data (left), model from the corner wavefront (right); '
             '51 x 51 pix, CCD pixel frame = DVCS, at DVCS field angle; asinh stretch',
             ha='center', fontsize=8)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--visit', type=int, required=True)
    ap.add_argument('--stars', required=True, help='frame_check_gallery stars.parquet')
    args = ap.parse_args()
    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam
    v = args.visit
    stars = pd.read_parquet(args.stars)
    stars = stars[stars.visit == v].reset_index(drop=True)
    rot_deg, fwhm = visit_meta(v)
    rot = np.deg2rad(rot_deg)
    cfg = staged_fit.apply_model_overrides(load_config())
    jmax = cfg['geometry']['jmax']
    g = cfg['geometry']
    model = JaxOptAtmoPSF(jmax=jmax, diam=g['diam'], obscuration=g['obscuration'],
                          lam_nm=g['lam_nm'], pixel_scale=g['pixel_scale'],
                          stamp=2 * HALF + 1, oversample=12, annular=g.get('annular', False),
                          kernel='VonKarman', L0=cfg['atmosphere']['L0'])
    psf = jax.jit(model.psf)
    model.psf = lambda z, a: psf(jax.numpy.asarray(z), jax.numpy.asarray(a))
    unit = unit_basis(vmode_basis())
    zk = fetch_consdb_corners([v]).loc[v]
    b = Butler('/repo/main')
    cam = LsstCam.getCamera()
    data, cents = {}, {}
    for _, r in stars.iterrows():
        im, cx, cy = data_stamp(b, v, r)
        data[int(r.detector)], cents[int(r.detector)] = im, (cx, cy)

    run = study_run('optatmo/psf_vs_cwfs', 'frame_check_model')
    rows, models = [], {}
    for name, (swap, sign) in HYPOTHESES.items():
        miw = MIWCalib(MIW_COLL, physical_filter='i_39', rotation_sign=sign)
        corners = corner_table(zk, rot, swap, sign, cam)
        A = cwfs_vmode_amps(corners, miw, unit, rot, jmax, fp_radius=1.75,
                            offsets=cfg.get('cwfs', {}).get('offsets', {}))
        M = map_matrix(rot, swap, sign)
        qx, qy = to_ocs(stars.field_x_deg.to_numpy(), stars.field_y_deg.to_numpy(),
                        rot, swap, sign)
        G = build_vmode_design(unit, qx, qy, jmax, fp_radius=1.75)[0]
        Z = (np.nan_to_num(miw.zernikes(qx, qy, np.full(len(qx), rot), jmax,
                                        stars.detector.to_numpy()))
             + np.einsum('sjv,v->sj', G, A))
        models[name] = {}
        for i, r in stars.iterrows():
            key = int(r.detector)
            d = data[key]
            m = model_stamp(model, Z[i], fwhm, M, *cents[key], flux=d.sum())
            models[name][key] = m
            rows.append(dict(hypothesis=name, detector=key, det_name=r.det_name,
                             resid=float(((d - m) ** 2).sum() / (d ** 2).sum()),
                             z4=float(Z[i, 4]), z5=float(Z[i, 5]), z6=float(Z[i, 6]),
                             z7=float(Z[i, 7]), z8=float(Z[i, 8])))
        print(f'{name}: v1..3 unit amplitude {np.round(A[:3], 3)}', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(run.path / 'residuals.csv', index=False)
    summ = res.groupby('hypothesis')['resid'].describe()[['mean', '50%', 'min', 'max']]
    better = (res.pivot(index='detector', columns='hypothesis', values='resid')
              .pipe(lambda t: (t['nominal'] < t[['sign_flip', 'no_swap']].min(axis=1)).sum()))

    with PdfPages(run.path / 'frame_check.pdf') as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis('off')
        ax.text(0.01, 0.99,
                f'visit {v}: rotator {rot_deg:.2f} deg (ConsDB physical_rotator_angle), '
                f'atmosphere FWHM {fwhm:.2f} arcsec (ConsDB donut_blur_fwhm)\n'
                f'{len(stars)} stars (count); model from the ConsDB corner Zernikes only, '
                f'no fit to the stars\n\n'
                'residual = sum((data - model)^2) / sum(data^2) (dimensionless), per star:\n'
                + summ.round(3).to_string() +
                f'\n\nstars where nominal beats both alternatives: {better} of {len(stars)}',
                va='top', family='monospace', fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)
        for name in HYPOTHESES:
            med = res[res.hypothesis == name].resid.median()
            grid_page(pdf, stars, data, models[name],
                      f'visit {v}, hypothesis {name}: median residual {med:.3f} (dimensionless)')
        ex = stars.iloc[np.linspace(0, len(stars) - 1, min(6, len(stars))).astype(int)]
        fig, axes = plt.subplots(len(ex), 4, figsize=(8.5, 2.1 * len(ex)))
        for row, (_, r) in zip(axes, ex.iterrows()):
            key = int(r.detector)
            vmax = data[key].max()
            for ax, (im, lab) in zip(row, [(data[key], 'data')] +
                                     [(models[n][key], n) for n in HYPOTHESES]):
                ax.imshow(np.arcsinh(im / (0.02 * vmax)), origin='lower', cmap='gray_r',
                          vmin=0, vmax=np.arcsinh(50))
                ax.set_xticks([]); ax.set_yticks([])
                rr = '' if lab == 'data' else (
                    f' {res[(res.hypothesis == lab) & (res.detector == key)].resid.iloc[0]:.3f}')
                ax.set_title(f'{r.det_name} {lab}{rr}', fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print(summ.round(3).to_string())
    print(f'nominal best on {better} of {len(stars)} stars; wrote {run.path}')


if __name__ == '__main__':
    main()
