"""Gallery of star images across the focal plane, for choosing a strongly aberrated visit.

For each visit, one bright isolated star per science raft (the central CCD S11, else the
first of the raft's other CCDs with one), cut from ``preliminary_visit_image`` (nightlyValidation) and drawn at its
focal-plane position. Stamps are in the CCD pixel frame, which for every LSSTCam science
CCD is the DVCS frame (identity pixel-to-field-angle Jacobian). Stars are not cut on
extendedness, which the pipeline may set for donut-like stars. Writes ``gallery.pdf``
(one page per visit) and ``stars.parquet`` to a ``frame_check_gallery`` study run. Each
stamp is drawn at the centre of its raft, so stamps do not overlap.

    python optatmo/psf_vs_cwfs/code/frame_check_gallery.py \\
        --visits 2026051800364 2026051800397 2026052400309 2025121800058
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402

COLL = 'LSSTCam/runs/nightlyValidation'
HALF = 25                     # stamp half-width (pix): 51 x 51 pix, 10.2 arcsec
ISOLATION_ARCSEC = 8.0
RAFT_PITCH_DEG = 0.706        # 127 mm raft pitch at 0.2 arcsec per 10 um pixel


def raft_center_deg(cam, det_name):
    """DVCS field angle (deg) of the centre of a raft's S11 CCD, the raft centre."""
    import lsst.geom as geom
    from lsst.afw.cameraGeom import FIELD_ANGLE, PIXELS
    det = cam[det_name[:3] + '_S11']
    p = det.getTransform(PIXELS, FIELD_ANGLE).applyForward(
        geom.Point2D(*(0.5 * (np.array(det.getBBox().getDimensions()) - 1))))
    return np.degrees(p.getX()), np.degrees(p.getY())


def raft_axes(fig, cx_deg, cy_deg, n, pitch_in, gap_in=0.08):
    """``n`` side-by-side square axes filling one raft cell centred on the raft."""
    W, H = fig.get_size_inches()
    w_in = (pitch_in - gap_in) / n
    x0 = W / 2 + cx_deg / RAFT_PITCH_DEG * pitch_in - (pitch_in - gap_in) / 2
    y0 = H / 2 + cy_deg / RAFT_PITCH_DEG * pitch_in - w_in / 2
    return [fig.add_axes([(x0 + k * w_in) / W, y0 / H, w_in / W, w_in / H]) for k in range(n)]


def pick_stars(st, rafts):
    """Brightest unsaturated, isolated primary source per raft (CCDs in order)."""
    rows = []
    for dets in rafts:
        r = _pick(st, dets)
        if r is not None:
            rows.append(r)
    return pd.DataFrame(rows)


def _pick(st, dets):
    for det in dets:
        s = st[st.detector == det]
        ok = s[s.detect_isPrimary & ~s.pixelFlags_saturated & ~s.pixelFlags_edge
               & ~s.pixelFlags_bad & ~s.pixelFlags_interpolatedCenter
               & (s.psfFlux / s.psfFluxErr > 100) & (s.x > 300) & (s.x < 3800)
               & (s.y > 300) & (s.y < 3700)].sort_values('psfFlux', ascending=False)
        for _, r in ok.iterrows():
            d = np.hypot(s.x - r.x, s.y - r.y) * 0.2
            near = (d > 0) & (d < ISOLATION_ARCSEC) & (s.psfFlux > 0.05 * r.psfFlux)
            if not near.any():
                return r
    return None


def stamps(b, visit, stars):
    out = {}
    for _, r in stars.iterrows():
        exp = b.get('preliminary_visit_image', collections=COLL, instrument='LSSTCam',
                    visit=visit, detector=int(r.detector))
        xi, yi = int(round(r.x)), int(round(r.y))
        out[int(r.detector)] = exp.image.array[yi - HALF:yi + HALF + 1,
                                               xi - HALF:xi + HALF + 1].astype(float)
    return out


def page(pdf, visit, stars, st_img, title):
    fig = plt.figure(figsize=(10, 10.6))
    for _, r in stars.iterrows():
        ax, = raft_axes(fig, r.raft_x_deg, r.raft_y_deg, 1, pitch_in=1.9)
        im = st_img[int(r.detector)]
        im = im - np.median(np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]]))
        ax.imshow(np.arcsinh(im / (0.02 * im.max())), origin='lower', cmap='gray_r')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(r.det_name, fontsize=6, pad=1)
    fig.text(0.5, 0.975, title, ha='center', fontsize=9)
    fig.text(0.5, 0.01, 'stamps 51 x 51 pix (10.2 arcsec), CCD pixel frame = DVCS (x right, '
             'y up), each at its raft centre in DVCS; asinh stretch', ha='center', fontsize=8)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--visits', type=int, nargs='+', required=True)
    ap.add_argument('--info', help='parquet of candidate metadata indexed by visit')
    args = ap.parse_args()
    import lsst.geom as geom
    from lsst.afw.cameraGeom import FIELD_ANGLE, PIXELS
    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam
    b = Butler('/repo/main')
    cam = LsstCam.getCamera()
    from lsst.afw.cameraGeom import DetectorType
    order = ['S11', 'S10', 'S12', 'S01', 'S21', 'S00', 'S02', 'S20', 'S22']
    sci = [d for d in cam if d.getType() == DetectorType.SCIENCE]
    rafts = [[d.getId() for s in order for d in sci if d.getName() == f'{r}_{s}']
             for r in sorted({d.getName()[:3] for d in sci})]
    info = pd.read_parquet(args.info) if args.info else None
    run = study_run('optatmo/psf_vs_cwfs', 'frame_check_gallery')
    allstars = []
    with PdfPages(run.path / 'gallery.pdf') as pdf:
        for v in args.visits:
            st = b.get('single_visit_star', collections=COLL, instrument='LSSTCam',
                       visit=v).to_pandas()
            stars = pick_stars(st, rafts)
            fa = [cam[int(r.detector)].getTransform(PIXELS, FIELD_ANGLE)
                  .applyForward(geom.Point2D(r.x, r.y)) for _, r in stars.iterrows()]
            names = [cam[int(d)].getName() for d in stars.detector]
            rc = np.array([raft_center_deg(cam, n) for n in names])
            stars = stars.assign(visit=v, det_name=names,
                                 field_x_deg=[np.degrees(p.getX()) for p in fa],
                                 field_y_deg=[np.degrees(p.getY()) for p in fa],
                                 raft_x_deg=rc[:, 0], raft_y_deg=rc[:, 1])
            imgs = stamps(b, v, stars)
            title = f'visit {v}'
            if info is not None and v in info.index:
                i = info.loc[v]
                title += (f': CWFS mean deviation Z4 {i.z4:+.2f} um, |astig| {i.astig:.2f} um, '
                          f'|coma| {i.coma:.2f} um; blur {i.donut_blur_fwhm:.2f} arcsec; '
                          f'rotator {i.physical_rotator_angle:.1f} deg')
            page(pdf, v, stars, imgs, title)
            allstars.append(stars[['visit', 'detector', 'det_name', 'x', 'y', 'psfFlux',
                                   'field_x_deg', 'field_y_deg', 'raft_x_deg', 'raft_y_deg']])
            print(f'{v}: {len(stars)} stars', flush=True)
    pd.concat(allstars).to_parquet(run.path / 'stars.parquet', index=False)
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
