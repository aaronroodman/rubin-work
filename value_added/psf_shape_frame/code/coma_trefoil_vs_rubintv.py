"""ConsDB per-CCD coma and trefoil against the RubinTV ``psf_shape_azel`` panels.

RubinTV (``summit_extras`` ``makeAzElPlot``) draws coma and trefoil at Az/El positions
but with the pixel-frame values, unrotated. This draws the ConsDB per-CCD star medians
both ways — pixel frame (the RubinTV convention) and rotated into Az/El by
``exp(i s psi)`` (spin s = 1 coma, 3 trefoil) — next to the RubinTV page, for the four
20261027 visits of the ``azel_vs_rubintv`` run. Writes ``coma_trefoil_vs_rubintv.pdf``.

    python value_added/psf_shape_frame/code/coma_trefoil_vs_rubintv.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork import psf_shape  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.telemetry_clients import make_consdb_client  # noqa: E402
from rubinwork.common.utils import repo_root  # noqa: E402

DAY_OBS = 20261027
SEQ_NUMS = [109, 111, 119, 131]
RUBINTV_PNG = 'notes/lsstcam_psf_shape_azel_2026-10-27_{seq:06d}.png'
CORNER = {0, 20, 27, 65, 123, 161, 168, 188}


def azel_angle(rot_deg):
    """psi [rad]: Az/El = R(psi) DVCS, with R a rotation by +psi."""
    r = psf_shape.azel_rotation(rot_deg)
    return np.arctan2(r[1, 0], r[0, 0])


def axial_diff(a, b):
    """Difference of two axes [deg], in [0, 90]."""
    return np.abs((a - b + 90) % 180 - 90)


def rubintv_coma_axes(png):
    """Position (ΔAz, ΔEl) [deg] and axis [deg, mod 180] of each arrow in the RubinTV coma panel.

    The panel is rows 600-900, columns 50-300 of the 900 x 1000 pixel page; ticks give
    54.3 pixel/deg with the origin at column 123, row 146 of that crop. An arrow is a
    connected set of 4 to 60 pixels darker than 0.7, elongated by more than 3 in
    variance; its axis is the principal axis of its pixels.
    """
    from scipy import ndimage
    im = mpimg.imread(png)[600:900, 50:300, :3]
    dark = im.mean(2) < 0.7
    dark[:40, :70] = False      # the "coma 0.05" key
    dark[255:, :] = False       # tick labels
    lab, n = ndimage.label(dark)
    out = []
    for k in range(1, n + 1):
        yy, xx = np.nonzero(lab == k)
        if not 4 <= len(xx) <= 60:
            continue
        cx, cy = xx.mean(), yy.mean()
        w, v = np.linalg.eigh(np.cov(np.vstack([xx - cx, -(yy - cy)])))
        if w[1] < 3 * max(w[0], 1e-3):
            continue
        out.append(((cx - 123) / 54.3, -(cy - 146) / 54.3,
                    np.degrees(np.arctan2(v[1, 1], v[0, 1])) % 180))
    return np.array(out)


def draw(ax, x, y, coma, tref, title):
    a = np.abs(coma)
    ax.quiver(x, y, a * np.cos(np.angle(coma)), a * np.sin(np.angle(coma)), angles='xy',
              scale_units='xy', scale=1 / 4.0, pivot='middle', width=0.004)
    ax.set_title(title, fontsize=9)
    ax.set_aspect('equal')
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel('ΔAz [deg]')
    ax.set_ylabel('ΔEl [deg]')


def draw_tref(ax, x, y, tref, title):
    ang = np.degrees(np.angle(tref)) / 3
    size = 4 + 120 * np.abs(tref)
    for xi, yi, ai, si in zip(x, y, ang, size):
        ax.scatter([xi], [yi], marker=(3, 0, 30 + ai), s=si, c='k')
    ax.set_title(title, fontsize=9)
    ax.set_aspect('equal')
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel('ΔAz [deg]')


def main():
    run = study_run('value_added/psf_shape_frame', 'coma_trefoil_vs_rubintv')
    cdb = make_consdb_client('auto')
    seqs = ','.join(str(s) for s in SEQ_NUMS)
    d = cdb.query(
        f'SELECT c.seq_num, c.detector, c.psf_coma_1, c.psf_coma_2, c.psf_trefoil_1, '
        f'c.psf_trefoil_2, v.physical_rotator_angle AS rot '
        f'FROM cdb_lsstcam.ccdvisit1_quicklook c '
        f'JOIN cdb_lsstcam.exposure e ON e.day_obs = c.day_obs AND e.seq_num = c.seq_num '
        f'JOIN cdb_lsstcam.visit1_quicklook v ON v.visit_id = e.exposure_id '
        f'WHERE c.day_obs = {DAY_OBS} AND c.seq_num IN ({seqs})').to_pandas()
    fa = psf_shape.detector_field_angles()
    root = repo_root()
    lines = []
    for seq, g in d.groupby('seq_num'):
        g = g[~g.detector.isin(CORNER)].dropna()
        rot = float(g.rot.astype(float).iloc[0])
        psi = azel_angle(rot)
        p = (psf_shape.azel_rotation(rot) @ np.array([fa[k] for k in g.detector]).T).T
        coma = g.psf_coma_1.to_numpy(float) + 1j * g.psf_coma_2.to_numpy(float)
        arrows = rubintv_coma_axes(root / RUBINTV_PNG.format(seq=int(seq)))
        near = np.argmin(np.hypot(arrows[:, 0, None] - p[None, :, 0],
                                  arrows[:, 1, None] - p[None, :, 1]), axis=1)
        big = np.abs(coma[near]) > np.median(np.abs(coma))
        pix = np.degrees(np.angle(coma[near])) % 180
        azel = np.degrees(np.angle(coma[near] * np.exp(1j * psi))) % 180
        lines.append(f'seq {seq}: rotator {rot:6.1f} deg, {big.sum():3d} RubinTV arrows; median '
                     f'axial difference: pixel frame {np.median(axial_diff(arrows[big, 2], pix[big])):5.1f}'
                     f' deg, Az/El {np.median(axial_diff(arrows[big, 2], azel[big])):5.1f} deg')
        print(lines[-1])
    with PdfPages(run.path / 'coma_trefoil_vs_rubintv.pdf') as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.05, 0.9, 'Coma and trefoil: ConsDB per-CCD star medians against RubinTV',
                 fontsize=14)
        fig.text(0.05, 0.85, '\n'.join([
            f'day_obs {DAY_OBS}, seq {SEQ_NUMS}; 181 CCDs (8 corner CCDs removed).',
            'ConsDB psf_coma_1/2 and psf_trefoil_1/2: per-CCD medians over PSF stars of HSM',
            'standardized moments, pixel frame (dimensionless).',
            'Column 1: pixel-frame values drawn at Az/El positions (the RubinTV makeAzElPlot',
            'convention). Column 2: rotated to Az/El, q_AzEl = exp(i s psi) q_pix, s = 1 coma,',
            's = 3 trefoil, psi = -(90 deg + rotator angle). Column 3: the RubinTV page.',
            'Coma arrows: direction arg(q), length 4 |q| deg. Trefoil triangles: a vertex at',
            'arg(q)/3, size grows with |q|.',
            '',
            'Axis test: each RubinTV coma arrow axis (mod 180 deg, from the principal axis of',
            'its dark pixels in the PNG) against the ConsDB coma axis of the nearest CCD,',
            'for CCDs with |coma| above the visit median. Chance gives 45 deg.',
            *lines]), fontsize=10, va='top', family='monospace')
        pdf.savefig(fig)
        plt.close(fig)
        for seq, g in d.groupby('seq_num'):
            g = g[~g.detector.isin(CORNER)].dropna()
            rot = float(g.rot.astype(float).iloc[0])
            psi = azel_angle(rot)
            xy = np.array([fa[k] for k in g.detector])
            p = (psf_shape.azel_rotation(rot) @ xy.T).T
            coma = g.psf_coma_1.to_numpy(float) + 1j * g.psf_coma_2.to_numpy(float)
            tref = g.psf_trefoil_1.to_numpy(float) + 1j * g.psf_trefoil_2.to_numpy(float)
            fig = plt.figure(figsize=(17, 11))
            gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.6])
            draw(fig.add_subplot(gs[0, 0]), p[:, 0], p[:, 1], coma, tref,
                 'coma, pixel frame at Az/El positions')
            draw(fig.add_subplot(gs[0, 1]), p[:, 0], p[:, 1], coma * np.exp(1j * psi), tref,
                 'coma, rotated to Az/El')
            draw_tref(fig.add_subplot(gs[1, 0]), p[:, 0], p[:, 1], tref,
                      'trefoil, pixel frame at Az/El positions')
            draw_tref(fig.add_subplot(gs[1, 1]), p[:, 0], p[:, 1], tref * np.exp(3j * psi),
                      'trefoil, rotated to Az/El')
            ax = fig.add_subplot(gs[:, 2])
            ax.imshow(mpimg.imread(root / RUBINTV_PNG.format(seq=int(seq))))
            ax.axis('off')
            fig.suptitle(f'Coma and trefoil whiskers, ConsDB per-CCD against RubinTV: '
                         f'{DAY_OBS} seq {seq}, rotator angle {rot:.1f} deg, '
                         f'psi {np.degrees(psi):.1f} deg')
            pdf.savefig(fig)
            plt.close(fig)
    print(run.path)


if __name__ == '__main__':
    main()
