"""Value-added ``psf_field`` fits against the RubinTV Rapid Analysis PSF quantities.

Part 1, every exposure in both: RubinTV ``PSF e1``, ``PSF e2``, ``PSF FWHM`` and ``PSF
gradient`` (``rubintv_production`` ``pipelineRunning.postProcessVisitSummary``) against
the same quantities rebuilt from the ``psf_field`` columns:

- e1, e2: the ε model averaged over the 181 CCD centres, rotated from Az/El back to the
  pixel frame by exp(−2iψ). RubinTV takes the plain mean of the per-CCD pixel-frame
  distortion over all CCDs, with no camera Jacobian.
- FWHM: ``pf_fwhm_p50`` (median over CCDs of 2.3548 det(M)^(1/4)). RubinTV uses the
  CCD-mean psfSigma times 2.3548 times the median WCS pixel scale.
- gradient: ``pf_fwhm_95_05`` = sqrt(p95² − p05²) of the per-CCD FWHM, as RubinTV does,
  over 181 CCDs instead of 189.

Part 2, four exposures (20261027 seq 109, 111, 119, 131): per-CCD Az/El ε and FWHM from
ConsDB, the ``psf_field`` model at the CCD centres, and the residual, beside the RubinTV
``psf_shape_azel`` page. Writes ``psf_field_vs_rubintv.pdf`` and ``stats.csv``.

    python nightlyiq/psf_field_check/code/psf_field_vs_rubintv.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

from rubinwork import psf_field  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.telemetry_clients import make_consdb_client  # noqa: E402
from rubinwork.common.utils import nmad, repo_root  # noqa: E402
from rubinwork.products import rubintv_metadata  # noqa: E402
from rubinwork.products.value_added import reader  # noqa: E402
from rubinwork.psf_shape import azel_rotation  # noqa: E402

DAY_OBS = 20261027
SEQ_NUMS = [109, 111, 119, 131]
RUBINTV_PNG = 'notes/lsstcam_psf_shape_azel_2026-10-27_{seq:06d}.png'
RTV_COLS = {'PSF e1': 'rtv_e1', 'PSF e2': 'rtv_e2', 'PSF FWHM': 'rtv_fwhm',
            'PSF gradient': 'rtv_grad', 'PSF FWHM (median)': 'rtv_fwhm_med'}


def text_page(pdf, title, lines):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.94, title, fontsize=16, weight='bold', va='top')
    fig.text(0.05, 0.88, '\n'.join(lines), fontsize=10.5, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)


def load_rubintv(nights):
    frames = []
    have = set(rubintv_metadata.nights())
    for n in nights:
        if n not in have:
            continue
        d = rubintv_metadata.load_night(n)
        keep = [c for c in RTV_COLS if c in d.columns]
        if not keep:
            continue
        seq = d['seq_num'].astype(int).to_numpy()
        d = d[keep].rename(columns=RTV_COLS).apply(pd.to_numeric, errors='coerce')
        d['day_obs'] = n
        d['seq_num'] = seq
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def ccd_moments_w0(geom):
    """Mean over the 181 fit CCDs of w0^m conj(w0)^n, w0 the DVCS field position / R0."""
    dets = [d for d in geom if d not in psf_field.CORNER_DETECTORS]
    fa = np.array([geom[d]['fa'] for d in dets])
    w0 = (fa[:, 0] + 1j * fa[:, 1]) / psf_field.R0_DEG
    return {(m, n): np.mean(w0 ** m * np.conj(w0) ** n) for m, n in psf_field.SPIN_TERMS}


def model_mean_pixel_eps(df, mom):
    """ε model averaged over the fit CCDs, in the pixel (DVCS) frame [dimensionless]."""
    psi = np.radians(df['pf_psi_deg'].to_numpy(float))
    mean_azel = np.zeros(len(df), complex)
    for m, n in psf_field.SPIN_TERMS:
        a = (df[f'pf_eps_a{m}{n}_re'].to_numpy(float)
             + 1j * df[f'pf_eps_a{m}{n}_im'].to_numpy(float))
        # w = exp(i psi) w0 in Az/El.
        mean_azel += a * np.exp(1j * (m - n) * psi) * mom[(m, n)]
    return np.exp(-2j * psi) * mean_azel


def compare(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    d = y - x
    return {'n': int(ok.sum()), 'pearson_r': stats.pearsonr(x, y)[0],
            'spearman_rho': stats.spearmanr(x, y)[0], 'median_diff': np.median(d),
            'nmad_diff': nmad(d)}


def heat(ax, x, y, xlabel, ylabel, title, unit):
    ok = np.isfinite(x) & np.isfinite(y)
    lo, hi = np.percentile(np.r_[x[ok], y[ok]], [0.5, 99.5])
    ax.hexbin(x[ok], y[ok], gridsize=120, extent=(lo, hi, lo, hi), bins='log',
              mincnt=1, cmap='viridis')
    ax.plot([lo, hi], [lo, hi], 'r-', lw=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal')
    s = compare(x, y)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.text(0.03, 0.97, f"n = {s['n']}\nPearson r = {s['pearson_r']:.3f}\n"
            f"Spearman rho = {s['spearman_rho']:.3f}\n"
            f"median(psf_field - RubinTV) = {s['median_diff']:+.4f} {unit}\n"
            f"nmad(psf_field - RubinTV) = {s['nmad_diff']:.4f} {unit}",
            transform=ax.transAxes, va='top', fontsize=8,
            bbox=dict(fc='w', alpha=0.8, lw=0))


def per_ccd(g, rot, geom):
    """Per-CCD Az/El positions [deg], ε [dimensionless] and FWHM [arcsec], 181 CCDs."""
    g = g[~g.detector.isin(psf_field.CORNER_DETECTORS)]
    det = g.detector.to_numpy(int)
    r = azel_rotation(rot)
    pos = np.array([geom[d]['fa'] for d in det]) @ r.T
    jac = np.array([geom[d]['jac'] for d in det])
    ixx, iyy, ixy = (g[c].to_numpy(float) for c in ('psf_ixx', 'psf_iyy', 'psf_ixy'))
    m_pix = np.stack([np.stack([ixx, ixy], -1), np.stack([ixy, iyy], -1)], -2)
    m = r @ jac @ m_pix @ np.transpose(jac, (0, 2, 1)) @ r.T
    t = m[:, 0, 0] + m[:, 1, 1]
    eps = ((m[:, 0, 0] - m[:, 1, 1]) + 2j * m[:, 0, 1]) / t
    fwhm = 2.3548 * (m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] ** 2) ** 0.25
    return pos, eps, fwhm, t


def model_eps(row, pos):
    w = (pos[:, 0] + 1j * pos[:, 1]) / psf_field.R0_DEG
    a = np.array([row[f'pf_eps_a{m}{n}_re'] + 1j * row[f'pf_eps_a{m}{n}_im']
                  for m, n in psf_field.SPIN_TERMS])
    return psf_field._design(w, 2) @ a


def model_t(row, pos):
    w = (pos[:, 0] + 1j * pos[:, 1]) / psf_field.R0_DEG
    c = np.array([row['pf_t_a00'], row['pf_t_a10_re'], row['pf_t_a10_im'], row['pf_t_a11'],
                  row['pf_t_a20_re'], row['pf_t_a20_im']])
    return psf_field._design(w, 0) @ c


def whiskers(ax, pos, eps, title, scale=4.0):
    ang = np.angle(eps) / 2
    L = np.abs(eps) * scale
    dx, dy = L * np.cos(ang) / 2, L * np.sin(ang) / 2
    ax.plot(np.c_[pos[:, 0] - dx, pos[:, 0] + dx].T, np.c_[pos[:, 1] - dy,
            pos[:, 1] + dy].T, 'k-', lw=1.2)
    ax.plot([-1.9, -1.9 + 0.1 * scale], [2.05, 2.05], 'r-', lw=2)
    ax.text(-1.9, 2.12, '|e| = 0.1', color='r', fontsize=7)
    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-2.25, 2.25)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('ΔAz [deg]')
    ax.set_ylabel('ΔEl [deg]')


def scatter_map(ax, fig, pos, v, title, vmin, vmax, cmap, clabel, psi_deg):
    # Square marker turned with the CCD grid.
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=v, s=120, marker=(4, 0, 45 + psi_deg),
                    vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-2.25, 2.25)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('ΔAz [deg]')
    fig.colorbar(sc, ax=ax, shrink=0.8, label=clabel)


def part1(pdf, run):
    cols = (['pf_psi_deg', 'pf_fwhm_p50', 'pf_fwhm_95_05', 'pf_eps_frac', 'pf_t_a00',
             'pf_t_a11', 'pf_t_a10_re', 'pf_t_a10_im', 'pf_t_rms', 'pf_n_ccd']
            + [f'pf_eps_a{m}{n}_{p}' for m, n in psf_field.SPIN_TERMS for p in ('re', 'im')])
    db = reader.catalog_db_path(build='live')
    va = reader.visits(columns=cols, db_path=db)
    va = va[np.isfinite(va['pf_eps_a00_re'])]
    rtv = load_rubintv(sorted(va['day_obs'].unique()))
    df = va.merge(rtv, on=['day_obs', 'seq_num'], how='inner')
    geom = psf_field.camera_geometry()
    e = model_mean_pixel_eps(df, ccd_moments_w0(geom))
    df['pf_e1_pix'], df['pf_e2_pix'] = e.real, e.imag
    df.to_parquet(run.path / 'joined.parquet')

    pairs = [('rtv_e1', 'pf_e1_pix', 'e1, pixel frame', ''),
             ('rtv_e2', 'pf_e2_pix', 'e2, pixel frame', ''),
             ('rtv_fwhm', 'pf_fwhm_p50', 'FWHM', 'arcsec'),
             ('rtv_grad', 'pf_fwhm_95_05', 'gradient sqrt(p95^2 - p05^2)', 'arcsec')]
    rows = []
    for a, b, name, unit in pairs:
        s = compare(df[a].to_numpy(float), df[b].to_numpy(float))
        rows.append({'quantity': name, 'rubintv': a, 'psf_field': b,
                     'units': unit or 'dimensionless', **s})
    st = pd.DataFrame(rows)

    # Which psf_field terms the RubinTV gradient follows.
    g = df['rtv_grad'].to_numpy(float)
    t_grad = 2 * np.hypot(df['pf_t_a10_re'], df['pf_t_a10_im']).to_numpy(float)
    tracks = []
    for name, v in [('|T gradient| 2|a10| [arcsec^2 per R0]', t_grad),
                    ('T bowl a11 [arcsec^2]', df['pf_t_a11'].to_numpy(float)),
                    ('T fit residual rms [arcsec^2]', df['pf_t_rms'].to_numpy(float)),
                    ('T a00 [arcsec^2]', df['pf_t_a00'].to_numpy(float))]:
        ok = np.isfinite(g) & np.isfinite(v)
        tracks.append({'quantity': f'PSF gradient vs {name}', 'n': int(ok.sum()),
                       'pearson_r': stats.pearsonr(g[ok], v[ok])[0],
                       'spearman_rho': stats.spearmanr(g[ok], v[ok])[0]})
    tr = pd.DataFrame(tracks)
    pd.concat([st, tr], ignore_index=True).to_csv(run.path / 'stats.csv', index=False)

    lines = [f"Exposures in both psf_field (v1/live) and the RubinTV sidecar: {len(df)}",
             f"nights {df.day_obs.min()} to {df.day_obs.max()}", '',
             'RubinTV against psf_field (difference = psf_field - RubinTV):', '']
    lines.append(f"{'quantity':32s} {'units':13s} {'n':>7s} {'r':>6s} {'rho':>6s} "
                 f"{'median diff':>12s} {'nmad diff':>10s}")
    for r in rows:
        lines.append(f"{r['quantity']:32s} {r['units']:13s} {r['n']:7d} "
                     f"{r['pearson_r']:6.3f} {r['spearman_rho']:6.3f} "
                     f"{r['median_diff']:+12.4f} {r['nmad_diff']:10.4f}")
    lines += ['', 'RubinTV PSF gradient [arcsec] against psf_field terms of T = Ixx + Iyy:', '']
    for r in tracks:
        lines.append(f"{r['quantity']:62s} n = {r['n']:6d}  r = {r['pearson_r']:6.3f}  "
                     f"rho = {r['spearman_rho']:6.3f}")
    lines += ['', 'Definitions:',
              '  RubinTV e1, e2: mean over all CCDs of (Ixx-Iyy)/T, 2Ixy/T, pixel moments,',
              '    no Jacobian, no corner cut, no outlier rejection.',
              '  psf_field e1, e2: Tukey-fit eps model (Az/El, camera Jacobian) averaged',
              '    over the 181 CCD centres, rotated back to pixel axes by exp(-2i psi).',
              '  RubinTV FWHM: mean psfSigma x 2.3548 x median WCS pixel scale.',
              '  psf_field FWHM: median over 181 CCDs of 2.3548 det(M)^(1/4), M in arcsec^2.',
              '  gradient: sqrt(p95^2 - p05^2) of per-CCD FWHM; 189 (RubinTV), 181 CCDs.']
    text_page(pdf, 'psf_field against RubinTV: summary', lines)

    fig, axs = plt.subplots(2, 2, figsize=(11, 10))
    labels = {'rtv_e1': 'RubinTV PSF e1 [dimensionless]',
              'rtv_e2': 'RubinTV PSF e2 [dimensionless]',
              'rtv_fwhm': 'RubinTV PSF FWHM [arcsec]',
              'rtv_grad': 'RubinTV PSF gradient [arcsec]',
              'pf_e1_pix': 'psf_field model mean e1, pixel frame [dimensionless]',
              'pf_e2_pix': 'psf_field model mean e2, pixel frame [dimensionless]',
              'pf_fwhm_p50': 'psf_field FWHM median over CCDs [arcsec]',
              'pf_fwhm_95_05': 'psf_field sqrt(p95^2 - p05^2) of FWHM [arcsec]'}
    for ax, (a, b, name, unit) in zip(axs.flat, pairs):
        heat(ax, df[a].to_numpy(float), df[b].to_numpy(float), labels[a], labels[b],
             f'{name}: psf_field vs RubinTV', unit)
    fig.suptitle('psf_field against RubinTV Rapid Analysis, every exposure in both')
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (v, name) in zip(axs, [(t_grad, '|T gradient| 2|a10| [arcsec^2 per 1.75 deg]'),
                                   (df['pf_t_rms'].to_numpy(float),
                                    'T fit residual rms [arcsec^2]')]):
        ok = np.isfinite(g) & np.isfinite(v)
        xr = np.percentile(v[ok], [0.5, 99.5])
        yr = np.percentile(g[ok], [0.5, 99.5])
        ax.hexbin(v[ok], g[ok], gridsize=100, extent=(*xr, *yr), bins='log', mincnt=1)
        ax.set_xlabel('psf_field ' + name)
        ax.set_ylabel('RubinTV PSF gradient [arcsec]')
        ax.set_title(f'RubinTV PSF gradient vs psf_field {name.split(" [")[0]}',
                     fontsize=9)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return st, tr, len(df)


def part2(pdf, run):
    cdb = make_consdb_client('auto')
    seqs = ','.join(str(s) for s in SEQ_NUMS)
    ccd = cdb.query(
        'SELECT v.seq_num, c.detector, q.psf_ixx, q.psf_iyy, q.psf_ixy, '
        'vq.physical_rotator_angle AS rot '
        'FROM cdb_lsstcam.ccdvisit1 c '
        'JOIN cdb_lsstcam.ccdvisit1_quicklook q ON q.ccdvisit_id = c.ccdvisit_id '
        'JOIN cdb_lsstcam.visit1 v ON v.visit_id = c.visit_id '
        'JOIN cdb_lsstcam.visit1_quicklook vq ON vq.visit_id = c.visit_id '
        f'WHERE v.day_obs = {DAY_OBS} AND v.seq_num IN ({seqs})').to_pandas()
    for c in ('psf_ixx', 'psf_iyy', 'psf_ixy', 'rot'):
        ccd[c] = pd.to_numeric(ccd[c], errors='coerce')
    ccd['detector'] = ccd['detector'].astype(int)
    va = reader.visits(day_obs_range=(DAY_OBS, DAY_OBS),
                       db_path=reader.catalog_db_path(build='live'),
                       columns=list(psf_field.column_names()))
    va = va.set_index('seq_num')
    geom = psf_field.camera_geometry()
    root = repo_root()
    text_page(pdf, f'Focal-plane maps, {DAY_OBS} seq {", ".join(map(str, SEQ_NUMS))}', [
        'Top row: whiskers of the per-CCD PSF-model distortion eps from ConsDB (camera',
        'Jacobian, rotated to Az/El, 181 CCDs), the psf_field eps model at the CCD centres,',
        'and the residual. Whisker length is |eps|, angle arg(eps)/2 from +Az toward +El.',
        'Bottom row: per-CCD e1, e2 (Az/El) and FWHM. Right: the RubinTV psf_shape_azel',
        'page (per star, Az/El; its e1 and e2 panels share our frame and colour range).'])
    lines = []
    for seq, g in ccd.groupby('seq_num'):
        g = g.dropna(subset=['psf_ixx'])
        row = va.loc[int(seq)]
        rot = float(g.rot.iloc[0])
        pos, eps, fwhm, t = per_ccd(g, rot, geom)
        mod = model_eps(row, pos)
        tm = model_t(row, pos)
        res = eps - mod
        lines.append(f"seq {seq}: rotator {rot:+.1f} deg, {len(eps)} CCDs, "
                     f"mean|eps| {np.mean(np.abs(eps)):.4f}, rms|eps - model| "
                     f"{np.sqrt(np.mean(np.abs(res) ** 2)):.4f} (dimensionless); "
                     f"pf_eps_frac {row['pf_eps_frac']:.3f}")

        fig = plt.figure(figsize=(17, 11))
        gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.5])
        ax = fig.add_subplot(gs[0, 0])
        whiskers(ax, pos, eps, 'ConsDB per-CCD eps, Az/El')
        ax = fig.add_subplot(gs[0, 1])
        whiskers(ax, pos, mod, 'psf_field eps model at CCD centres')
        ax = fig.add_subplot(gs[0, 2])
        whiskers(ax, pos, res, 'residual eps - model', scale=4.0)
        ax = fig.add_subplot(gs[1, 0])
        scatter_map(ax, fig, pos, eps.real, 'ConsDB e1 (Az/El)', -0.2, 0.2, 'bwr', 'e1',
                    row['pf_psi_deg'])
        ax = fig.add_subplot(gs[1, 1])
        scatter_map(ax, fig, pos, eps.imag, 'ConsDB e2 (Az/El)', -0.2, 0.2, 'bwr', 'e2',
                    row['pf_psi_deg'])
        ax = fig.add_subplot(gs[1, 2])
        lo, hi = np.percentile(fwhm, [1, 99])
        scatter_map(ax, fig, pos, fwhm, 'ConsDB FWHM [arcsec]', lo, hi, 'viridis',
                    'FWHM [arcsec]', row['pf_psi_deg'])
        ax.text(0.02, 0.02, f'model T range {tm.min():.3f} to {tm.max():.3f} arcsec^2',
                transform=ax.transAxes, fontsize=7)
        ax = fig.add_subplot(gs[:, 3])
        ax.imshow(mpimg.imread(root / RUBINTV_PNG.format(seq=int(seq))))
        ax.axis('off')
        ax.set_title('RubinTV psf_shape_azel (per star)', fontsize=10)
        fig.suptitle(f'{DAY_OBS} seq {seq}: per-CCD eps, psf_field model and residual '
                     f'(Az/El, rotator {rot:+.1f} deg) beside RubinTV')
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.text(0.01, 0.005, lines[-1], fontsize=9)
        pdf.savefig(fig)
        if int(seq) == SEQ_NUMS[0]:
            fig.savefig(run.path / f'maps_{DAY_OBS}_{int(seq)}.png', dpi=90)
        plt.close(fig)
    return lines


def main():
    run = study_run('nightlyiq/psf_field_check', 'psf_field_vs_rubintv')
    with PdfPages(run.path / 'psf_field_vs_rubintv.pdf') as pdf:
        st, tr, n = part1(pdf, run)
        lines = part2(pdf, run)
    print(st.to_string())
    print(tr.to_string())
    print('\n'.join(lines))
    print(run.path)


if __name__ == '__main__':
    main()
