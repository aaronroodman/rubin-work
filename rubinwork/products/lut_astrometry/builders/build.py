"""Build one ``lut_astrometry`` variant: the batoid image displacement of a ΔLUT.

    python -m rubinwork.products.lut_astrometry.builders.build --variant v24-cells-extrap140
"""
import argparse
import datetime
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml
from numpy.polynomial.polynomial import polyval2d

from ... import catalog, manifest
from .. import reader
from ....common import hexapod_lut
from ....common.utils import nmad
from ....smatrix.compute_smatrix import (DEFAULT_DATA_DIR, OFC_Y_SIGN_FLIP, _builder_kwargs)

N_HEX_DOF = 10
DOF_NAMES = ["m2_dz", "m2_dx", "m2_dy", "m2_rx", "m2_ry",
             "cam_dz", "cam_dx", "cam_dy", "cam_rx", "cam_ry"]
# MTAOS model._collimation_indices: the DOF that enter collOffset.
MTAOS_COLLIMATION_DOF = [1, 2, 3, 4, 6, 7, 8, 9]


def hardware_to_batoid(d):
    """Batoid DOF for hardware DOF `d` (stored S = −true S, with the dy, Ry hand flips)."""
    b = -np.asarray(d, float)
    b[[i for i in OFC_Y_SIGN_FLIP if i < len(b)]] *= -1.0
    return b


def er_dof(config, el, rot):
    """``elevation_rotation_coeffs`` part of the LUT in hardware DOF order, shape (n, 10)."""
    cols = []
    for sub in hexapod_lut.HEXAPODS.values():
        coeffs = config[sub]["elevation_rotation_coeffs"]
        for axis in hexapod_lut.DOF_AXES:
            c = np.asarray(coeffs[hexapod_lut.AXES.index(axis)], float)
            cols.append(polyval2d(el, rot, c))
    return np.column_stack(cols)


def _git_yaml(tag, path):
    text = subprocess.run(["git", "-C", str(hexapod_lut.config_repo()), "show", f"{tag}:{path}"],
                          check=True, capture_output=True, text=True).stdout
    return yaml.safe_load(text)


class Tracer:
    """Ray-bundle centroids on the detector for hardware hexapod DOF."""

    def __init__(self, vc):
        import batoid
        from batoid_rubin import LSSTBuilder
        os.environ["BATOID_RUBIN_DATA_DIR"] = DEFAULT_DATA_DIR
        self.batoid = batoid
        self.LSSTBuilder = LSSTBuilder
        self.fiducial = batoid.Optic.fromYaml(f"LSST_{vc['band']}.yaml")
        self.kwargs = _builder_kwargs(DEFAULT_DATA_DIR, "bend")
        self.wl = vc["wavelength_nm"] * 1e-9
        f = np.asarray(vc["field_deg"], float)
        fx, fy = np.meshgrid(f, f, indexing="xy")
        self.field = np.column_stack([fx.ravel(), fy.ravel()])   # (9, 2) [deg, OCS]
        self.nrad, self.naz = vc["nrad"], vc["naz"]

    def centroids(self, d_hw=None):
        """Centroids [µm, detector frame = OCS at rotator 0], shape (n_field, 2)."""
        if d_hw is None:
            optic = self.fiducial
        else:
            dof = np.zeros(50)
            dof[:N_HEX_DOF] = hardware_to_batoid(d_hw)
            optic = self.LSSTBuilder(self.fiducial, **self.kwargs).with_aos_dof(
                dof.tolist()).build()
        out = np.empty((len(self.field), 2))
        for k, (tx, ty) in enumerate(self.field):
            rv = self.batoid.RayVector.asPolar(
                optic=optic, wavelength=self.wl, theta_x=np.deg2rad(tx),
                theta_y=np.deg2rad(ty), nrad=self.nrad, naz=self.naz)
            r = optic.trace(rv)
            ok = ~r.vignetted
            out[k] = r.x[ok].mean() * 1e6, r.y[ok].mean() * 1e6
        return out


def affine(x0, d):
    """Fit d = t + A·(x0 − mean); returns rotation [arcsec], scale, shear1, shear2 [ppm], nMAD [µm]."""
    xc = x0 - x0.mean(axis=0)
    design = np.column_stack([np.ones(len(xc)), xc])
    coef, *_ = np.linalg.lstsq(design, d, rcond=None)
    a = coef[1:].T          # a[i, j] = d(d_i)/d(x_j)
    resid = d - design @ coef
    return {"rot_arcsec": np.rad2deg(0.5 * (a[1, 0] - a[0, 1])) * 3600.0,
            "scale_ppm": 0.5 * (a[0, 0] + a[1, 1]) * 1e6,
            "shear1_ppm": 0.5 * (a[0, 0] - a[1, 1]) * 1e6,
            "shear2_ppm": 0.5 * (a[0, 1] + a[1, 0]) * 1e6,
            "resid_nmad_um": float(nmad(resid.ravel()))}


def compute(variant):
    vc = reader.variant_config(variant)
    base = hexapod_lut.load_config(vc["base_lut_tag"], vc["base_lut_file"])
    nl = vc["new_lut"]
    new_dir = catalog.path(nl["product"], nl["variant"], nl["build"])
    with open(new_dir / nl["file"]) as f:
        new = yaml.safe_load(f)
    # Only elevation_rotation_coeffs may differ; else the ΔLUT has terms this omits.
    for sub in hexapod_lut.HEXAPODS.values():
        for key in ("azimuth_coeffs", "temperature_coeffs", "filter_offsets"):
            assert base[sub].get(key) == new[sub].get(key), f"{sub}.{key} differs"

    el = np.arange(vc["el_grid"][0], vc["el_grid"][1] + 1e-9, vc["el_grid"][2])
    rot = np.arange(vc["rot_grid"][0], vc["rot_grid"][1] + 1e-9, vc["rot_grid"][2])
    eg, rg = (a.ravel() for a in np.meshgrid(el, rot, indexing="ij"))
    ddof = er_dof(new, eg, rg) - er_dof(base, eg, rg)
    if (new_dir / "delta_lut.yaml").exists():
        with open(new_dir / "delta_lut.yaml") as f:
            check = er_dof(yaml.safe_load(f), eg, rg)
        assert np.allclose(ddof, check, atol=1e-3, rtol=1e-6), "ΔLUT != delta_lut.yaml"

    mat = np.asarray(_git_yaml(vc["mtaos_tag"], vc["mtaos_file"])["pointing_correction_matrix"],
                     float)[:N_HEX_DOF] * 1e3      # mm -> µm per unit DOF
    scale = vc["plate_scale_arcsec_per_mm"] * 1e-3  # arcsec per µm

    tr = Tracer(vc)
    x0 = tr.centroids()
    centre = int(np.argmin(np.hypot(*tr.field.T)))
    sens = np.empty((N_HEX_DOF, len(tr.field), 2))
    sens_rows = []
    for i, name in enumerate(DOF_NAMES):
        step = vc["sens_step"][name.split("_")[1]]
        d = np.zeros(N_HEX_DOF)
        d[i] = step
        sens[i] = (tr.centroids(d) - x0) / step
        for k, (fx, fy) in enumerate(tr.field):
            row = {"dof": i, "dof_name": name, "fx": fx, "fy": fy,
                   "dx": sens[i, k, 0], "dy": sens[i, k, 1]}
            if k == centre:
                row.update(mtaos_dx=mat[i, 0], mtaos_dy=mat[i, 1])
            sens_rows.append(row)

    disp_rows, sum_rows, ddof_rows = [], [], []
    max_nonlin = 0.0
    for e, r, dd in zip(eg, rg, ddof):
        disp = tr.centroids(dd) - x0
        lin = np.einsum("i,ikc->kc", dd, sens)
        max_nonlin = max(max_nonlin, float(np.abs(disp - lin).max()))
        for k, (fx, fy) in enumerate(tr.field):
            disp_rows.append({"el": e, "rot": r, "fx": fx, "fy": fy, "x0": x0[k, 0],
                              "y0": x0[k, 1], "dx": disp[k, 0], "dy": disp[k, 1]})
        m2 = dd[:5] @ sens[:5, centre]
        cam = dd[5:] @ sens[5:, centre]
        coll = np.zeros(N_HEX_DOF)
        coll[MTAOS_COLLIMATION_DOF] = dd[MTAOS_COLLIMATION_DOF]
        mt = coll @ mat
        sum_rows.append({"el": e, "rot": r,
                         "dx": disp[centre, 0], "dy": disp[centre, 1],
                         "ca": scale * disp[centre, 0], "ce": scale * disp[centre, 1],
                         "ca_m2": scale * m2[0], "ce_m2": scale * m2[1],
                         "ca_cam": scale * cam[0], "ce_cam": scale * cam[1],
                         "ca_mtaos": scale * mt[0], "ce_mtaos": scale * mt[1],
                         **affine(x0, disp)})
        ddof_rows.append({"el": e, "rot": r, **{f"ddof{i}": dd[i] for i in range(N_HEX_DOF)}})

    tables = {"delta_dof": pd.DataFrame(ddof_rows), "displacement": pd.DataFrame(disp_rows),
              "summary": pd.DataFrame(sum_rows), "sensitivity": pd.DataFrame(sens_rows)}
    config = {**vc, "max_nonlinearity_um": max_nonlin, "n_grid": int(len(eg)),
              "hardware_to_batoid": "b = -d, then dy and Ry (dof 2, 4, 7, 9) negated"}
    inputs = {nl["product"]: f"{nl['variant']}@{nl['build']}",
              "ts_config_mttcs": f"{vc['base_lut_tag']} (LUT), {vc['mtaos_tag']} (MTAOS)"}
    return tables, config, inputs


def build(variant, build=None, overwrite=False):
    """Compute one variant and write its build directory and manifest."""
    build = build or datetime.datetime.now(datetime.UTC).strftime("%Y%m%d")
    out = reader.build_dir(variant, build)
    if (out / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"{out} already has a manifest; pass --overwrite")
    tables, config, inputs = compute(variant)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    manifest.write(out, product=reader.PRODUCT, variant=variant, build=build,
                   config=config, inputs=inputs)
    return out, tables, config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rubinwork.products.lut_astrometry.builders.build",
                                 description="Build lut_astrometry variants.")
    ap.add_argument("--variant", nargs="+", required=True)
    ap.add_argument("--build", default=None, help="Build name (default: today, YYYYMMDD)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    for variant in args.variant:
        out, tables, config = build(variant, args.build, args.overwrite)
        s = tables["summary"]
        print(f"wrote {out}: {config['n_grid']} grid points; max nonlinearity "
              f"{config['max_nonlinearity_um']:.2e} µm; boresight |(ca, ce)| up to "
              f"{np.hypot(s.ca, s.ce).max():.2f} arcsec")
    return 0


if __name__ == "__main__":
    sys.exit(main())
