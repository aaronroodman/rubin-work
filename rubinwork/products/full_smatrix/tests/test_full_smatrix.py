"""Tests of the ``full_smatrix`` mode-directory helpers and configuration; no ray tracing."""
import numpy as np
import yaml
from astropy.io import fits

from rubinwork.products.full_smatrix import reader
from rubinwork.products.full_smatrix.builders import bendset, modes_zemax


def test_variant_dof_counts():
    full = reader.variant_config("bend_full")
    zemax = reader.variant_config("bend_zemax")
    assert reader.N_RIGID + full["n_m1m3"] + full["n_m2"] == 238
    assert reader.N_RIGID + zemax["nkeep_m1m3"] + zemax["nkeep_m2"] == 232
    assert reader.smatrix_name(232, "r") == "smatrix_dz_31_29_232_r"


def test_bend_yaml_selects_every_mode(tmp_path):
    radii = {"M1": (2.558, 4.18), "M2": (0.9, 1.71), "M3": (0.55, 2.508)}
    bendset.write_bend_yaml(tmp_path, radii, 5, 3)
    cfg = yaml.safe_load((tmp_path / "bend.yaml").read_text())
    assert cfg["use_m1m3_modes"] == [0, 1, 2, 3, 4]
    assert cfg["use_m2_modes"] == [0, 1, 2]
    assert cfg["M1"]["zk"] == {"R_outer": 4.18, "R_inner": 2.558, "file": "M1_bend_zk.fits.gz"}
    assert reader.mode_counts(tmp_path) == (5, 3)


def test_pad_modes_adds_zero_rows(tmp_path):
    zk = np.arange(3 * 4, dtype=float).reshape(3, 4)
    grid = np.ones((4, 3, 6, 6))
    fits.writeto(tmp_path / "M2_bend_zk.fits.gz", zk)
    fits.writeto(tmp_path / "M2_bend_grid.fits.gz", grid)
    bendset.pad_modes(tmp_path, "M2", 5)
    zk_p = fits.getdata(tmp_path / "M2_bend_zk.fits.gz")
    grid_p = fits.getdata(tmp_path / "M2_bend_grid.fits.gz")
    assert zk_p.shape == (5, 4) and grid_p.shape == (4, 5, 6, 6)
    assert np.array_equal(zk_p[:3], zk) and not zk_p[3:].any() and not grid_p[:, 3:].any()


def test_zemax_commands_carry_the_variant_flags(tmp_path):
    cmds = modes_zemax.commands(reader.variant_config("bend_zemax"), tmp_path)
    scripts = [c[1].rsplit("/", 1)[1] for c in cmds]
    assert scripts == ["M1M3_match_forces.py", "M1M3_decompose_sag.py",
                       "M1M3_format_for_batoid.py", "M2_match_forces.py",
                       "M2_decompose_sag.py", "M2_format_for_batoid.py"]
    m1 = cmds[0]
    assert m1[m1.index("--M1ptt") + 1] == "0" and m1[m1.index("--M3ptt") + 1] == "0"
    assert "--circular" not in cmds[1] and "--zk_simultaneous" not in cmds[1]
    assert cmds[2][cmds[2].index("--nkeep") + 1] == "153"
    assert cmds[5][cmds[5].index("--nkeep") + 1] == "69"


def test_ofc_dof_columns():
    cols = reader.ofc_dof_columns(153)
    assert len(cols) == 50 and cols[:10] == list(range(10))
    assert cols[29] == 10 + 26                       # M1M3 b19 is raw mode 26
    assert cols[47:] == [10 + 153 + 25, 10 + 153 + 26, 10 + 153 + 27]
