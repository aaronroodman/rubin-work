"""Tests of ``guider_adjacent_moments`` that need no Butler.

A night with no processed science collection takes the builder's early path (an empty
table, then the manifest), which exercises the output directory, the manifest and the
reader without touching the Butler.
"""
import json
import pathlib

import pandas as pd
import pytest
import yaml

from rubinwork.products.guider_adjacent_moments import reader, write_manifest
from rubinwork.products.guider_adjacent_moments.builders import build_night

PRODUCT_DIR = pathlib.Path(reader.__file__).parent
EMPTY_NIGHT = 20260702
"""A night the collections file lists with no processed visits."""


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    """A temporary data root, with ``products/`` in place."""
    monkeypatch.setenv("RUBINWORK_DATA", str(tmp_path))
    (tmp_path / "products").mkdir()
    return tmp_path


def test_variant_config_names_files_that_exist():
    assert reader.PRODUCT_VARIANT in reader.variants()
    adjacent = yaml.safe_load(open(reader.config_path("adjacent_ccds")))
    assert len(adjacent) == 8
    assert all(isinstance(v["adjacent_ccd"], int) for v in adjacent.values())
    collections = yaml.safe_load(open(reader.config_path("collections")))
    assert collections[EMPTY_NIGHT]["n_visits"] == 0


def test_empty_night_registers_in_the_catalog(data_root):
    assert build_night.main(["--night", str(EMPTY_NIGHT)]) == 0
    assert reader.nights() == [EMPTY_NIGHT]
    assert len(reader.load(EMPTY_NIGHT)) == 0
    manifest = json.loads((reader.night_dir(EMPTY_NIGHT) / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["config"]["collection"] is None
    assert manifest["config"]["snr_min"] == reader.variant_config()["snr_min"]


def test_scratch_build_writes_no_manifest(data_root, tmp_path):
    scratch = tmp_path / "scratch"
    assert build_night.main(["--night", str(EMPTY_NIGHT), "--night-root", str(scratch)]) == 0
    assert (scratch / reader.night_file(EMPTY_NIGHT)).exists()
    assert not (scratch / "manifest.json").exists()
    assert reader.nights() == []
    with pytest.raises(ValueError):
        write_manifest.write(EMPTY_NIGHT, scratch)


def test_a_built_night_is_kept_unless_overwrite(data_root):
    build_night.main(["--night", str(EMPTY_NIGHT)])
    manifest = reader.night_dir(EMPTY_NIGHT) / "manifest.json"
    first = manifest.read_text()
    build_night.main(["--night", str(EMPTY_NIGHT), "--limit", "3"])
    assert manifest.read_text() == first
    build_night.main(["--night", str(EMPTY_NIGHT), "--limit", "3", "--overwrite"])
    assert json.loads(manifest.read_text())["config"]["build_options"] == {"limit": 3}


def test_load_nights_skips_empty_nights(data_root):
    build_night.main(["--night", str(EMPTY_NIGHT)])
    night = 20260706
    directory = reader.night_dir(night)
    directory.mkdir(parents=True)
    pd.DataFrame({"expId": [2026070600044] * 2, "guider": ["R00_SG0", "R00_SG1"],
                  "adjacent_ccd": [3, 28], "T_ccd": [0.5, 0.6]}).to_parquet(
        directory / reader.night_file(night), index=False)
    write_manifest.write(night, directory, collection="LSSTCam/runs/test")
    every = reader.load_nights()
    assert reader.nights() == [EMPTY_NIGHT, night]
    assert len(every) == 2 and "T_ccd" in every.columns


def test_snakefile_builds_one_night_with_limit_as_a_param():
    text = (PRODUCT_DIR / "Snakefile").read_text()
    declared = {ln.split()[1].rstrip(":") for ln in text.splitlines()
                if ln.startswith("rule ")}
    assert declared == {"all", "build"}
    assert "limit=LIMIT" in text


def test_builder_has_no_path_insert():
    text = (PRODUCT_DIR / "builders" / "build_night.py").read_text()
    assert not any(ln.strip().startswith("sys.path") for ln in text.splitlines())
