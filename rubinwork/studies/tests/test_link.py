"""Tests for ``python -m rubinwork.studies link``.

Every test works in a temporary git checkout carrying the real ``.gitignore``, and a
temporary ``RUBINWORK_DATA``, never in the real tree.
"""

import os
import shutil
import subprocess

import pytest

from rubinwork.studies import core, link
from rubinwork.studies.__main__ import main

STUDIES = ("aos/alpha", "aos/beta", "camera/gamma")


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True,
                          capture_output=True, text=True).stdout


@pytest.fixture
def checkout(tmp_path):
    """A committed git repo with three studies and the real .gitignore."""
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copy(core.repo_root() / ".gitignore", root / ".gitignore")
    for name in STUDIES:
        (root / name).mkdir(parents=True)
        (root / name / core.STUDY_FILE).write_text("---\n---\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return root


def test_laptop_layout_relative_and_untracked(checkout, monkeypatch):
    monkeypatch.setenv("RUBINWORK_DATA", str(checkout / "dataroot"))
    results = link.link_studies(checkout)
    assert [r.status for r in results] == ["linked"] * 3
    out = checkout / "aos/alpha/output"
    assert os.readlink(out) == "../../dataroot/studies/aos/alpha"
    assert out.resolve() == (checkout / "dataroot/studies/aos/alpha").resolve()
    assert out.is_dir()
    assert git(checkout, "status", "--porcelain", "--ignored=no") == ""
    # Run again: nothing to do.
    assert [r.status for r in link.link_studies(checkout)] == ["ok"] * 3


def test_outside_data_root_absolute(checkout, tmp_path, monkeypatch):
    monkeypatch.setenv("RUBINWORK_DATA", str(tmp_path / "data"))
    link.link_studies(checkout)
    assert os.readlink(checkout / "camera/gamma/output") == str(
        tmp_path / "data/studies/camera/gamma")
    assert git(checkout, "status", "--porcelain", "--ignored=no") == ""


def test_dry_run_changes_nothing(checkout, tmp_path, monkeypatch):
    monkeypatch.setenv("RUBINWORK_DATA", str(tmp_path / "data"))
    results = link.link_studies(checkout, dry_run=True)
    assert [r.status for r in results] == ["linked"] * 3
    assert not (checkout / "aos/alpha/output").exists()
    assert not (tmp_path / "data").exists()


def test_existing_output_left_alone(checkout, tmp_path, monkeypatch):
    monkeypatch.setenv("RUBINWORK_DATA", str(tmp_path / "data"))
    (checkout / "aos/alpha/output").symlink_to(tmp_path / "elsewhere")
    (checkout / "aos/beta/output").mkdir()
    status = {r.study: r.status for r in link.link_studies(checkout)}
    assert status == {"aos/alpha": "other", "aos/beta": "not-link",
                      "camera/gamma": "linked"}
    assert os.readlink(checkout / "aos/alpha/output") == str(tmp_path / "elsewhere")


def test_cli_reports_problems(checkout, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RUBINWORK_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(link, "repo_root", lambda: checkout)
    assert main(["link", "-n"]) == 0
    assert "would link aos/alpha/output" in capsys.readouterr().out
    (checkout / "aos/alpha/output").mkdir()
    assert main(["link"]) == 1
    assert "not-link   aos/alpha/output" in capsys.readouterr().out
