"""repo_root() finds the rubin-work root from anywhere inside it.

The marker once included a top-level common/ directory; when that moved into
rubinwork/common (07b97592) every repo_root() call failed. These tests pin the
marker to files that exist only at the root.
"""
import pathlib
import sys

import pytest

from rubinwork.common.utils import repo_root

ROOT = pathlib.Path(__file__).resolve().parents[3]


def test_root_has_the_markers():
    assert (ROOT / 'pyproject.toml').is_file() and (ROOT / 'rubinwork').is_dir()


@pytest.mark.parametrize('sub', [
    '.',
    'aos',                                     # a topic dir, which has its own CLAUDE.md
    'rubinwork/common',
    'rubinwork/common/utils.py',               # a file, as from __file__
])
def test_found_from_inside(sub):
    assert repo_root(ROOT / sub) == ROOT


def test_found_from_a_study_dir():
    study = next(p.parent for p in ROOT.glob('*/*/study.md'))
    assert repo_root(study) == ROOT


def test_found_from_cwd(monkeypatch):
    monkeypatch.chdir(ROOT / 'aos')
    assert repo_root() == ROOT


def test_outside_the_repo_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        repo_root(tmp_path)


def test_leaves_sys_path_alone(monkeypatch):
    monkeypatch.setattr(sys, 'path', [p for p in sys.path if p != str(ROOT)])
    before = list(sys.path)
    repo_root(ROOT / 'aos')
    assert sys.path == before
