"""Make each study's ``output`` link in this checkout.

Every ``<topic>/<study>/`` has a gitignored ``output`` symlink to
``<data root>/studies/<topic>/<study>``. ``new`` makes it when the study is created,
but a link is not tracked, so another clone (the laptop) has none. This makes the
missing ones, for the data root of wherever it runs (``$RUBINWORK_DATA``)::

    python -m rubinwork.studies link        # make the missing links
    python -m rubinwork.studies link -n     # only show what it would do

On the laptop, ``RUBINWORK_DATA`` is ``<clone>/dataroot`` (also gitignored), where
``claude-send -R`` delivers study output. A data root inside the clone gets relative
links, so the clone can be moved. An ``output`` that is already there and points
somewhere else, or is not a link, is reported and left alone.
"""

import dataclasses
import os
import pathlib

from rubinwork.common.runs import data_root

from .core import find_studies, repo_root

__all__ = ["LinkResult", "link_studies"]


@dataclasses.dataclass(frozen=True)
class LinkResult:
    """What `link_studies` did for one study.

    Attributes
    ----------
    study : `str`
        ``<topic>/<study>``.
    status : `str`
        ``"ok"`` (already right), ``"linked"`` (made, or would be in a dry run),
        ``"other"`` (a link to somewhere else, left alone) or ``"not-link"`` (a file or
        directory, left alone).
    detail : `str`
        The link text made, or what is there now.
    """

    study: str
    status: str
    detail: str


def _link_text(link, target, root):
    """Relative link text when the target is inside the checkout, else absolute."""
    try:
        target.relative_to(root)
    except ValueError:
        return str(target)
    return os.path.relpath(target, link.parent)


def link_studies(root=None, dry_run=False):
    """Make every study's missing ``output`` link.

    Parameters
    ----------
    root : `str` or `pathlib.Path`, optional
        Repository root, `repo_root` by default.
    dry_run : `bool`, optional
        Report what would be made, change nothing.

    Returns
    -------
    results : `list` [`LinkResult`]
        One per study, in `find_studies` order.
    """
    root = pathlib.Path(root).absolute() if root else repo_root()
    studies_root = data_root().absolute() / "studies"
    results = []
    for path in find_studies(root):
        directory = path.parent
        name = directory.relative_to(root).as_posix()
        link = directory / "output"
        target = studies_root / name
        if link.is_symlink():
            if os.path.realpath(link) == os.path.realpath(target):
                results.append(LinkResult(name, "ok", os.readlink(link)))
            else:
                results.append(LinkResult(name, "other", os.readlink(link)))
            continue
        if link.exists():
            kind = "directory" if link.is_dir() else "file"
            results.append(LinkResult(name, "not-link", f"a {kind}"))
            continue
        text = _link_text(link, target, root)
        if not dry_run:
            target.mkdir(parents=True, exist_ok=True)
            link.symlink_to(text)
        results.append(LinkResult(name, "linked", text))
    return results
