"""Shared utilities for rubin-work: a library, writing no data of its own.

``study_run`` makes a study's dated run directory; see `rubinwork.common.runs`.
"""

from .runs import latest_run, study_run  # noqa: F401
