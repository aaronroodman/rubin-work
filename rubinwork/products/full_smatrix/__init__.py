"""The ``full_smatrix`` product: every M1M3 and M2 bending mode, and their sensitivity.

A build holds a ``bend/`` directory in the format ``batoid_rubin.LSSTBuilder(bend_dir=)``
reads (``bend.yaml`` plus Zernike, grid and coordinate FITS files per mirror) and the
double-Zernike sensitivity matrix of the 10 rigid-body DOF plus every mode, computed with
`rubinwork.smatrix.compute_smatrix.compute`. Two variants, two bases: ``bend_full``
(influence-matrix, 156 + 72 modes) and ``bend_zemax`` (ZEMAX/OFC, 153 + 69). Read it
through `reader`::

    from rubinwork.products.full_smatrix import reader
    sens = reader.load_smatrix("bend_zemax")        # (31, 29, 232), um per DOF unit
    bend_dir = reader.bend_dir("bend_zemax")        # for LSSTBuilder(bend_dir=...)

Build: ``builders/build.py``; the sensitivity stage is a batch job (``run_build.sbatch``).
"""
