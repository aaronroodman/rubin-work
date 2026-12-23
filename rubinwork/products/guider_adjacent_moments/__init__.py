"""The ``guider_adjacent_moments`` product: PSF star moments on the CCD beside each guider.

For each science visit and each guide sensor, the galsim-HSM second and third moments of
the brightest clean stars on the adjacent science CCD, summarized as a median and an RMS.
It is the science-CCD half of the guider-versus-CCD moment comparison; the guider half is
`rubinwork.products.guider_moments`, measured with the same estimator,
`rubinwork.hsm_moments`.

**An incremental product**: the variant is the schema version, ``v1``, and nights are
partitions under ``products/guider_adjacent_moments/v1/nights/<YYYYMMDD>/``, each with its
own ``manifest.json``. Read it through `reader`::

    from rubinwork.products.guider_adjacent_moments import reader
    df = reader.load(20260706)

Build a night with ``Snakefile`` (run from the repository root, or through
``guider/run_snake.sh``)::

    snakemake -s rubinwork/products/guider_adjacent_moments/Snakefile --config night=20260706

A new night needs its RUN collection in ``builders/guider_science_collections.yaml``:
``builders/guider_science_collections.py`` rewrites the whole file, so pass it every night.
"""
