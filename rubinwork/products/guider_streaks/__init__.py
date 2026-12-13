"""The ``guider_streaks`` product: guide-star readout streaks, night by night.

A bright guide star keeps illuminating its row while the ROI is read out, so the
readout streak samples the star's serial-direction centroid every slow line, 0.727 ms for
a 200-column ROI (`rubinwork.guider_readout`, `rubinwork.guider_streak`). A night's build
reads every ``guider_raw`` file once and writes a census of all of them plus, for the
selected stars, the raw streak cutouts, per-row series and spectra.

**An incremental product**: the variant is the schema version, ``v1``, and nights are
partitions under ``products/guider_streaks/v1/nights/<YYYYMMDD>/``, each with its own
``manifest.json``. Read it through `reader`::

    from rubinwork.products.guider_streaks import reader
    census = reader.load("census", 20261127)
"""
