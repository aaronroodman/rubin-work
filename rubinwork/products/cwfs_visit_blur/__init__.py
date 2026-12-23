"""The ``cwfs_visit_blur`` product: corner wavefront sensor (CWFS) blur per science visit.

Derived from one ``cwfs_science`` build: per visit, the median corner-CCD donut blur of
each side (intra-focal SW1, extra-focal SW0), the intra - extra difference paired raft by
raft, and the matching Zernike means. It is the per-visit table for correlating the
intra - extra blur with telemetry. Read it through `reader`::

    from rubinwork.products.cwfs_visit_blur import reader
    v = reader.load("d13-blitz_rso1071")

Build::

    python -m rubinwork.products.cwfs_visit_blur.builders.build --variant d13-blitz_rso1071
"""
