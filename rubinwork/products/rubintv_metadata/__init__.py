"""The ``rubintv_metadata`` product: a copy of RubinTV's per-night sidecar metadata.

An external, incremental product. RubinTV (rubintv_production) writes one JSON file per
night at the Summit, ``/project/rubintv/LSSTCam/sidecar_metadata/dayObs_YYYYMMDD.json``:
a dict keyed by ``seq_num`` (as a string) of the table RubinTV shows for each exposure
(about 70 keys: pointing, PSF, zero point, mount, AOS). These files are not in the
Consolidated Database (ConsDB) or the Butler, so they are copied here unchanged.

Variant ``lsstcam``, build ``live``: one flat directory of ``dayObs_*.json`` that grows as
nights are pushed. Its manifest lists every night held and when its file was copied;
rewrite it after each push with

    python -m rubinwork.products.rubintv_metadata.register

The pointing offsets, from ``oneOffProcessing.publishPointingOffsets``, compare the raw
WCS (built from the header's encoder-derived boresight and rotation) with the
plate-solved visit-image WCS at the raw WCS's reference pixel:

- ``delta Ra (arcsec)``: raw minus fitted right ascension [arcsec of RA, no cos Dec];
- ``delta Dec (arcsec)``: raw minus fitted declination [arcsec];
- ``delta Rot (arcsec)``: the size of the relative rotation, unsigned [arcsec];
- the string ``"nan"`` where the plate solve failed or did not run.

Pushing new nights from the Summit (rsync is not installed there; this needs only tar
and ssh). It sends the files changed in the last 14 days, so it also refreshes nights
RubinTV updated after an earlier push:

    cd /project/rubintv/LSSTCam/sidecar_metadata && \\
        find . -maxdepth 1 -name 'dayObs_*.json' -mtime -14 -print0 | \\
        tar --null -czf - -T - | \\
        ssh roodman@s3dfdtn.slac.stanford.edu \\
        "tar -xzf - -C /sdf/group/rubin/u/roodman/LSST/rubin-work/products/rubintv_metadata/lsstcam/live/"

then, on S3DF, run the register command above.
"""

from .reader import (PRODUCT, VARIANT, build_dir, load_night, night_path, nights,
                     pointing_offsets)

__all__ = ["PRODUCT", "VARIANT", "build_dir", "load_night", "night_path", "nights",
           "pointing_offsets"]
