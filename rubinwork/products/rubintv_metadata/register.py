"""Rewrite the ``rubintv_metadata`` manifest after a push of new nights from the Summit.

    python -m rubinwork.products.rubintv_metadata.register
"""
import argparse
import datetime
import sys

from .. import catalog, manifest
from . import reader

SOURCE = "summit:/project/rubintv/LSSTCam/sidecar_metadata/dayObs_YYYYMMDD.json"


def register(variant=reader.VARIANT, build=reader.BUILD):
    d = reader.build_dir(variant, build)
    days = reader.nights(variant, build)
    copied = {str(day): datetime.datetime.fromtimestamp(
        reader.night_path(day, variant, build).stat().st_mtime, datetime.UTC
    ).strftime("%Y-%m-%dT%H:%M:%SZ") for day in days}
    config = {"source": SOURCE, "n_nights": len(days), "first_night": days[0],
              "last_night": days[-1], "file_mtime_utc": copied}
    manifest.write(d, product=reader.PRODUCT, variant=variant, build=build, config=config,
                   files=[f"dayObs_{day}.json" for day in days])
    catalog.set_current(reader.PRODUCT, variant, build)
    return d, days


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rubinwork.products.rubintv_metadata.register",
                                 description=__doc__.splitlines()[0])
    ap.add_argument("--variant", default=reader.VARIANT)
    ap.parse_args(argv)
    d, days = register()
    print(f"registered {d}: {len(days)} nights, {days[0]} to {days[-1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
