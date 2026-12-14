"""Build one night of ``guider_streaks``.

Reads every ``guider_raw`` file of the night once: from the Butler, or, for files the
Butler does not list or can no longer serve, from the per-exposure raw zips under
``raw_zip_root`` (``MC_O_<night>_<seq>.zip``, member ``..._<det>_guider.fits``). Writes the
census of all files and,
for the stars the selection keeps, a trace FITS file each plus the night's series and
spectra tables. The catalog partition gets a manifest at the end; any other
``--night-root`` is a scratch build and gets none.

Command line, from the repository root::

    python -m rubinwork.products.guider_streaks.builders.build_night --night 20261127
    python -m rubinwork.products.guider_streaks.builders.build_night --night 20261127 \\
        --night-root /tmp/gs_test --limit 20
"""

import argparse
import concurrent.futures as cf
import dataclasses
import pathlib
import sys
import threading
import time
import zipfile

import numpy as np
import pandas as pd

from rubinwork import guider_streak as gs
from rubinwork.guider_readout import GuiderTiming, star_crossing

from .. import reader, write_manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--night", type=int, required=True, help="day_obs YYYYMMDD")
    p.add_argument("--variant", default=reader.PRODUCT_VARIANT)
    p.add_argument("--night-root", default=None, help="output directory (default: catalog)")
    p.add_argument("--limit", type=int, default=0, help="first N exposures only")
    p.add_argument("--exposures", default="", help="comma-separated exposure ids only")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--overwrite", action="store_true",
                   help="rebuild a night that already has a complete manifest")
    return p.parse_args(argv)


def write_trace(path, cube, row, stmp_mjd, timing):
    """One selected star: raw cutout, per-stamp and per-row tables, census row."""
    import fitsio

    cut, col0 = gs.cutout(cube, row["star_col"])
    k = np.arange(cube.shape[0])
    stamps = np.zeros(len(k), dtype=[("stamp", "i4"), ("stmp_mjd", "f8"),
                                     ("readout_mjd", "f8")])
    stamps["stamp"] = k
    stamps["stmp_mjd"] = stmp_mjd
    stamps["readout_mjd"] = row["stamp0_mjd"] + k * row["period_s"] / 86400.0
    tm, dwell, in_cycle = star_crossing(row["star_row"], row["roirow"], row["roirows"],
                                        row["roicols"], row["period_s"], timing,
                                        row["roiflush"] or 2)
    rows = np.zeros(len(tm), dtype=[("row", "i4"), ("t_from_stmp_s", "f8"),
                                    ("dwell_s", "f8"), ("in_cycle", "i1")])
    rows["row"] = np.arange(len(tm))
    rows["t_from_stmp_s"], rows["dwell_s"], rows["in_cycle"] = tm, dwell, in_cycle
    cen = {k_: (v if not isinstance(v, (bool, np.bool_)) else int(v)) for k_, v in row.items()}
    cen_arr = np.array([tuple(str(v) if isinstance(v, str) else v for v in cen.values())],
                       dtype=[(k_, f"U{max(len(v), 1)}" if isinstance(v, str) else
                               ("f8" if isinstance(v, float) else "i8"))
                              for k_, v in cen.items()])
    hdr = [dict(name="COL0", value=int(col0), comment="ROI column of cutout column 0"),
           dict(name="EXPOSUR", value=int(row["exposure"])),
           dict(name="DETNAME", value=row["det_name"]),
           dict(name="BUNIT", value="adu", comment="raw ADU, bias not subtracted")]
    path.parent.mkdir(parents=True, exist_ok=True)
    with fitsio.FITS(str(path), "rw", clobber=True) as f:
        f.write(cut.astype(np.int32), header=hdr, extname="CUTOUT", compress="RICE")
        f.write(stamps, extname="STAMPS")
        f.write(rows, extname="ROWS")
        f.write(cen_arr, extname="CENSUS")


@dataclasses.dataclass
class Source:
    """One guider file: a Butler URI if the Butler lists it, and its raw-zip URL."""

    exposure: int
    det_name: str
    zip_url: str
    ref: object = None


def zip_url(zip_root, night, exposure, det_name):
    seq = exposure % 100000
    stem = f"MC_O_{night}_{seq:06d}"
    return f"file://{zip_root}/{night}/{stem}.zip#zip-path={stem}_{det_name}_guider.fits"


def zip_sources(zip_root, night):
    """Every guider member of the night's raw zips."""
    out = []
    for z in sorted(pathlib.Path(zip_root, str(night)).glob(f"MC_O_{night}_*.zip")):
        seq = int(z.stem.rsplit("_", 1)[1])
        try:
            with zipfile.ZipFile(z) as zf:
                members = [m for m in zf.namelist() if m.endswith("_guider.fits")]
        except zipfile.BadZipFile:
            continue
        for m in members:
            det_name = m[len(z.stem) + 1:-len("_guider.fits")]
            out.append(Source(night * 100000 + seq, det_name,
                              f"file://{z}#zip-path={m}"))
    return out


BIG_FILE_BYTES = 100e6  # one guider file this size at a time: ~5x its size in memory
_big_file = threading.Lock()


def source_bytes(src, butler):
    """Stored size of the file, bytes; 0 if unknown."""
    try:
        if src.ref is not None:
            return butler.getURI(src.ref).size()
    except Exception:  # noqa: BLE001
        pass
    try:
        zpath, member = src.zip_url[len("file://"):].split("#zip-path=", 1)
        with zipfile.ZipFile(zpath) as zf:
            return zf.getinfo(member).file_size
    except Exception:  # noqa: BLE001
        return 0


def read_source(src, butler):
    if src.ref is not None:
        try:
            with gs.local_guider_file(butler.getURI(src.ref)) as path:
                return gs.read_guider(path)
        except (FileNotFoundError, OSError):  # registered, but moved out of the embargo
            pass
    with gs.local_guider_file(src.zip_url) as path:
        return gs.read_guider(path)


def process(src, butler, camera, night, cfg, variant, root, timing):
    if source_bytes(src, butler) > BIG_FILE_BYTES:
        with _big_file:
            return _process(src, butler, camera, night, cfg, variant, root, timing)
    return _process(src, butler, camera, night, cfg, variant, root, timing)


def _process(src, butler, camera, night, cfg, variant, root, timing):
    exposure = src.exposure
    det = camera[src.det_name]
    base = dict(exposure=exposure, visit_id=exposure, day_obs=night,
                seq_num=exposure % 100000)
    try:
        header, cube, stmp = read_source(src, butler)
        row = dict(base, **gs.census(header, cube, stmp, det, timing))
        cuts = dict(cfg["cuts"], configs=reader.configs_for_night(night, variant))
        row["plateau_adu"] = reader.plateau(row["det_name"], row["amp"], variant)
        row["reject"] = gs.select(row, cuts, row["plateau_adu"])
    except Exception as e:  # one bad file must not stop the night
        return dict(base, detector=det.getId(), det_name=det.getName(),
                    reject="error", error=repr(e)[:300]), None, None
    if row["reject"]:
        return row, None, None
    ser = gs.series(cube, row, timing)
    if not ser:
        row["reject"] = "no_series"
        return row, None, None
    write_trace(reader.trace_path(night, exposure, row["det_name"], night_root=root),
                cube, row, stmp, timing)
    ids = dict(exposure=exposure, detector=row["detector"], det_name=row["det_name"])
    sdf = pd.DataFrame(ser).assign(**ids)
    spec = pd.DataFrame(gs.spectra(ser, tuple(cfg["seg_lens"]))).assign(**ids)
    for c in ("stamp", "row"):
        sdf[c] = sdf[c].astype(np.int16)
    for c in ("flux_adu", "xc_arcsec", "xw_arcsec", "pxc_arcsec", "lvl_adu", "dwell_s"):
        sdf[c] = sdf[c].astype(np.float32)
    return row, sdf, spec


def main(argv=None):
    args = parse_args(argv)
    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam

    cfg = reader.variant_config(args.variant)
    root = pathlib.Path(args.night_root) if args.night_root else reader.night_dir(args.night,
                                                                                  args.variant)
    catalog_build = write_manifest.is_catalog_build(root, args.variant)
    if catalog_build and (args.limit or args.exposures):
        print("--limit and --exposures are for scratch builds; give --night-root",
              file=sys.stderr)
        return 1
    if catalog_build and (root / "manifest.json").exists() and not args.overwrite:
        print(f"{root} already has a manifest; use --overwrite to rebuild", file=sys.stderr)
        return 1
    root.mkdir(parents=True, exist_ok=True)
    timing = GuiderTiming()
    butler = Butler(cfg["butler_repo"], collections=cfg["collections"])
    camera = LsstCam.getCamera()
    zip_root = cfg["raw_zip_root"]
    refs = butler.query_datasets(
        "guider_raw", where=f"instrument='LSSTCam' and day_obs={args.night}",
        limit=None, explain=False)
    srcs = []
    for r in refs:
        exp, det_name = int(r.dataId["exposure"]), camera[int(r.dataId["detector"])].getName()
        srcs.append(Source(exp, det_name, zip_url(zip_root, args.night, exp, det_name), r))
    origin = "butler"
    if not srcs:
        srcs, origin = zip_sources(zip_root, args.night), "raw zips"
    srcs.sort(key=lambda x: (x.exposure, x.det_name))
    if args.exposures:
        want = {int(e) for e in args.exposures.split(",")}
        srcs = [x for x in srcs if x.exposure in want]
    if args.limit:
        keep = set(sorted({x.exposure for x in srcs})[:args.limit])
        srcs = [x for x in srcs if x.exposure in keep]
    print(f"{args.night}: {len(srcs)} guider files from {origin} -> {root}", flush=True)
    t0 = time.time()
    census, series, spectra = [], [], []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(process, x, butler, camera, args.night, cfg, args.variant, root,
                          timing) for x in srcs]
        for i, fu in enumerate(cf.as_completed(futs), 1):
            row, sdf, spec = fu.result()
            census.append(row)
            if sdf is not None:
                series.append(sdf)
                spectra.append(spec)
            if i % 500 == 0:
                print(f"  {i}/{len(refs)} files, {len(series)} selected, "
                      f"{time.time() - t0:.0f} s", flush=True)
    cen = (pd.DataFrame(census).sort_values(["exposure", "detector"]) if census else
           pd.DataFrame({"exposure": [], "detector": [], "reject": []}))
    cen.to_parquet(root / f"census_{args.night}.parquet", index=False)
    files = [f"census_{args.night}.parquet"]
    for name, parts in (("series", series), ("spectra", spectra)):
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        df.to_parquet(root / f"{name}_{args.night}.parquet", index=False)
        files.append(f"{name}_{args.night}.parquet")
    n_sel = int((cen.reject == "").sum())
    print(f"{args.night}: {len(cen)} files, {n_sel} selected; reject counts "
          f"{cen.reject.value_counts().to_dict()}; {time.time() - t0:.0f} s", flush=True)
    if catalog_build:
        write_manifest.write(args.night, root, args.variant,
                             build_options=dict(limit=args.limit, n_files=len(cen),
                                                source=origin,
                                                n_selected=n_sel, files=files))
        print(f"manifest written: {root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
