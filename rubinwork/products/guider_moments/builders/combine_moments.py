#!/usr/bin/env python3
"""Combine per-seq guider products into per-day single-file parquets.

Concatenates the per-seq tables in --seqdir into three per-day files under
--outdir:

  guider_moments_<dayObs>.parquet   (your decomposition, per detector)
  guider_stars_<dayObs>.parquet     (summit_utils per-stamp tracker table)
  guider_metrics_<dayObs>.parquet   (summit_utils per-exposure metrics)

and writes skipped_visits.txt listing visits with missing data (from the
per-seq SKIPPED markers), visits whose moment decomposition failed (the FAILED
markers) and visits with no tracked stars.

    python -m rubinwork.products.guider_moments.builders.combine_moments \
        --seqdir <night>/seq --outdir <night> --dayobs 20260709
"""
from __future__ import annotations

import argparse
import glob
import os

import pandas as pd

PRODUCTS = ("moments", "stars", "metrics")


def parseArgs(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seqdir", required=True, help="Dir with per-seq <seqNum>_*.parquet.")
    p.add_argument("--outdir", required=True, help="Per-day output dir.")
    p.add_argument("--dayobs", type=int, required=True)
    return p.parse_args(argv)


def combineProduct(seqdir, product):
    """Concat non-empty per-seq files for one product; return (df, empties)."""
    files = sorted(glob.glob(os.path.join(seqdir, f"*_{product}.parquet")))
    frames, empties = [], []
    for f in files:
        d = pd.read_parquet(f)
        if d.empty:
            empties.append(os.path.basename(f).split("_")[0])   # seqNum
        else:
            frames.append(d)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return df, empties


def main(argv=None):
    args = parseArgs(argv)
    os.makedirs(args.outdir, exist_ok=True)

    counts = {}
    dfs = {}
    for product in PRODUCTS:
        df, _ = combineProduct(args.seqdir, product)
        out = os.path.join(args.outdir, f"guider_{product}_{args.dayobs}.parquet")
        df.to_parquet(out, index=False)
        counts[product] = len(df)
        dfs[product] = df

    # skip report: missing-data markers vs no-star empties (from the moments product)
    missing = []
    for m in sorted(glob.glob(os.path.join(args.seqdir, "*_SKIPPED.txt"))):
        missing.append(open(m).read().strip())
    failed = []
    for m in sorted(glob.glob(os.path.join(args.seqdir, "*_FAILED.txt"))):
        failed.append(open(m).read().strip())
    _, nostar = combineProduct(args.seqdir, "moments")
    marked = {mm.split("\t")[2] for mm in missing + failed if "\t" in mm}
    nostar = [s for s in nostar if s not in marked]

    lines = []
    if missing:
        lines.append(f"# {len(missing)} visit(s) SKIPPED -- missing/insufficient data:")
        lines += [f"  {m}" for m in missing]
    if failed:
        lines.append(f"# {len(failed)} visit(s) with a failed moment decomposition:")
        lines += [f"  {m}" for m in failed]
    if nostar:
        lines.append(f"# {len(nostar)} visit(s) with no tracked stars: {', '.join(sorted(nostar))}")
    report = "\n".join(lines) if lines else "no skipped visits"
    print(report)
    with open(os.path.join(args.outdir, "skipped_visits.txt"), "w") as fh:
        fh.write(report + "\n")

    # per-night detector-count summary: how many guiders produced moments per visit
    detReport = detectorCountReport(dfs["moments"], args.dayobs)
    print(detReport)
    with open(os.path.join(args.outdir, f"detector_counts_{args.dayobs}.txt"), "w") as fh:
        fh.write(detReport + "\n")

    print(f"dayObs {args.dayobs}: "
          + ", ".join(f"{k}={counts[k]}" for k in PRODUCTS) + f" -> {args.outdir}")


def detectorCountReport(moments, dayObs):
    """Histogram of guiders-with-moments per visit (recovery visibility)."""
    if moments.empty or "expId" not in moments or "detector" not in moments:
        return f"dayObs {dayObs}: detector counts -- no moments rows"
    perVisit = moments.groupby("expId")["detector"].nunique()
    hist = perVisit.value_counts().sort_index(ascending=False)
    dist = ", ".join(f"{n}guider={c}" for n, c in hist.items())
    partial = int((perVisit < 8).sum())
    return (f"dayObs {dayObs}: {len(perVisit)} visits with moments, "
            f"mean {perVisit.mean():.2f} guiders/visit, {partial} partial (<8); "
            f"distribution: {dist}")


if __name__ == "__main__":
    main()
