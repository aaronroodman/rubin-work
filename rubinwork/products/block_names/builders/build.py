"""Build ``block_names``: the Zephyr Scale name of every BLOCK science_program in ConsDB.

Reads the distinct ``science_program`` values starting ``BLOCK-T`` from
``cdb_<instrument>.visit1``, all dates, asks Zephyr Scale for the name of each test case
(``BLOCK-T539`` for ``BLOCK-T539_hexapods``), and writes ``test_block_names.txt``. The
build starts from the names of the variant's current build, and the names resolved now
replace them, so a failed lookup never drops a name. ``--seed`` adds a names file from
outside the catalog, under the current build's names; it is for the first build.
``--offline`` skips ConsDB and Zephyr Scale and writes those names alone.

A build refuses to write when no lookup succeeds, which is what an expired token gives;
the token is renewed yearly at the link in ``variants.yaml``. A build does not move the
variant's ``current``; `rubinwork.products.catalog.set_current` does, by hand.

Command line::

    python -m rubinwork.products.block_names.builders.build --variant v1
"""
import argparse
import datetime
import os
import pathlib
import sys

import requests

from rubinwork.products import catalog, manifest

from .. import reader

__all__ = ["program_key", "block_programs", "zephyr_names", "merge",
           "build", "main"]

def program_key(science_program):
    """The Zephyr Scale test-case key: ``BLOCK-T539`` for ``BLOCK-T539_hexapods``."""
    return science_program.split("_")[0]


def block_programs(client, instrument):
    """Sorted distinct ``BLOCK-T`` science_program values of ``cdb_<instrument>.visit1``."""
    # Filtered here: the ConsDB query service returns HTTP 500 for a LIKE '...%' pattern.
    df = client.query(f"SELECT DISTINCT science_program FROM cdb_{instrument}.visit1"
                      ).to_pandas()
    programs = df["science_program"].dropna().astype(str)
    return sorted(programs[programs.str.startswith("BLOCK-T")])


def zephyr_names(keys, url, token, timeout=15.0):
    """Look up test-case names in Zephyr Scale.

    Parameters
    ----------
    keys : iterable of `str`
        Test-case keys, such as ``"BLOCK-T539"``.
    url : `str`
        The test-case endpoint; the key is appended.
    token : `str`
        Zephyr Scale API token.
    timeout : `float`, optional
        Per-request timeout, s.

    Returns
    -------
    names : `dict` [`str`, `str`]
        Name of each key that resolved.
    failed : `dict` [`str`, `str`]
        Reason for each key that did not.
    """
    headers = {"Accept": "application/json", "Authorization": f"Bearer {token}",
               "Content-Type": "application/json"}
    names, failed = {}, {}
    with requests.Session() as session:
        for key in keys:
            try:
                response = session.get(url + key, headers=headers, timeout=timeout)
                name = response.json().get("name") if response.ok else None
            except (requests.RequestException, ValueError) as e:
                failed[key] = repr(e)
                continue
            if name and name.strip():
                # Zephyr keeps trailing spaces some names were typed with.
                names[key] = name.strip()
            else:
                failed[key] = f"HTTP {response.status_code}" if not response.ok else "no name"
    return names, failed


def merge(previous, programs, names):
    """`previous`, with the name of each program in `programs` whose key resolved laid over it."""
    out = dict(previous)
    for program in programs:
        key = program_key(program)
        if key in names:
            out[reader.program_name(program)] = names[key]
    return out


def build(variant, build_name=None, seed=None, overwrite=False, offline=False):
    """Write one build; returns its directory.

    Raises
    ------
    `FileExistsError`
        If the build directory already exists and `overwrite` is false.
    `RuntimeError`
        If no Zephyr Scale lookup succeeded, or `offline` is set and there are no
        names to write.
    """
    from rubinwork.common.telemetry_clients import make_consdb_client

    cfg = reader.variant_config(variant)
    build_name = build_name or datetime.date.today().strftime("%Y%m%d")
    out = reader.build_dir(variant, build_name)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists; pass another --build or --overwrite")

    previous, inputs = {}, {}
    if seed:
        previous.update(reader.parse(pathlib.Path(seed).read_text()))
    try:
        current = catalog.path(reader.PRODUCT, variant)
    except catalog.ProductNotFound:
        current = None
    if current is not None:
        previous.update(reader.parse((current / reader.NAMES_FILE).read_text()))
        if current.resolve() != out.resolve():
            inputs[reader.PRODUCT] = f"{variant}@{current.name}"

    if offline:
        programs, keys, names, failed = [], [], {}, {}
        if not previous:
            raise RuntimeError("--offline with no --seed and no current build: no names")
    else:
        programs = block_programs(make_consdb_client(), cfg["instrument"])
        keys = sorted({program_key(p) for p in programs})
        token = pathlib.Path(os.path.expanduser(cfg["token_file"])).read_text().strip()
        names, failed = zephyr_names(keys, cfg["zephyr_url"], token)
    if not names and not offline:
        first = next(iter(failed.values()), "no keys")
        raise RuntimeError(f"no Zephyr Scale lookup succeeded ({first}); renew the token "
                           f"in {cfg['token_file']}, link in variants.yaml")
    merged = merge(previous, programs, names)

    out.mkdir(parents=True, exist_ok=True)
    (out / reader.NAMES_FILE).write_text(reader.format_names(merged))
    counts = {"science_programs": len(programs), "test_cases": len(keys),
              "resolved": len(names), "failed": len(failed),
              "names_before": len(previous), "names_written": len(merged)}
    manifest.write(out, product=reader.PRODUCT, variant=variant, build=build_name,
                   config={**cfg, "variant": variant}, inputs=inputs,
                   files=[reader.NAMES_FILE],
                   extra={"sources": {
                              "consdb": None if offline else f"cdb_{cfg['instrument']}.visit1",
                              "zephyr": None if offline else cfg["zephyr_url"],
                              "seed": str(pathlib.Path(seed).resolve()) if seed else None},
                          "counts": counts, "failed": failed})
    print(", ".join(f"{k} {v}" for k, v in counts.items()) + " (count)")
    return out


def main(argv=None):
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default=reader.PRODUCT_VARIANT)
    p.add_argument("--build", default=None, help="build name; default today's date")
    p.add_argument("--seed", default=None,
                   help="a names file to start from, under the current build's names")
    p.add_argument("--offline", action="store_true",
                   help="no ConsDB or Zephyr Scale; write the seed and current names only")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    print(f"wrote {build(a.variant, a.build, a.seed, a.overwrite, a.offline)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
