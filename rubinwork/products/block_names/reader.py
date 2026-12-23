"""Read the ``block_names`` product: BLOCK science_program to Zephyr Scale test-case name.

One text file per build, ``test_block_names.txt``, one ``<program>: <name>`` line per
program, sorted by program. The program is the ConsDB ``science_program`` with any
``_<N>`` or ``_v<N>`` suffix removed (``BLOCK-T378_2`` is ``BLOCK-T378``); other suffixes
stay (``BLOCK-T539_hexapods``).

Typical read::

    from rubinwork.products.block_names import reader
    names = reader.load()
    names["BLOCK-T539"]
"""
import pathlib
import re

import yaml

from .. import catalog

__all__ = ["PRODUCT", "PRODUCT_VARIANT", "NAMES_FILE", "variants", "variant_config",
           "build_dir", "path", "program_name", "parse", "format_names", "load"]

VARIANTS_FILE = pathlib.Path(__file__).with_name("variants.yaml")
PRODUCT = "block_names"
PRODUCT_VARIANT = "v1"
NAMES_FILE = "test_block_names.txt"

_SUFFIX = re.compile(r"_v?\d+$")


def _doc():
    with open(VARIANTS_FILE) as f:
        return yaml.safe_load(f)


def variants():
    """Variant names in ``variants.yaml`` order."""
    return list(_doc().get("variants") or {})


def variant_config(variant=PRODUCT_VARIANT):
    """The ``variants.yaml`` entry of `variant`; `KeyError` if it is not defined."""
    entries = _doc().get("variants") or {}
    if variant not in entries:
        raise KeyError(f"no variant {variant!r} of {PRODUCT}; known: {list(entries)}")
    return entries[variant]


def build_dir(variant, build):
    """Where a build of `variant` is written, whether or not it exists yet."""
    return catalog.products_root() / PRODUCT / variant / build


def path(variant=PRODUCT_VARIANT, build=catalog.CURRENT):
    """The names file of a build, resolved through the catalog."""
    return catalog.path(PRODUCT, variant, build) / NAMES_FILE


def program_name(science_program):
    """The names-file key: `science_program` without a trailing ``_<N>`` or ``_v<N>``."""
    return _SUFFIX.sub("", science_program)


def parse(text):
    """``{program: name}`` from the text of a names file; lines without a colon skipped."""
    names = {}
    for line in text.splitlines():
        if ":" in line:
            program, name = line.split(":", 1)
            names[program.strip()] = name.strip()
    return names


def format_names(names):
    """The text of a names file: one ``<program>: <name>`` line per program, sorted."""
    return "".join(f"{program}: {names[program]}\n" for program in sorted(names))


def load(variant=PRODUCT_VARIANT, build=catalog.CURRENT):
    """``{program: name}`` of a build."""
    return parse(path(variant, build).read_text())
