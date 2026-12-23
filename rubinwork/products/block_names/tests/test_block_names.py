"""Tests of ``block_names`` parsing and merging; no network."""
from rubinwork.products.block_names import reader
from rubinwork.products.block_names.builders.build import merge, program_key


def test_program_key_and_name():
    assert program_key("BLOCK-T539_hexapods") == "BLOCK-T539"
    assert reader.program_name("BLOCK-T539_hexapods") == "BLOCK-T539_hexapods"
    assert reader.program_name("BLOCK-T378_2") == "BLOCK-T378"
    assert reader.program_name("BLOCK-T614_v3") == "BLOCK-T614"


def test_names_file_round_trip():
    names = {"BLOCK-T250": "TMA Unpark/Checkout", "BLOCK-T157": "CLT-001: Kick z11"}
    text = reader.format_names(names)
    assert text.splitlines()[0] == "BLOCK-T157: CLT-001: Kick z11"
    assert reader.parse(text + "no colon here\n") == names


def test_merge_keeps_old_names_and_takes_new_ones():
    previous = {"BLOCK-T100": "old only", "BLOCK-T378": "stale"}
    programs = ["BLOCK-T378_0", "BLOCK-T378_1", "BLOCK-T539_hexapods", "BLOCK-T999"]
    names = {"BLOCK-T378": "Sensitivity matrix", "BLOCK-T539": "Hexapod test"}
    got = merge(previous, programs, names)
    assert got == {"BLOCK-T100": "old only", "BLOCK-T378": "Sensitivity matrix",
                   "BLOCK-T539_hexapods": "Hexapod test"}
    assert previous["BLOCK-T378"] == "stale"


def test_variant_config():
    cfg = reader.variant_config("v1")
    assert cfg["instrument"] == "lsstcam"
    assert reader.variants() == ["v1"]
