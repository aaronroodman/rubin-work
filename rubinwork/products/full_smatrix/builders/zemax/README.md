# zemax — the ZEMAX/OFC-basis bending-mode pipeline

Builds the mode directory of the **`bend_zemax`** variant of the `full_smatrix` product.
`../modes_zemax.py` runs these scripts with the flags in `../../variants.yaml`; run
`../build.py --variant bend_zemax --stage modes` rather than the scripts by hand.

**Provenance.** These are Josh Meyers' scripts. They are not shipped in the installed
`batoid_rubin` package (which has only `builder.py`, `utils.py`, `visualize.py`,
`align_game.py`, `comcam_interact.py`, `data/`), so they are kept here.

## Run order and the flags used

Per mirror, three stages. `M1M3_*` and `M2_*` are independent; both write into one
mode directory. The flags below reproduce the Zenodo `bend/` set (DOI 8384775), which the
OFC sensitivity uses: its 30 modes per mirror, to 4.3e-6 of the largest value (checked
2026-12-25). The scripts' own defaults differ: `--M1ptt 6`, or `--circular`,
`--zk_simultaneous` or a `--swap`, give modes that do not match.

| # | script | flags |
|---|---|---|
| 1 | `M1M3_match_forces.py` | `--indir $ZEMAX_FEMAP_DIR --M1ptt 0 --M3ptt 0`; writes `M1M3_NASTRAN.asdf` |
| 2 | `M1M3_decompose_sag.py` | `--input M1M3_NASTRAN.asdf --jmax 28 --ngrid 204`; writes `M1M3_decomposition.asdf` |
| 3 | `M1M3_format_for_batoid.py` | `--input M1M3_decomposition.asdf --outdir <bend dir> --nkeep 153 --swap [] --do_forces` |
| 1 | `M2_match_forces.py` | `--indir $ZEMAX_FEMAP_DIR --M2ptt 6`; writes `M2_sag.asdf` |
| 2 | `M2_decompose_sag.py` | `--input M2_sag.asdf --jmax 28 --ngrid 204`; writes `M2_decomposition.asdf` |
| 3 | `M2_format_for_batoid.py` | `--input M2_decomposition.asdf --outdir <bend dir> --nkeep 69 --swap [] --do_forces` |

`--nkeep` drops the last 3 modes of each mirror (M1M3 153-155, M2 69-71), which come out
NaN: they are the null modes, and normalizing them to 1 um RMS divides by zero.
`format_for_batoid` writes no `bend.yaml`; `modes_zemax.py` writes it, with each mirror's
Zernike radii from the decomposition, and pads M2's arrays to 153 modes because
`batoid_rubin` indexes all three mirrors with the same mode indices.

`--indir` defaults to `$ZEMAX_FEMAP_DIR`, falling back to the checkout named below, so
it needs no repointing.

## Inputs — all recoverable from GitHub

The upstream Finite Element Analysis (FEA) data is **not** a one-off delivery; every
input is in a public repo:

| repo | remote | size |
|---|---|---|
| `ZEMAX_FEMAP` | https://github.com/bxin/ZEMAX_FEMAP.git | 608 MB |
| `M1M3_ML` | https://github.com/lsst-so/M1M3_ML.git | 193 MB |
| `M2_FEA` | https://github.com/lsst-so/M2_FEA.git | 89 MB |

`ZEMAX_FEMAP` is stage 1's `--indir`; it supplies the FEMAP/NASTRAN unit-load
cases and bending modes (`0M1M3Bending/0unitLoadCases/T1T2T3.mat`,
`0M1M3Bending/2bendingModes/m1m3_Urt3norm.mat`, and the `1M2Bending/`
equivalents — `decompose_sag` reads them via `scipy.io.loadmat`).

## Intermediates — deliberately NOT committed

Regenerable, and large:

| file | size | stage |
|---|---|---|
| `M1M3_NASTRAN.asdf` / `M2_sag.asdf` | — | 1 → 2 (not retained) |
| `M1M3_decomp.asdf` | 408 MB | 2 → 3 |
| `M2_decomp.asdf` | 92 MB | 2 → 3 |
| `M1M3_bend.asdf`, `M2_bend.asdf` | 53 / 75 MB | stage-2 byproducts |
| `M1M3_bend_good.asdf`, `M2_bend_good.asdf` | 6.9 / 9.5 MB | stage-2 byproducts |

The mode directory is the `bend/` of a `full_smatrix` build of variant `bend_zemax`.
`$BATOID_RUBIN_DATA_DIR` (`/sdf/group/rubin/u/roodman/LSST/packages/batoid_rubin_data`)
holds the Zenodo downloads `fea_legacy/` and `bend/` (DOIs **8384326** and **8384775**).

## Note on tqdm

These scripts import `tqdm`. A `tqdm.py` stub next to them would satisfy the import but
is a trap — a file of that name on `sys.path` shadows the real package for everything
else in the process, so it is deliberately not committed. Either `pip install --user
tqdm`, or drop the two-line stub in locally and remove it afterwards:

```python
def tqdm(x, *a, **k):
    return x
```

## Running on the USDF (added 2026-09-07)

`ZEMAX_FEMAP` is cloned at `u/LSST/packages/ZEMAX_FEMAP` (also reachable as
`/sdf/group/rubin/u/roodman/LSST/packages/ZEMAX_FEMAP`, the form that works from batch
nodes). The `--indir` defaults now read `$ZEMAX_FEMAP_DIR` and fall back to that
`/sdf/group` path, so no repointing is needed here.

These scripts need **`asdf`** and **`asdf-astropy`** (the converter that lets `asdf`
write the astropy actuator tables), neither in the LSST stack:

```bash
pip install --user asdf asdf-astropy    # pure Python; upgrades nothing in the stack
```

All six scripts ran on the USDF with those installed (2026-12-25).
