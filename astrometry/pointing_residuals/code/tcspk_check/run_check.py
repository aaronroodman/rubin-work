"""Check rotator_terms_fit.py's basis functions against Rubin's TCSpk term code.

Builds pmodel_check.c with the pointing-model sources of lsst-ts/tcspk_source_lsst_161203,
evaluates one-term models (coefficient 1 arcsec) at a grid of Az, El and rotator angle, and
compares TCSpk's 7-term summary with the expected slot and basis function: S terms in the
CA slot, E terms in the IE slot, Z terms in the TF/FLOP (vertical) slot.

    python astrometry/pointing_residuals/code/tcspk_check/run_check.py
"""
import itertools
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rotator_terms_fit import SETS, generic  # noqa: E402

TCSPK = pathlib.Path("/sdf/group/rubin/u/roodman/LSST/packages/tcspk_source_lsst_161203")
SOURCES = ["intpm", "addtrm", "minit", "length", "scomp", "term", "trmgen", "trmstd",
           "trmloc", "pterm", "pterms", "ptermg", "pterml", "ptappl", "ptpre"]
SLOT = {"S": 3, "E": 1, "Z": 2}       # summary model: IA, IE, FLOP, CA, NPAE, AW, AN


def main():
    work = pathlib.Path(tempfile.mkdtemp(prefix="tcspk_check_"))
    exe = work / "pmodel_check"
    subprocess.run(["gcc", "-O2", "-w", f"-I{TCSPK}", "-o", str(exe), str(HERE / "pmodel_check.c")]
                   + [str(TCSPK / f"{s}.c") for s in SOURCES] + ["-lm"], check=True)
    terms = sorted({t for s in SETS.values() for t in s} | {"PER1", "PSE1R1"})
    rows = []
    for t in ["CA", "IE", "TF"] + terms:
        mod = work / f"{t}.mod"
        mod.write_text(f"No observations\nS    0   0.0000    0.000   0.0000\n  {t:8s}   1.0000\nEND\n")
        for az, el, rot in itertools.product((30.0, 200.0), (30.0, 65.0), (-80.0, -25.0, 10.0, 70.0)):
            out = subprocess.run([str(exe), str(mod), str(az), str(el), str(rot)],
                                 capture_output=True, text=True, check=True).stdout.split()
            pm = np.array(out, float)
            if t in ("CA", "IE", "TF"):
                slot, f = {"CA": (3, 1.0), "IE": (1, 1.0), "TF": (2, np.cos(np.deg2rad(el)))}[t]
            else:
                v = pd.DataFrame({"altitude_deg": [el], "rotator_angle_deg": [rot]})
                from rotator_terms_fit import variables
                xel, elb = generic(t, variables(v))
                slot = SLOT[t[1]]
                f = {"S": xel[0], "E": -elb[0], "Z": elb[0]}[t[1]]
            other = np.delete(pm, slot)
            rows.append({"term": t, "az": az, "el": el, "rot": rot, "tcspk": pm[slot],
                         "expected": f, "max_other_slots": np.abs(other).max()})
    d = pd.DataFrame(rows)
    d["diff"] = d.tcspk - d.expected
    s = d.groupby("term").agg(max_abs_diff=("diff", lambda x: np.abs(x).max()),
                              max_other=("max_other_slots", "max"), n=("diff", "size"))
    print(s.to_string(float_format="%.2e"))
    print(f"all terms: max |TCSpk - expected| = {np.abs(d['diff']).max():.2e} "
          "(arcsec per arcsec of coefficient)")


if __name__ == "__main__":
    main()
