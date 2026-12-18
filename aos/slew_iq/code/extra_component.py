"""The part of the measured slew change that the mean ΔLUT does not predict: what is it?

For v23post visit pairs, per bin of |Δangle| (ΔEl for elevation pairs, ΔRot for rotator
pairs), medians of the AOS FWHM of:

- the measured change in DOF correction required (``measured``);
- the ΔLUT prediction plus the measured − predicted vector of a random small-angle pair
  (< 5 deg) at the same lower elevation within ±2.5 deg (``pred+noise``): what a constant
  noise and the prediction alone would give;
- the same plus a model of the residual, per group: the median residual per degree of
  signed angle, times the pair's angle. Groups: El band, El band × slew direction, night ×
  El band, and night × El band with the night labels shuffled (the null: what group
  medians gain from fitting noise).

Schemes: 10/8 (``visit_pairs_lut v23post-wf10_8``), and the hexapod part of 22/12
(elevation pairs) or Camera 5/5 (rotator pairs) of the ΔLUT build. Run from the repo root:
``python aos/slew_iq/code/extra_component.py``; writes ``extra_component.csv`` into an
``extra_component`` run.
"""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import slew_iq as SQ  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402

def main():
    run = study_run("aos/slew_iq", "extra_component")
    F = SQ.fwhm_metric()
    t = SQ.extra_table(F, SQ.term_tables(vpl.load_table("delta_coeffs", *SQ.DLUT)))
    t.to_csv(run.path / "extra_component.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    print(run.path)


if __name__ == "__main__":
    main()
