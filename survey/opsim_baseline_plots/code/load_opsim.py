"""Load the OpSim ``baseline_v5.0.0`` 10-year observation table.

Derives the signed rotator-telescope-position angle and the visit-to-visit
rotator motion used by ``plot_opsim_diagnostics.py``.
"""

import argparse
import sqlite3

import numpy as np
import pandas as pd

DEFAULT_DB = ("/sdf/group/rubin/u/roodman/LSST/rubin_sim_data/sim_baseline/"
              "baseline_v5.0.0_10yrs.db")
"""Default OpSim sqlite path; same file the old notebook reached through the
RSP-only ``/home/r/roodman/u/LSST/...`` mount."""


def load_observations(db_path=DEFAULT_DB):
    """Read the full ``observations`` table and derive rotator columns.

    Parameters
    ----------
    db_path : `str`, optional
        Path to the OpSim sqlite database.

    Returns
    -------
    data : `pandas.DataFrame`
        One row per visit, plus two derived columns:
        ``rotTelPosf`` (rotator-telescope position folded to [-180, 180] deg)
        and ``delta_rotTelPos`` (visit-to-visit change in `rotTelPosf`, deg;
        `NaN` for the first row).
    """
    conn = sqlite3.connect(db_path)
    try:
        data = pd.read_sql("select * from observations", conn)
    finally:
        conn.close()
    data["rotTelPosf"] = np.where(data["rotTelPos"] > 180,
                                   data["rotTelPos"] - 360.0, data["rotTelPos"])
    data["delta_rotTelPos"] = data["rotTelPosf"].diff()
    return data


def year1(data):
    """Rows from the first 365 nights (`night` is 0-indexed in OpSim)."""
    return data[data["night"] < 365]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=DEFAULT_DB, help="OpSim sqlite path")
    ap.add_argument("--out", default=None,
                    help="write the year-1 subset to this parquet path")
    args = ap.parse_args()

    data = load_observations(args.db)
    print(f"loaded {len(data)} visits from {args.db}")
    if args.out:
        y1 = year1(data)
        y1.to_parquet(args.out)
        print(f"wrote {len(y1)} year-1 visits to {args.out}")


if __name__ == "__main__":
    main()
