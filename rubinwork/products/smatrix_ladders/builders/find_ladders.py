"""Find the S-matrix test-block ladders: FAM triplets that step one DOF.

From ``value_added/notebooks/value_added_db_validation.ipynb`` section 7, with camera
hexapod dz ladders added.

ConsDB ``group_id`` keys both levels. The bare timestamp is the ladder; ``<ts>#<n>`` is
the n-th triplet, carried only by the two defocused ``cwfs`` exposures, so the in-focus
``acq`` exposure joins the triplet it follows in ``seq_num``.
"""

import numpy as np
import pandas as pd

TRIM = [f"dof{i}" for i in range(50)]
LUT = [f"lut_dof{i}" for i in range(10)]
DEFOCUS_DOF = 5
FAM_DZ_SPAN_UM = 3000.0
FAM_SPAN_TOL_UM = 100.0
DOF_GROUPS = [(0, 5, "M2 hexapod"), (5, 10, "camera hexapod"),
              (10, 30, "M1M3 bending"), (30, 50, "M2 bending")]

# BLOCK-T377/T380 write drx/dry, BLOCK-T598 rx/ry, for the same DOF.
RIGID_EXPECTED = {"m2_dz": 0, "m2_dx": 1, "m2_dy": 2, "m2_drx": 3, "m2_dry": 4,
                  "cam_dz": 5, "cam_dx": 6, "cam_dy": 7, "cam_drx": 8, "cam_dry": 9,
                  "m2_rx": 3, "m2_ry": 4, "cam_rx": 8, "cam_ry": 9}


def dof_group_name(i):
    """Name of the subsystem that DOF index `i` belongs to."""
    for lo, hi, name in DOF_GROUPS:
        if lo <= i < hi:
            return name
    return "?"


def reason_dof(reason):
    """The rigid-body DOF a ``sensitivity_<m2|cam>_<axis>`` reason names, else -1."""
    for key, dof in RIGID_EXPECTED.items():
        if reason.endswith(f"sensitivity_{key}"):
            return dof
    return -1


def fetch_exposures(client, day_obs_ranges, block_re, schema="cdb_lsstcam"):
    """ConsDB exposures of the test blocks, keyed to ladder and triplet.

    Parameters
    ----------
    client : `lsst.summit.utils.ConsDbClient`
        Open ConsDB client.
    day_obs_ranges : `list` [`tuple`]
        Inclusive ``(first, last)`` day_obs pairs.
    block_re : `str`
        Regex matched against ``science_program``.
    schema : `str`, optional
        ConsDB instrument schema.

    Returns
    -------
    exp : `pandas.DataFrame`
        On-sky exposures: ``visit_id``, ``day_obs``, ``seq_num``, ``science_program``,
        ``observation_reason``, ``img_type``, ``reason`` (the reason without its
        intra/extra/infocus prefix), ``ladder`` and ``triplet`` keys.

    Notes
    -----
    The block is filtered in pandas: the ConsDB server returns HTTP 500 on a ``LIKE``
    with a trailing wildcard.
    """
    parts = [client.query(f"""
        SELECT exposure_id AS visit_id, day_obs, seq_num, science_program,
               observation_reason, img_type, group_id
        FROM {schema}.exposure WHERE day_obs BETWEEN {d0} AND {d1}
        """).to_pandas() for d0, d1 in day_obs_ranges]
    exp = pd.concat(parts, ignore_index=True)
    exp["science_program"] = exp["science_program"].astype(str)
    exp = exp[exp.science_program.str.match(block_re) & (exp.img_type != "bias")].copy()
    exp = exp.sort_values(["day_obs", "seq_num"]).reset_index(drop=True)
    exp["reason"] = (exp.observation_reason.astype(str)
                     .str.replace(r"^(intra|extra|infocus)_", "", regex=True))
    gid = exp.group_id.astype(str)
    exp["ladder"] = gid.str.split("#").str[0]
    exp["triplet"] = gid.where(gid.str.contains(r"#\d+$", regex=True))
    exp["triplet"] = exp.groupby("ladder")["triplet"].ffill()
    return exp


def find_triplets(exp):
    """One row per FAM triplet, with its Trim and LUT.

    A triplet is a ``triplet`` key whose two ``cwfs`` exposures differ in ``dof5`` by
    `FAM_DZ_SPAN_UM` within `FAM_SPAN_TOL_UM`. The intra exposure has the lower ``dof5``.

    Parameters
    ----------
    exp : `pandas.DataFrame`
        `fetch_exposures` rows joined to value-added ``dof0``-``dof49`` and
        ``lut_dof0``-``lut_dof9``.

    Returns
    -------
    tri : `pandas.DataFrame`
        ``triplet``, ``ladder``, ``reason``, ``block``, ``day_obs``, ``intra_seq``,
        ``extra_seq``, ``acq_seq`` (-1 if missing); Trim with ``dof5`` the midpoint of
        the cwfs pair (the in-focus value), and the LUT averaged over the exposures.
    """
    rows = []
    for key, g in exp[exp.triplet.notna()].groupby("triplet"):
        cw = g[g.img_type == "cwfs"].sort_values("dof5")
        if len(cw) != 2 or abs(np.ptp(cw.dof5) - FAM_DZ_SPAN_UM) > FAM_SPAN_TOL_UM:
            continue
        acq = g[g.img_type == "acq"]
        row = dict(triplet=key, ladder=g.ladder.iloc[0], reason=cw.reason.iloc[0],
                   block=cw.science_program.iloc[0], day_obs=int(g.day_obs.iloc[0]),
                   intra_seq=int(cw.seq_num.iloc[0]), extra_seq=int(cw.seq_num.iloc[1]),
                   acq_seq=int(acq.seq_num.iloc[0]) if len(acq) else -1)
        row.update(cw[TRIM].mean().to_dict())
        row.update(g[LUT].mean().to_dict())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["day_obs", "intra_seq"]).reset_index(drop=True)


def identify_ladders(tri, min_triplets=3):
    """Find the ladders and the DOF each stepped; add ``order`` and ``x`` to `tri`.

    The stepped DOF is the one with the largest Trim range over the ladder, ``dof5``
    excluded, except for a ``cam_dz`` reason, which steps ``dof5`` itself.

    Parameters
    ----------
    tri : `pandas.DataFrame`
        `find_triplets` output.
    min_triplets : `int`, optional
        Ignore a ladder with fewer triplets.

    Returns
    -------
    ladders : `pandas.DataFrame`
        One row per ladder.
    tri : `pandas.DataFrame`
        The triplets of the kept ladders, with ``ladder_id``, ``order`` (0 first in
        time) and ``x`` (Trim of the stepped DOF minus the ladder median, DOF units).
    """
    out, kept = [], []
    for (lad, reason), g in tri.groupby(["ladder", "reason"]):
        if len(g) < min_triplets:
            continue
        g = g.sort_values("intra_seq").copy()
        rng = (g[TRIM].max() - g[TRIM].min()).to_numpy(float)
        expect = reason_dof(reason)
        if expect != DEFOCUS_DOF:
            rng[DEFOCUS_DOF] = 0.0
            if not np.isfinite(rng).any() or np.nanmax(rng) <= 0:
                continue
            dof = int(np.nanargmax(rng))
        else:
            dof = DEFOCUS_DOF
        v = g[f"dof{dof}"].to_numpy(float)
        steps = np.diff(np.sort(v))
        lid = f"{int(g.day_obs.iloc[0])}_{int(g.intra_seq.min())}"
        out.append(dict(
            ladder_id=lid, ladder=lad, reason=reason, block=g.block.iloc[0],
            day_obs=int(g.day_obs.iloc[0]), seq_lo=int(g.intra_seq.min()),
            seq_hi=int(max(g.extra_seq.max(), g.acq_seq.max())), n_triplets=len(g),
            dof=dof, dof_group=dof_group_name(dof), dof_reason=expect,
            step=float(np.median(steps)), span=float(np.ptp(v)),
            uniform_step=bool(np.allclose(steps, steps[0], rtol=1e-3, atol=1e-6)),
            monotonic_in_time=bool(np.all(np.diff(v) > 0) or np.all(np.diff(v) < 0))))
        g["ladder_id"] = lid
        g["order"] = np.arange(len(g))
        g["x"] = v - np.median(v)
        kept.append(g)
    ladders = pd.DataFrame(out).sort_values(["day_obs", "seq_lo"]).reset_index(drop=True)
    return ladders, pd.concat(kept, ignore_index=True)
