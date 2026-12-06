"""Per-visit M1M3 support table and raise sessions, from value_added `m1m3_support`.

A session is the set of visits sharing `m1m3_raise_utc`. A visit is on-sky at
altitude >= 20 deg with the mirror raised (detailed state 7 or 11), and high when
|(bal_mx, bal_my)| > 700 N m. Writes `visits.parquet`, `sessions.parquet` and
`sessions.pdf` into a dated run directory.

    python aos/m1m3_forces/code/sessions.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products.value_added import reader as va

ALT_MIN_DEG = 20.0
HIGH_NM = 700.0
RAISED = (7, 11)
FORCES = ["fx", "fy", "fz", "mx", "my", "mz"]
COLS = (["obs_start", "m1m3_detailed_state", "m1m3_raise_utc", "m1m3_min_since_raise",
         "m1m3_raise_el_deg", "m1m3_hp_absmax_force", "m1m3_bal_n_samp",
         "m1m3_z_gradient_c_per_m", "m1m3_radial_gradient_c_per_m"]
        + [f"m1m3_bal_{f}" for f in FORCES] + [f"m1m3_hp_{f}" for f in FORCES]
        + [f"m1m3_ims_{a}_um" for a in "xyz"] + [f"m1m3_ims_r{a}_arcsec" for a in "xyz"])

run = study_run("aos/m1m3_forces", "sessions")
v = va.visits(columns=COLS)
v = va.join_consdb(v, groups=["meta"])
v["raised"] = v.m1m3_detailed_state.isin(RAISED) & v.m1m3_raise_utc.notna()
v["on_sky"] = v.raised & (v.altitude_deg >= ALT_MIN_DEG) & v.m1m3_bal_mx.notna()
v["bal_mxy"] = np.hypot(v.m1m3_bal_mx, v.m1m3_bal_my)
v["high"] = v.on_sky & (v.bal_mxy > HIGH_NM)
v.to_parquet(run.path / "visits.parquet")

s = v[v.on_sky]
agg = {"day_obs": ["min", "max", "nunique"], "visit_id": "size", "high": "mean",
       "m1m3_raise_el_deg": "first", "m1m3_z_gradient_c_per_m": "median"}
agg.update({f"m1m3_bal_{f}": ["median", nmad] for f in FORCES})
g = s.groupby("m1m3_raise_utc").agg(agg)
g.columns = ["_".join(c).replace("_<lambda>", "") for c in g.columns]
g = g.rename(columns={"visit_id_size": "n_visits", "high_mean": "high_frac",
                      "day_obs_nunique": "n_nights"})
g["high"] = g.high_frac > 0.5
g = g.reset_index().sort_values("m1m3_raise_utc")
g.to_parquet(run.path / "sessions.parquet")

n_mixed = ((g.high_frac > 0.1) & (g.high_frac < 0.9)).sum()
summary = [
    f"visits in value_added: {len(v)}; raised: {v.raised.sum()}; "
    f"on-sky (altitude >= {ALT_MIN_DEG:.0f} deg, with balance data): {v.on_sky.sum()}",
    f"high visits (|(bal_mx, bal_my)| > {HIGH_NM:.0f} N m): {v.high.sum()} "
    f"({100 * v.high.sum() / v.on_sky.sum():.1f} % of on-sky) on {v[v.high].day_obs.nunique()} nights",
    f"sessions with on-sky visits: {len(g)}; high (over half of visits high): {g.high.sum()}",
    f"mixed sessions (10-90 % of visits high): {n_mixed}",
    f"within-session nMAD of bal_mx, median over sessions: high {g[g.high].m1m3_bal_mx_nmad.median():.0f} N m, "
    f"normal {g[~g.high].m1m3_bal_mx_nmad.median():.0f} N m",
]
print("\n".join(summary))

with PdfPages(run.path / "sessions.pdf") as pdf:
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.95, "M1M3 balance-moment state per visit and per raise session",
             fontsize=14, va="top")
    fig.text(0.05, 0.88, "\n".join(summary), fontsize=10, va="top", family="monospace", wrap=True)
    pdf.savefig(fig); plt.close(fig)

    t = pd.to_datetime(s.obs_start, format="ISO8601")
    fig, ax = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for a, f in zip(ax, ["mx", "my", "mz"]):
        c = np.where(s.high, "C3", "C0")
        a.scatter(t, s[f"m1m3_bal_{f}"], s=1, c=c, rasterized=True)
        a.set_ylabel(f"balance {f} [N m]")
        lo, hi = s[f"m1m3_bal_{f}"].quantile([0.005, 0.995])
        a.set_ylim(lo, hi)
    ax[0].set_title(f"Balance moments per on-sky visit (altitude >= {ALT_MIN_DEG:.0f} deg); "
                    f"red: |(mx, my)| > {HIGH_NM:.0f} N m")
    ax[-1].set_xlabel("obs_start (UTC)")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].hist(g.high_frac, bins=40)
    ax[0].set_xlabel("fraction of on-sky visits high per session (dimensionless)")
    ax[0].set_ylabel("sessions")
    ax[0].set_title("Fraction of high visits per raise session")
    ax[1].hist(g.m1m3_bal_mx_nmad, bins=40, range=(0, g.m1m3_bal_mx_nmad.quantile(0.99)))
    ax[1].set_xlabel("nMAD of balance mx within session [N m]")
    ax[1].set_title("Within-session scatter of balance mx")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
print(run.path)
