"""Open-loop optical state (value_added optical_state dof_olr) against the M1M3 balance-moment
state, one median per raise session. Spearman rho of each DOF's session median with the
session balance mx and my, and the high-minus-normal difference in units of the normal
sessions' nMAD.

    python olr_vs_state.py sessions.parquet VARIANT
"""
import sys
import numpy as np, pandas as pd
from scipy import stats
from rubinwork.products.value_added import reader as va

s = pd.read_parquet(sys.argv[1]).sort_values("t_active")
variant = sys.argv[2]
con = va.open_db()
o = con.execute("SELECT o.visit_id, o.dof_olr, o.resid_rms_um, o.fwhm_cwfs_arcsec, o.elevation_deg, v.obs_start "
                "FROM optical_state o JOIN visit_telemetry v USING (visit_id) WHERE o.variant_id = ? AND o.ok",
                [variant]).df()
o["t"] = pd.to_datetime(o.obs_start, format="ISO8601").dt.tz_localize("UTC")
o = o.sort_values("t")
o = pd.merge_asof(o, s[["t_active", "t_end", "bal_mx", "bal_my", "bal_fz"]], left_on="t", right_on="t_active")
o = o[o.t < o.t_end]
D = np.vstack(o.dof_olr.values)
names = [f"dof{i}" for i in range(D.shape[1])]
o = pd.concat([o.reset_index(drop=True), pd.DataFrame(D, columns=names)], axis=1)
g = o.groupby("t_active").agg(n=("visit_id", "size"), bal_mx=("bal_mx", "first"), bal_my=("bal_my", "first"),
                              el=("elevation_deg", "median"), resid=("resid_rms_um", "median"),
                              fwhm=("fwhm_cwfs_arcsec", "median"), **{c: (c, "median") for c in names})
g = g[g.n >= 20]
g["high"] = np.hypot(g.bal_mx, g.bal_my) > 700
nm = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
rows = []
for c in names + ["resid", "fwhm", "el"]:
    rx = stats.spearmanr(g[c], g.bal_mx)[0]; ry = stats.spearmanr(g[c], g.bal_my)[0]
    dlt = g[g.high][c].median() - g[~g.high][c].median()
    p = stats.mannwhitneyu(g[g.high][c], g[~g.high][c]).pvalue
    rows.append(dict(q=c, rho_mx=rx, rho_my=ry, high_minus_normal=dlt, in_nmad=dlt / nm(g[~g.high][c]), p_mw=p))
r = pd.DataFrame(rows)
g.to_parquet("olr_sessions.parquet")
print(f"{variant}: {len(o)} visits in {len(g)} sessions with >= 20 visits, {g.high.sum()} high-moment")
pd.set_option("display.width", 200)
print(r.reindex(r.in_nmad.abs().sort_values(ascending=False).index).head(15).round(3).to_string(index=False))
print("p_mw < 0.01 count:", (r.p_mw < 0.01).sum(), "of", len(r), "(expected by chance ~", round(0.01 * len(r), 1), ")")
