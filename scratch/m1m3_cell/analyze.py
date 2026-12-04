"""Correlate M1M3 support telemetry with coadd-minus-MIW residuals and FAM DZ terms.

Reads the outputs of join_blocks.py. Prints Pearson r and Spearman rho with n for each
(target, predictor) pair; per-night medians for the FAM DZ terms.

    python analyze.py PREFIX
"""
import sys
import numpy as np, pandas as pd
from scipy import stats

prefix = sys.argv[1]
pd.set_option("display.width", 250)
b = pd.read_parquet(f"{prefix}_blocks.parquet")
b = b[b.m1m3_n > 0].copy()
b["m1m3_bal_m_mag"] = np.hypot(b.m1m3_bal_mx, b.m1m3_bal_my)
PRED = ["m1m3_bal_mx", "m1m3_bal_my", "m1m3_bal_m_mag", "m1m3_bal_fz", "m1m3_bal_fy",
        "m1m3_hp_mx", "m1m3_hp_my", "m1m3_ims_zPosition", "m1m3_ims_xRotation", "m1m3_ims_yRotation",
        "z_gradient", "radial_gradient", "alt"]


def corr_table(df, targets, preds):
    rows = []
    for t in targets:
        for p in preds:
            ok = df[[t, p]].dropna()
            if len(ok) < 8:
                continue
            r = stats.pearsonr(ok[t], ok[p])[0]
            rho, prho = stats.spearmanr(ok[t], ok[p])
            rows.append(dict(target=t, predictor=p, n=len(ok), pearson_r=r, spearman_rho=rho, p_spearman=prho))
    return pd.DataFrame(rows)


tb = corr_table(b, ["resid_rms_z5", "resid_rms_z6", "resid_rms_z7", "resid_rms_z8", "resid_rms_combined",
                    "umode_1", "umode_2", "umode_3", "umode_4"], PRED)
print(f"coadd blocks with M1M3 telemetry: n = {len(b)}, nights = {b.day_obs.nunique()}")
print("strongest |spearman rho| per target (dimensionless; resid_rms in um of wavefront):")
print(tb.loc[tb.groupby("target").spearman_rho.apply(lambda s: s.abs().idxmax())].round(3).to_string(index=False))
tb.to_csv(f"{prefix}_block_corr.csv", index=False)

f = pd.read_parquet(f"{prefix}_fam_dz.parquet").dropna(subset=["bal_mx"])
f["bal_m_mag"] = np.hypot(f.bal_mx, f.bal_my)
terms = ["dz_k4_j4", "dz_k5_j5", "dz_k6_j6", "dz_k5_j6", "dz_k6_j5", "dz_k1_j5", "dz_k1_j6"]
tf = corr_table(f, terms, ["bal_mx", "bal_my", "bal_m_mag", "bal_fz", "ims_zPosition", "ims_xRotation",
                           "ims_yRotation", "el_actualPosition"])
print(f"\nFAM pairs with M1M3 telemetry: n = {len(f)}, nights = {f.day_obs.nunique()}")
print(tf.round(3).to_string(index=False))
tf.to_csv(f"{prefix}_fam_corr.csv", index=False)
g = f.groupby("day_obs").agg(n=("visit_id", "size"), bal_mx=("bal_mx", "median"), bal_my=("bal_my", "median"),
                             el=("el_actualPosition", "median"),
                             **{t: (t, "median") for t in terms[:3]})
print("\nper-night medians (balance moments N m, elevation deg, DZ um of wavefront):")
print(g.round(3).to_string())
