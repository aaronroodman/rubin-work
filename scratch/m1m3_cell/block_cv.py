"""Leave-night-out cross-validated R2 of the coadd-minus-MIW residual RMS for nested Huber
models: thermal gradients and elevation, with and without the M1M3 balance moments.

    python block_cv.py PREFIX
"""
import sys
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats

b = pd.read_parquet(f"{sys.argv[1]}_blocks.parquet")
G = {"zg": "va_m1m3_z_gradient_c_per_m", "yg": "va_m1m3_y_gradient_c_per_m",
     "xg": "va_m1m3_x_gradient_c_per_m", "rg": "va_m1m3_radial_gradient_c_per_m"}
b = b.rename(columns={v: k for k, v in G.items()})
b["mx"] = b.m1m3_bal_mx / 1e3
b["my"] = b.m1m3_bal_my / 1e3
b["fz"] = b.m1m3_bal_fz / 1e3
b["sin_alt"] = np.sin(np.deg2rad(b.alt))
MODELS = {"zg": ["zg"], "zg+yg+sin_alt": ["zg", "yg", "sin_alt"],
          "zg+yg+sin_alt+mx": ["zg", "yg", "sin_alt", "mx"],
          "zg+yg+sin_alt+mx+my+fz": ["zg", "yg", "sin_alt", "mx", "my", "fz"],
          "mx only": ["mx"], "sin_alt only": ["sin_alt"]}
need = ["zg", "yg", "sin_alt", "mx", "my", "fz"]
b = b.dropna(subset=need)
print(f"n = {len(b)} blocks, {b.day_obs.nunique()} nights; corr(mx, zg) r = "
      f"{stats.pearsonr(b.mx, b.zg)[0]:+.2f}, corr(mx, sin_alt) r = {stats.pearsonr(b.mx, b.sin_alt)[0]:+.2f}")
for t in ["resid_rms_z5", "resid_rms_z6", "resid_rms_z7", "resid_rms_z8", "resid_rms_combined"]:
    out = []
    for name, X in MODELS.items():
        pred = pd.Series(np.nan, index=b.index)
        for night in b.day_obs.unique():
            tr, te = b.day_obs != night, b.day_obs == night
            m = sm.RLM(b.loc[tr, t], sm.add_constant(b.loc[tr, X]), M=sm.robust.norms.HuberT()).fit()
            pred[te] = m.predict(sm.add_constant(b.loc[te, X], has_constant="add"))
        r2 = 1 - ((b[t] - pred) ** 2).sum() / ((b[t] - b[t].mean()) ** 2).sum()
        out.append(f"{name}: {r2:+.3f}")
    print(f"{t:20s} CV R2 (dimensionless) ", " | ".join(out))
