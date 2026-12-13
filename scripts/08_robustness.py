"""
Cutoff-sensitivity check: refit the OLS hedonic model for several train/test
cutoff dates and record out-of-time R^2 and the distance elasticities.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import r2_score

PROC_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\data\processed"
RESULTS_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\results"
CUTOFFS = ["2022-04-01", "2022-07-01", "2022-10-01", "2023-01-01", "2023-07-01"]
LOGS = ["dist_to_center", "dist_to_plaza", "dist_to_road"]


def design(df):
    X = pd.DataFrame({f"log_{c}": np.log1p(df[c]) for c in LOGS})
    X["is_estate"] = df["is_estate"].astype(int)
    X["estate_size"] = df["estate_size"]
    X["hist_sale_count"] = df["hist_sale_count"]
    X["trend_pre_peak"] = df["trend_pre_peak"]
    X["trend_post_peak"] = df["trend_post_peak"]
    dd = pd.get_dummies(df["district_type"], prefix="district", drop_first=True)
    return pd.concat([X, dd], axis=1).astype(float)


if __name__ == "__main__":
    df = pd.read_csv(f"{PROC_DIR}\\full_dataset.csv", parse_dates=["timestamp"])
    rows = []
    for c in CUTOFFS:
        tr, te = df[df["timestamp"] < c], df[df["timestamp"] >= c]
        Xtr, Xte = design(tr), design(te)
        Xte = Xte.reindex(columns=Xtr.columns, fill_value=0.0)
        m = sm.OLS(tr["log_price"].values, sm.add_constant(Xtr)).fit()
        pred = m.predict(sm.add_constant(Xte, has_constant="add"))
        rows.append({
            "cutoff": c, "n_train": len(tr), "n_test": len(te),
            "test_r2_log": r2_score(te["log_price"], pred),
            "median_abs_log_err": float(np.median(np.abs(te["log_price"].values - pred))),
            "elast_dist_center": m.params["log_dist_to_center"],
            "elast_dist_road": m.params["log_dist_to_road"],
            "elast_dist_plaza": m.params["log_dist_to_plaza"],
        })
    out = pd.DataFrame(rows)
    out.to_csv(f"{RESULTS_DIR}\\robustness_cutoffs_reproduced.csv", index=False)
    print(out.to_string())
