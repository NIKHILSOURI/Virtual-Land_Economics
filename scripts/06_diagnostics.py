"""
Spatial diagnostics: Moran's I test on residuals of each of the four models.

If residuals still show significant positive spatial autocorrelation, the
model has failed to capture all spatial structure in prices (evidence that
classical hedonic theory doesn't fully transfer, or that the model is
mis-specified). If residuals show no significant spatial pattern, the model
(and, for OLS/SAR, the theory) has successfully absorbed the spatial signal.
"""
import numpy as np
import pandas as pd
from libpysal.weights import KNN
from esda.moran import Moran
import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\results"
K = 8


def moran_test(df, residual_col, label):
    coords = df[["x", "y"]].values
    w = KNN.from_array(coords, k=K)
    w.transform = "r"
    resid = df[residual_col].values
    mi = Moran(resid, w, permutations=999)
    print(f"  [{label}] Moran's I = {mi.I:.4f}   p-value (999 perm) = {mi.p_sim:.4f}   z-score = {mi.z_sim:.3f}")
    return {"model": label, "morans_i": mi.I, "p_value": mi.p_sim, "z_score": mi.z_sim,
            "n": len(df), "interpretation": "significant clustering" if mi.p_sim < 0.05 else "no significant pattern"}


if __name__ == "__main__":
    results = []

    print("=== Moran's I on TRAIN residuals (larger sample, primary diagnostic) ===")
    train_pred = pd.read_csv(f"{RESULTS_DIR}\\classical_predictions_train.csv")
    gnn_train_pred = pd.read_csv(f"{RESULTS_DIR}\\gnn_predictions_train.csv")

    results.append(moran_test(train_pred, "ols_residual", "OLS (train)"))
    if "sar_residual" in train_pred.columns:
        results.append(moran_test(train_pred, "sar_residual", "SAR (train)"))
    results.append(moran_test(train_pred, "xgb_residual", "XGBoost (train)"))
    results.append(moran_test(gnn_train_pred, "gnn_residual", "GNN (train)"))

    print("\n=== Moran's I on TEST residuals (secondary / out-of-sample check) ===")
    test_pred = pd.read_csv(f"{RESULTS_DIR}\\classical_predictions_test.csv")
    gnn_test_pred = pd.read_csv(f"{RESULTS_DIR}\\gnn_predictions_test.csv")

    results.append(moran_test(test_pred, "ols_residual", "OLS (test)"))
    if "sar_residual" in test_pred.columns:
        results.append(moran_test(test_pred, "sar_residual", "SAR (test)"))
    results.append(moran_test(test_pred, "xgb_residual", "XGBoost (test)"))
    results.append(moran_test(gnn_test_pred, "gnn_residual", "GNN (test)"))

    print("\n=== Moran's I on RAW PRICES (baseline: does price itself cluster spatially?) ===")
    raw_train = pd.read_csv(r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\data\processed\train_indexed.csv")
    results.append(moran_test(raw_train, "log_price", "Raw log(price) (train, no model)"))

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{RESULTS_DIR}\\morans_i_results.csv", index=False)
    print("\n\n=== FULL MORAN'S I TABLE ===")
    print(results_df.to_string())
    print("\nDONE.")
