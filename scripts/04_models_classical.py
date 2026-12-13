"""
Fit the three classical/ML baseline models:
  1. OLS Hedonic Regression       -> elasticities (headline economic result)
  2. Spatial Autoregressive (SAR) -> spatial econometrics baseline
  3. XGBoost                      -> non-spatial ML baseline

All models predict log(price). Metrics (R2, MAE, RMSE) are computed on the
original price scale (after exponentiating) AND on log scale for comparability
with published hedonic elasticity studies.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import json
import warnings
warnings.filterwarnings("ignore")

PROC_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\data\processed"
RESULTS_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\results"

FEATURES_NUM = ["dist_to_center", "dist_to_plaza", "dist_to_road", "estate_size", "hist_sale_count"]
FEATURE_LOGS = ["dist_to_center", "dist_to_plaza", "dist_to_road"]  # log-transform distances for elasticity interpretation


def prep_features(df):
    df = df.copy()
    for col in FEATURE_LOGS:
        df[f"log_{col}"] = np.log1p(df[col])
    df["is_estate"] = df["is_estate"].astype(int)

    district_dummies = pd.get_dummies(df["district_type"], prefix="district", drop_first=True)
    # Piecewise-linear ("hinge") time trend: USD land prices trace a genuine
    # boom (2018-2021) then bust (2022-2026) cycle peaking ~Nov 2021-Feb 2022.
    # A single linear trend, fit mostly on the rising phase, extrapolates in
    # the WRONG direction once the test period is entirely past the peak - not
    # a bug, but a sign the model was never shown the reversal. The training
    # window now runs through end-2022 (see 02_clean_and_engineer.py), which
    # includes a full year of the actual decline, so both segments of the
    # hinge are estimated from real data rather than extrapolated blindly.
    feature_cols = ([f"log_{c}" for c in FEATURE_LOGS] +
                     ["is_estate", "estate_size", "hist_sale_count", "trend_pre_peak", "trend_post_peak"])
    X = pd.concat([df[feature_cols], district_dummies], axis=1)
    X = X.astype(float)
    return X, df["log_price"].values, X.columns.tolist()


# Features that represent actual spatial/economic elasticities (used for the
# headline elasticity comparison table). time_trend* are macro-cycle CONTROLS,
# not economic elasticities of interest, and are excluded from that table.
ELASTICITY_FEATURES = [f"log_{c}" for c in FEATURE_LOGS] + ["is_estate", "estate_size", "hist_sale_count"]


def evaluate(y_true_log, y_pred_log, label):
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(np.clip(y_pred_log, -20, 20))
    r2_log = r2_score(y_true_log, y_pred_log)
    r2_price = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"  [{label}] R2(log)={r2_log:.4f}  R2(price)={r2_price:.4f}  MAE={mae:.2f}  RMSE={rmse:.2f}")
    return {"model": label, "r2_log": r2_log, "r2_price": r2_price, "mae": mae, "rmse": rmse}


def fit_ols(X_train, y_train, X_test, y_test, feature_names):
    print("\n=== Model 1: OLS Hedonic Regression ===")
    X_train_c = sm.add_constant(X_train)
    X_test_c = sm.add_constant(X_test, has_constant="add")
    model = sm.OLS(y_train, X_train_c).fit()
    print(model.summary().as_text()[:3000])

    y_pred_train = model.predict(X_train_c)
    y_pred_test = model.predict(X_test_c)

    metrics_train = evaluate(y_train, y_pred_train, "OLS-train")
    metrics_test = evaluate(y_test, y_pred_test, "OLS-test")

    coefs = pd.DataFrame({
        "feature": ["const"] + feature_names,
        "coefficient": model.params.values,
        "std_err": model.bse.values,
        "p_value": model.pvalues.values,
    })
    coefs["elasticity_pct"] = (np.exp(coefs["coefficient"]) - 1) * 100  # % change in price per unit log-feature
    coefs["is_control"] = ~coefs["feature"].isin(ELASTICITY_FEATURES)

    residuals_train = y_train - y_pred_train
    residuals_test = y_test - y_pred_test

    return {
        "metrics": [metrics_train, metrics_test],
        "coefficients": coefs,
        "predictions_test": y_pred_test,
        "residuals_train": residuals_train,
        "residuals_test": residuals_test,
    }


def fit_xgboost(X_train, y_train, X_test, y_test, feature_names):
    print("\n=== Model 3: XGBoost (non-spatial ML baseline) ===")
    model = xgb.XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    metrics_train = evaluate(y_train, y_pred_train, "XGBoost-train")
    metrics_test = evaluate(y_test, y_pred_test, "XGBoost-test")

    importances = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    print(importances.to_string())

    residuals_train = y_train - y_pred_train
    residuals_test = y_test - y_pred_test

    return {
        "metrics": [metrics_train, metrics_test],
        "feature_importance": importances,
        "predictions_test": y_pred_test,
        "residuals_train": residuals_train,
        "residuals_test": residuals_test,
        "model": model,
    }


def fit_sar(train_df, test_df, X_train, y_train, X_test, y_test, feature_names, k=8):
    """
    Spatial Autoregressive (SAR) lag model via Maximum Likelihood (pysal/spreg).
    Fit on the training spatial weight matrix (KNN over train coordinates).
    For out-of-sample test prediction we use the reduced-form long-run multiplier
    approximation: y_hat = X*beta / (1 - rho), since true neighbor outcomes for
    held-out test parcels' neighbors are partly OTHER held-out test parcels
    (whose prices are equally unobserved), we use the partitioned spatial-lag
    prediction formula (LeSage & Pace, 2009, Ch. 4): build a k-NN graph over
    the COMBINED train+test coordinates, partition it into test-vs-train and
    test-vs-test blocks, and solve
        y_test = (I - rho * W_tt)^{-1} (rho * W_tr @ y_train_observed + X_test @ beta)
    which uses the ACTUAL observed training prices as neighbor information
    wherever a test parcel's nearest neighbors happen to be training parcels,
    and solves the implicit system for the remaining test-test dependencies.
    This is materially more rigorous than a plain reduced-form long-run
    multiplier, though it still cannot use other test parcels' own true
    prices as inputs (those are exactly what we're evaluating).
    """
    print("\n=== Model 2: Spatial Autoregressive (SAR) ===")
    try:
        from libpysal.weights import KNN
        from spreg import ML_Lag
        from scipy.sparse import identity, csr_matrix
        from scipy.sparse.linalg import spsolve
    except ImportError as e:
        print(f"  SAR skipped - missing package: {e}")
        return None

    coords_train = train_df[["x", "y"]].values
    w = KNN.from_array(coords_train, k=k)
    w.transform = "r"

    X_train_arr = X_train.values
    y_train_arr = y_train.reshape(-1, 1)

    model = ML_Lag(y_train_arr, X_train_arr, w=w, name_y="log_price", name_x=feature_names)

    rho = model.rho
    betas = model.betas.flatten()  # [const?, betas..., rho] depending on spreg version
    print(f"  Spatial autoregressive coefficient (rho): {rho:.4f}")

    # betas from spreg ML_Lag: [intercept, beta_1...beta_k, rho] typically last is rho
    n_features = X_train_arr.shape[1]
    beta_vals = betas[:n_features + 1]  # intercept + features
    coefs = pd.DataFrame({
        "feature": ["const"] + feature_names,
        "coefficient": beta_vals,
    })
    coefs["elasticity_pct"] = (np.exp(coefs["coefficient"]) - 1) * 100
    coefs["is_control"] = ~coefs["feature"].isin(ELASTICITY_FEATURES)

    # In-sample: use the model's ACTUAL fitted values (model.predy), which use
    # the true observed spatial lag (W*y with real neighbor prices) - this is
    # the correct basis for the in-sample Moran's I residual diagnostic.
    y_pred_train_log = model.predy.flatten()
    residuals_train = y_train - y_pred_train_log

    # Out-of-sample (test): partitioned spatial-lag prediction using the
    # combined train+test k-NN graph (see docstring). Test parcels whose
    # nearest neighbors are training parcels borrow real observed prices;
    # the remaining test-test dependency is solved for directly rather than
    # approximated.
    n_train, n_test = len(train_df), len(test_df)
    combined_coords = np.vstack([train_df[["x", "y"]].values, test_df[["x", "y"]].values])
    w_full = KNN.from_array(combined_coords, k=k)
    w_full.transform = "r"
    W_full = w_full.sparse  # (n_train+n_test) x (n_train+n_test), row-standardized

    W_tr = W_full[n_train:, :n_train]   # test rows -> train columns
    W_tt = W_full[n_train:, n_train:]   # test rows -> test columns

    X_test_arr = X_test.values
    rhs = rho * (W_tr @ y_train.reshape(-1, 1)) + (X_test_arr @ beta_vals[1:] + beta_vals[0]).reshape(-1, 1)
    lhs = identity(n_test, format="csr") - rho * csr_matrix(W_tt)
    y_pred_test_log = spsolve(lhs, rhs).flatten()

    metrics_train = evaluate(y_train, y_pred_train_log, "SAR-train")
    metrics_test = evaluate(y_test, y_pred_test_log, "SAR-test")

    residuals_test = y_test - y_pred_test_log

    return {
        "rho": rho,
        "metrics": [metrics_train, metrics_test],
        "coefficients": coefs,
        "predictions_test": y_pred_test_log.flatten(),
        "residuals_train": residuals_train,
        "residuals_test": residuals_test,
    }


if __name__ == "__main__":
    train_df = pd.read_csv(f"{PROC_DIR}\\train_indexed.csv")
    test_df = pd.read_csv(f"{PROC_DIR}\\test_indexed.csv")

    X_train, y_train, feature_names = prep_features(train_df)
    X_test, y_test, _ = prep_features(test_df)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    all_metrics = []
    all_coefs = {}

    ols_result = fit_ols(X_train, y_train, X_test, y_test, feature_names)
    all_metrics.extend(ols_result["metrics"])
    all_coefs["OLS"] = ols_result["coefficients"]

    sar_result = fit_sar(train_df, test_df, X_train, y_train, X_test, y_test, feature_names)
    if sar_result:
        all_metrics.extend(sar_result["metrics"])
        all_coefs["SAR"] = sar_result["coefficients"]

    xgb_result = fit_xgboost(X_train, y_train, X_test, y_test, feature_names)
    all_metrics.extend(xgb_result["metrics"])

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(f"{RESULTS_DIR}\\classical_models_metrics.csv", index=False)
    print("\n\n=== FINAL METRICS TABLE ===")
    print(metrics_df.to_string())

    for name, coefs in all_coefs.items():
        coefs.to_csv(f"{RESULTS_DIR}\\{name.lower()}_coefficients.csv", index=False)

    # save predictions + residuals for later visualization/diagnostics
    pred_out = test_df[["x", "y", "log_price", "price_tokens", "timestamp"]].copy()
    pred_out["ols_pred"] = ols_result["predictions_test"]
    pred_out["ols_residual"] = ols_result["residuals_test"]
    if sar_result:
        pred_out["sar_pred"] = sar_result["predictions_test"]
        pred_out["sar_residual"] = sar_result["residuals_test"]
    pred_out["xgb_pred"] = xgb_result["predictions_test"]
    pred_out["xgb_residual"] = xgb_result["residuals_test"]
    pred_out.to_csv(f"{RESULTS_DIR}\\classical_predictions_test.csv", index=False)

    # train residuals (for Moran's I diagnostics - larger, more robust sample)
    train_out = train_df[["x", "y", "log_price", "price_tokens", "timestamp"]].copy()
    train_out["ols_residual"] = ols_result["residuals_train"]
    if sar_result:
        train_out["sar_residual"] = sar_result["residuals_train"]
    train_out["xgb_residual"] = xgb_result["residuals_train"]
    train_out.to_csv(f"{RESULTS_DIR}\\classical_predictions_train.csv", index=False)

    xgb_result["feature_importance"].to_csv(f"{RESULTS_DIR}\\xgboost_feature_importance.csv", index=False)

    print("\nDONE. Results saved to", RESULTS_DIR)
