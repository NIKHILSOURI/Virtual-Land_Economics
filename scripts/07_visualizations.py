"""
Generate the paper's core visualizations:
  1. Actual vs Predicted land value heatmap over the Decentraland grid
  2. Residual heatmap (where models over/under-predict)
  3. Moran scatterplot (spatial lag vs value)
  4. Model comparison bar chart
  5. Elasticity comparison chart (OLS coefficients)
  6. GNN training curve
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from libpysal.weights import KNN
from esda.moran import Moran
import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\results"
PROC_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\data\processed"
FIG_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\figures"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})


def fig1_actual_vs_predicted():
    df = pd.read_csv(f"{RESULTS_DIR}\\classical_predictions_test.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    sc0 = axes[0].scatter(df["x"], df["y"], c=df["log_price"], cmap="viridis", s=14, alpha=0.85)
    axes[0].set_title("Actual log(price) — test parcels")
    axes[0].set_xlabel("x (grid coordinate)")
    axes[0].set_ylabel("y (grid coordinate)")
    plt.colorbar(sc0, ax=axes[0], label="log(price+1), USD")

    sc1 = axes[1].scatter(df["x"], df["y"], c=df["ols_pred"], cmap="viridis", s=14, alpha=0.85,
                           vmin=df["log_price"].min(), vmax=df["log_price"].max())
    axes[1].set_title("Predicted log(price) — OLS hedonic model")
    axes[1].set_xlabel("x (grid coordinate)")
    axes[1].set_ylabel("y (grid coordinate)")
    plt.colorbar(sc1, ax=axes[1], label="predicted log(price+1), USD")

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}\\fig1_actual_vs_predicted.png", bbox_inches="tight")
    plt.close()
    print("Saved fig1_actual_vs_predicted.png")


def fig2_residual_heatmap():
    df = pd.read_csv(f"{RESULTS_DIR}\\classical_predictions_test.csv")
    gnn = pd.read_csv(f"{RESULTS_DIR}\\gnn_predictions_test.csv")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    models = [("ols_residual", "OLS", df), ("xgb_residual", "XGBoost", df), ("gnn_residual", "GNN", gnn)]

    for ax, (col, name, data) in zip(axes, models):
        vmax = max(abs(data[col].min()), abs(data[col].max()))
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        sc = ax.scatter(data["x"], data["y"], c=data[col], cmap="RdBu_r", norm=norm, s=14, alpha=0.85)
        ax.set_title(f"{name} residuals (test)\nblue=over-predicted, red=under-predicted")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        plt.colorbar(sc, ax=ax, label="residual (log price)")

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}\\fig2_residual_heatmap.png", bbox_inches="tight")
    plt.close()
    print("Saved fig2_residual_heatmap.png")


def fig3_moran_scatterplot():
    train = pd.read_csv(f"{PROC_DIR}\\train_indexed.csv")
    coords = train[["x", "y"]].values
    w = KNN.from_array(coords, k=8)
    w.transform = "r"
    y = train["log_price"].values
    mi = Moran(y, w)

    y_std = (y - y.mean()) / y.std()
    y_lag_std = w.sparse.dot(y_std)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y_std, y_lag_std, s=8, alpha=0.35, color="#2c7fb8")
    z = np.polyfit(y_std, y_lag_std, 1)
    xs = np.linspace(y_std.min(), y_std.max(), 100)
    ax.plot(xs, np.poly1d(z)(xs), color="#d7191c", linewidth=2,
            label=f"Moran's I = {mi.I:.3f} (p={mi.p_sim if hasattr(mi,'p_sim') else 0:.3f})")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.set_xlabel("Standardized log(price)")
    ax.set_ylabel("Spatial lag of standardized log(price)\n(mean of 8 nearest neighbors)")
    ax.set_title("Moran Scatterplot: Land Prices Cluster Spatially")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}\\fig3_moran_scatterplot.png", bbox_inches="tight")
    plt.close()
    print("Saved fig3_moran_scatterplot.png")


def fig4_model_comparison():
    classical = pd.read_csv(f"{RESULTS_DIR}\\classical_models_metrics.csv")
    gnn = pd.read_csv(f"{RESULTS_DIR}\\gnn_metrics.csv")
    all_metrics = pd.concat([classical, gnn], ignore_index=True)
    test_only = all_metrics[all_metrics["model"].str.contains("test")].copy()
    test_only["model_name"] = test_only["model"].str.replace("-test", "")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = ["#2c7fb8", "#7fcdbb", "#edf8b1", "#f03b20"]
    axes[0].bar(test_only["model_name"], test_only["r2_log"], color=colors)
    axes[0].set_ylabel("R² (log price, held-out test)")
    axes[0].set_title("Model Comparison: Out-of-Time R²")
    axes[0].axhline(0, color="black", linewidth=0.8)
    for i, v in enumerate(test_only["r2_log"]):
        axes[0].text(i, v + (0.02 if v >= 0 else -0.06), f"{v:.3f}", ha="center", fontsize=9)

    axes[1].bar(test_only["model_name"], test_only["mae"], color=colors)
    axes[1].set_ylabel("MAE (USD, held-out test) — log scale")
    axes[1].set_yscale("log")
    axes[1].set_title("Model Comparison: Mean Absolute Error")
    for i, v in enumerate(test_only["mae"]):
        axes[1].text(i, v * 1.15, f"{v:.0f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}\\fig4_model_comparison.png", bbox_inches="tight")
    plt.close()
    print("Saved fig4_model_comparison.png")


def fig5_elasticity_chart():
    ols = pd.read_csv(f"{RESULTS_DIR}\\ols_coefficients.csv")
    d = ols[ols["feature"].isin(["log_dist_to_center", "log_dist_to_road", "log_dist_to_plaza"])].copy()
    labels = {"log_dist_to_center": "Distance to center", "log_dist_to_road": "Distance to nearest road",
              "log_dist_to_plaza": "Distance to nearest plaza"}
    d["label"] = d["feature"].map(labels)
    d = d.sort_values("coefficient", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.errorbar(d["coefficient"], d["label"], xerr=1.96 * d["std_err"], fmt="o", color="#d7191c",
                capsize=4, markersize=7)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Elasticity (% change in price for a 1% increase in distance), 95% CI")
    ax.set_title("Distance Elasticities of Virtual Land Price (OLS, USD)")
    for y, (c, l) in enumerate(zip(d["coefficient"], d["label"])):
        ax.text(c, y + 0.22, f"{c:.3f}", ha="center", fontsize=9)
    ax.set_xlim(-0.3, 0.02)
    ax.set_ylim(-0.5, 2.7)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}\\fig5_elasticity_chart.png", bbox_inches="tight")
    plt.close()
    print("Saved fig5_elasticity_chart.png")


def fig8_cutoff_robustness():
    r = pd.read_csv(f"{RESULTS_DIR}\\robustness_cutoffs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(r["cutoff"], r["elast_dist_center"], "o-", label="Center", color="#d7191c")
    axes[0].plot(r["cutoff"], r["elast_dist_road"], "s-", label="Road", color="#2c7fb8")
    axes[0].plot(r["cutoff"], r["elast_dist_plaza"], "^-", label="Plaza", color="#7fcdbb")
    axes[0].set_ylim(-0.3, 0)
    axes[0].set_title("Distance elasticities are stable across cutoffs")
    axes[0].set_ylabel("Elasticity")
    axes[0].set_xlabel("Train/test cutoff date")
    axes[0].legend()
    axes[1].bar(r["cutoff"], r["test_r2_log"].clip(lower=-6), color="#f03b20")
    axes[1].axhline(0, color="black", linewidth=0.8)
    for i, v in enumerate(r["test_r2_log"]):
        if v >= 0:
            axes[1].text(i, v + 0.15, f"{v:.2f}", ha="center", fontsize=9)
        else:
            axes[1].text(i, max(v, -6) + 0.3, f"{v:.2f}", ha="center", fontsize=9, color="white", fontweight="bold")
    axes[1].set_title("Out-of-time R² depends heavily on the cutoff\n(bars clipped at -6; first cutoff is -49.8)")
    axes[1].set_ylabel("Test R² (log price)")
    axes[1].set_xlabel("Train/test cutoff date")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}\\fig8_cutoff_robustness.png", bbox_inches="tight")
    plt.close()
    print("Saved fig8_cutoff_robustness.png")


def fig6_gnn_training_curve():
    hist = pd.read_csv(f"{RESULTS_DIR}\\gnn_training_history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(hist["epoch"], hist["fit_r2"], label="Fit R² (training)", color="#2c7fb8")
    axes[0].plot(hist["epoch"], hist["val_r2"], label="Validation R²", color="#f03b20")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("R²")
    axes[0].set_title("Full training run (epochs 0-299)")
    axes[0].axhline(0, color="gray", linewidth=0.5)
    axes[0].legend()

    converged = hist[hist["epoch"] >= 40]
    axes[1].plot(converged["epoch"], converged["fit_r2"], label="Fit R² (training)", color="#2c7fb8")
    axes[1].plot(converged["epoch"], converged["val_r2"], label="Validation R²", color="#f03b20")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("R²")
    axes[1].set_title("Zoomed: epochs 40-299 (convergence detail)")
    axes[1].axhline(0, color="gray", linewidth=0.5)
    axes[1].legend()

    fig.suptitle("GraphSAGE GNN Training Curve", y=1.02, fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}\\fig6_gnn_training_curve.png", bbox_inches="tight")
    plt.close()
    print("Saved fig6_gnn_training_curve.png")


def fig7_morans_i_comparison():
    mi = pd.read_csv(f"{RESULTS_DIR}\\morans_i_results.csv")
    train_mi = mi[mi["model"].str.contains(r"\(train\)")].copy()
    train_mi["model_name"] = train_mi["model"].str.replace(" (train)", "", regex=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#2c7fb8", "#7fcdbb", "#edf8b1", "#f03b20"]
    bars = ax.bar(train_mi["model_name"], train_mi["morans_i"], color=colors)
    raw_i = mi[mi["model"].str.contains("Raw")]["morans_i"].values[0]
    ax.axhline(raw_i, color="black", linestyle="--", linewidth=1.2, label=f"Raw price Moran's I = {raw_i:.3f}")
    ax.set_ylabel("Moran's I (residuals, train)")
    ax.set_title("Residual Spatial Autocorrelation by Model\n(lower = more spatial structure captured)")
    ax.legend()
    for i, v in enumerate(train_mi["morans_i"]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}\\fig7_morans_i_comparison.png", bbox_inches="tight")
    plt.close()
    print("Saved fig7_morans_i_comparison.png")


if __name__ == "__main__":
    fig1_actual_vs_predicted()
    fig2_residual_heatmap()
    fig3_moran_scatterplot()
    fig4_model_comparison()
    fig5_elasticity_chart()
    fig8_cutoff_robustness()
    fig6_gnn_training_curve()
    fig7_morans_i_comparison()
    print("\nALL FIGURES GENERATED.")
