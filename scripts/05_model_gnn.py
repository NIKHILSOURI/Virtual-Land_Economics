"""
Graph Neural Network (GraphSAGE-style, mean aggregator) for parcel price
prediction. Implemented directly in PyTorch (no torch-geometric dependency,
which has fragile Windows/CPU wheel-matching requirements) using the KNN
adjacency edge list built in 03_spatial_graph.py.

Nodes = parcels (sales), edges = k-NN spatial adjacency.
Each layer: h_v' = ReLU( W_self @ h_v + W_neigh @ mean_{u in N(v)}(h_u) )
Final layer is linear -> predicts log(price).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

PROC_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\data\processed"
RESULTS_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\results"

torch.manual_seed(42)
np.random.seed(42)

FEATURE_LOGS = ["dist_to_center", "dist_to_plaza", "dist_to_road"]


def build_features(df):
    df = df.copy()
    for col in FEATURE_LOGS:
        df[f"log_{col}"] = np.log1p(df[col])
    df["is_estate"] = df["is_estate"].astype(int)
    district_dummies = pd.get_dummies(df["district_type"], prefix="district", drop_first=True)
    feature_cols = ([f"log_{c}" for c in FEATURE_LOGS] +
                     ["is_estate", "estate_size", "hist_sale_count", "trend_pre_peak", "trend_post_peak"])
    X = pd.concat([df[feature_cols], district_dummies], axis=1).astype(float)
    return X


class MeanAggGraphSAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.w_self = nn.Linear(in_dim, out_dim)
        self.w_neigh = nn.Linear(in_dim, out_dim)

    def forward(self, h, adj_mean_matrix):
        neigh_agg = torch.sparse.mm(adj_mean_matrix, h)
        out = self.w_self(h) + self.w_neigh(neigh_agg)
        return out


class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, out_dim=1, n_layers=3, dropout=0.2):
        super().__init__()
        self.layers = nn.ModuleList()
        dims = [in_dim] + [hidden_dim] * (n_layers - 1)
        for i in range(n_layers - 1):
            self.layers.append(MeanAggGraphSAGELayer(dims[i], dims[i + 1]))
        self.out_layer = MeanAggGraphSAGELayer(dims[-1], out_dim)
        self.dropout = dropout

    def forward(self, h, adj):
        for layer in self.layers:
            h = F.relu(layer(h, adj))
            h = F.dropout(h, p=self.dropout, training=self.training)
        out = self.out_layer(h, adj)
        return out.squeeze(-1)


def build_row_normalized_adj(edge_df, n_nodes):
    """Row-normalized (mean-aggregator) sparse adjacency matrix."""
    src = edge_df["source"].values
    tgt = edge_df["target"].values
    counts = np.bincount(src, minlength=n_nodes).astype(float)
    counts[counts == 0] = 1.0
    weights = 1.0 / counts[src]

    idx = torch.tensor(np.vstack([src, tgt]), dtype=torch.long)
    vals = torch.tensor(weights, dtype=torch.float32)
    adj = torch.sparse_coo_tensor(idx, vals, size=(n_nodes, n_nodes)).coalesce()
    return adj


def evaluate(y_true_log, y_pred_log, label):
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(np.clip(y_pred_log, -20, 20))
    r2_log = r2_score(y_true_log, y_pred_log)
    r2_price = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"  [{label}] R2(log)={r2_log:.4f}  R2(price)={r2_price:.4f}  MAE={mae:.2f}  RMSE={rmse:.2f}")
    return {"model": label, "r2_log": r2_log, "r2_price": r2_price, "mae": mae, "rmse": rmse}


if __name__ == "__main__":
    full_df = pd.read_csv(f"{PROC_DIR}\\full_dataset_indexed.csv")
    edge_df = pd.read_csv(f"{PROC_DIR}\\knn_edges.csv")

    full_df = full_df.sort_values("node_id").reset_index(drop=True)
    assert (full_df["node_id"].values == np.arange(len(full_df))).all()

    X_full = build_features(full_df)
    y_full = full_df["log_price"].values.astype(np.float32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_full.values.astype(np.float32))

    n_nodes = len(full_df)
    adj = build_row_normalized_adj(edge_df, n_nodes)

    is_train = full_df["timestamp"] < full_df.iloc[int(n_nodes * 0.8)]["timestamp"]
    train_mask = torch.tensor((full_df["timestamp"] < full_df.sort_values("timestamp").iloc[int(n_nodes*0.8)]["timestamp"]).values)
    # use the same time cutoff as the classical models' split for exact comparability
    train_idx_df = pd.read_csv(f"{PROC_DIR}\\train_indexed.csv")
    test_idx_df = pd.read_csv(f"{PROC_DIR}\\test_indexed.csv")
    train_node_ids = set(train_idx_df["node_id"].dropna().astype(int).tolist())
    test_node_ids = set(test_idx_df["node_id"].dropna().astype(int).tolist())

    train_mask_full = torch.tensor(full_df["node_id"].isin(train_node_ids).values)
    test_mask = torch.tensor(full_df["node_id"].isin(test_node_ids).values)

    # Carve a validation split OUT OF the training period only (last 15% by
    # time within train) for checkpoint selection - the held-out test set must
    # never influence model/checkpoint selection, only final reporting.
    train_df_sorted = train_idx_df.sort_values("timestamp").reset_index(drop=True)
    val_cutoff_idx = int(len(train_df_sorted) * 0.85)
    val_cutoff_date = train_df_sorted.iloc[val_cutoff_idx]["timestamp"]
    fit_node_ids = set(train_df_sorted[train_df_sorted["timestamp"] < val_cutoff_date]["node_id"].dropna().astype(int))
    val_node_ids = set(train_df_sorted[train_df_sorted["timestamp"] >= val_cutoff_date]["node_id"].dropna().astype(int))

    fit_mask = torch.tensor(full_df["node_id"].isin(fit_node_ids).values)
    val_mask = torch.tensor(full_df["node_id"].isin(val_node_ids).values)
    train_mask = train_mask_full  # used for final "train" metric reporting (all training data)

    print(f"Fit nodes: {fit_mask.sum().item()}, Val nodes (for checkpoint selection): {val_mask.sum().item()}, "
          f"Test nodes (held out, untouched): {test_mask.sum().item()}")

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_full, dtype=torch.float32)

    model = GraphSAGE(in_dim=X_tensor.shape[1], hidden_dim=64, out_dim=1, n_layers=3, dropout=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    n_epochs = 300
    best_val_r2 = -np.inf
    best_state = None
    history = []

    print("\nTraining GraphSAGE GNN (checkpoint selection on validation split only)...")
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        out = model(X_tensor, adj)
        loss = loss_fn(out[fit_mask], y_tensor[fit_mask])
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == n_epochs - 1:
            model.eval()
            with torch.no_grad():
                out_eval = model(X_tensor, adj)
                fit_pred = out_eval[fit_mask].numpy()
                val_pred = out_eval[val_mask].numpy()
                fit_true = y_tensor[fit_mask].numpy()
                val_true = y_tensor[val_mask].numpy()
                fit_r2 = r2_score(fit_true, fit_pred)
                val_r2 = r2_score(val_true, val_pred)
                history.append({"epoch": epoch, "train_loss": loss.item(), "fit_r2": fit_r2, "val_r2": val_r2})
                print(f"  epoch {epoch:3d}  loss={loss.item():.4f}  fit_R2={fit_r2:.4f}  val_R2={val_r2:.4f}")
                if val_r2 > best_val_r2:
                    best_val_r2 = val_r2
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out_final = model(X_tensor, adj).numpy()

    train_pred = out_final[train_mask.numpy()]
    test_pred = out_final[test_mask.numpy()]
    train_true = y_full[train_mask.numpy()]
    test_true = y_full[test_mask.numpy()]

    print("\n=== Model 4: GraphSAGE GNN (final, best checkpoint) ===")
    metrics_train = evaluate(train_true, train_pred, "GNN-train")
    metrics_test = evaluate(test_true, test_pred, "GNN-test")

    metrics_df = pd.DataFrame([metrics_train, metrics_test])
    metrics_df.to_csv(f"{RESULTS_DIR}\\gnn_metrics.csv", index=False)

    history_df = pd.DataFrame(history)
    history_df.to_csv(f"{RESULTS_DIR}\\gnn_training_history.csv", index=False)

    residuals_train = train_true - train_pred
    residuals_test = test_true - test_pred

    gnn_train_out = full_df[train_mask.numpy()][["x", "y", "timestamp"]].copy()
    gnn_train_out["gnn_pred"] = train_pred
    gnn_train_out["gnn_residual"] = residuals_train
    gnn_train_out.to_csv(f"{RESULTS_DIR}\\gnn_predictions_train.csv", index=False)

    gnn_test_out = full_df[test_mask.numpy()][["x", "y", "timestamp"]].copy()
    gnn_test_out["gnn_pred"] = test_pred
    gnn_test_out["gnn_residual"] = residuals_test
    gnn_test_out.to_csv(f"{RESULTS_DIR}\\gnn_predictions_test.csv", index=False)

    print("\nDONE. GNN results saved to", RESULTS_DIR)
