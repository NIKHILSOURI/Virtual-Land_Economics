"""
Build a k-nearest-neighbor spatial adjacency graph over parcels that appear
in the sales dataset. This graph is the backbone for:
  - the Spatial Autoregressive (SAR) model's spatial weights matrix
  - the Graph Neural Network's message-passing edges
  - Moran's I spatial autocorrelation tests
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import json

PROC_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\data\processed"
K_NEIGHBORS = 8


def build_knn_graph(coords, k=K_NEIGHBORS):
    tree = cKDTree(coords)
    dist, idx = tree.query(coords, k=k + 1)  # +1 because point itself is included
    edges = []
    weights = []
    for i in range(len(coords)):
        for j_pos in range(1, k + 1):  # skip self (index 0)
            j = idx[i, j_pos]
            d = dist[i, j_pos]
            edges.append((i, int(j)))
            weights.append(d)
    return edges, weights


if __name__ == "__main__":
    df = pd.read_csv(f"{PROC_DIR}\\full_dataset.csv")
    df = df.reset_index(drop=True)
    df["node_id"] = df.index

    coords = df[["x", "y"]].values.astype(float)
    print(f"Building k={K_NEIGHBORS} nearest-neighbor graph over {len(coords)} parcel-sale nodes...")

    edges, weights = build_knn_graph(coords, k=K_NEIGHBORS)
    print(f"  built {len(edges)} directed edges")

    edge_df = pd.DataFrame(edges, columns=["source", "target"])
    edge_df["weight"] = weights
    edge_df["inv_weight"] = 1.0 / (edge_df["weight"] + 1e-6)

    edge_df.to_csv(f"{PROC_DIR}\\knn_edges.csv", index=False)
    df.to_csv(f"{PROC_DIR}\\full_dataset_indexed.csv", index=False)

    # also rebuild for train/test node re-indexing consistency
    train = pd.read_csv(f"{PROC_DIR}\\train.csv")
    test = pd.read_csv(f"{PROC_DIR}\\test.csv")

    # match train/test rows back to node_id via tokenId+timestamp (unique key)
    key_cols = ["tokenId", "timestamp"]
    lookup = df.set_index(key_cols)["node_id"]

    train = train.merge(df[key_cols + ["node_id"]], on=key_cols, how="left")
    test = test.merge(df[key_cols + ["node_id"]], on=key_cols, how="left")

    train.to_csv(f"{PROC_DIR}\\train_indexed.csv", index=False)
    test.to_csv(f"{PROC_DIR}\\test_indexed.csv", index=False)

    print(f"  train nodes matched: {train['node_id'].notna().sum()}/{len(train)}")
    print(f"  test nodes matched: {test['node_id'].notna().sum()}/{len(test)}")
    print("\nDONE.")
