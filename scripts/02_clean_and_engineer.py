"""
Clean raw Decentraland data and engineer features for hedonic pricing models.

Steps:
  1. Parse tiles (parcel characteristics: x, y, type, estate, district)
  2. Parse sales (tokenId, price, timestamp, buyer, seller)
  3. Join sales -> parcel characteristics via tokenId
  4. Remove wash trades / self-transfers / duplicate listings
  5. Engineer spatial + economic features
  6. Time-based train/test split
"""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RAW_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\data\raw"
PROC_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\data\processed"

GENESIS_PLAZA = (0, 0)  # the most famous / central landmark in Decentraland


def load_tiles():
    with open(f"{RAW_DIR}\\tiles_raw.json", encoding="utf-8") as f:
        tiles = json.load(f)
    rows = []
    for key, t in tiles.items():
        nft_id = t.get("nftId", "")
        token_id = None
        if nft_id and nft_id.startswith("parcel-"):
            parts = nft_id.rsplit("-", 1)
            if len(parts) == 2:
                token_id = parts[1]
        rows.append({
            "x": t["x"],
            "y": t["y"],
            "tile_type": t.get("type"),
            "name": t.get("name"),
            "estate_id": t.get("estateId"),
            "owner": t.get("owner"),
            "token_id": token_id,
        })
    df = pd.DataFrame(rows)
    return df


def load_mana_usd_rates():
    fx = pd.read_csv(f"{RAW_DIR}\\mana_usd_history.csv", parse_dates=["Date"])
    fx = fx[["Date", "Close"]].rename(columns={"Date": "date", "Close": "mana_usd_rate"})
    fx["date"] = fx["date"].dt.tz_localize(None).dt.normalize()
    return fx


def load_sales():
    with open(f"{RAW_DIR}\\sales_raw.json", encoding="utf-8") as f:
        sales = json.load(f)
    df = pd.DataFrame(sales)
    df["price_tokens"] = df["price"].astype(float) / 1e18
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

    # Convert MANA-denominated sale price to USD using that day's MANA/USD close.
    # This removes the confound of the token's own ~95% price-cycle swing
    # (2018-2025) from the land-value target, so the dependent variable
    # reflects the market's USD valuation of the parcel rather than a mix of
    # land value and MANA's own exchange-rate history.
    fx = load_mana_usd_rates()
    df["date"] = df["timestamp"].dt.normalize()
    before = len(df)
    df = df.merge(fx, on="date", how="left")
    missing_fx = df["mana_usd_rate"].isna().sum()
    if missing_fx:
        df["mana_usd_rate"] = df["mana_usd_rate"].ffill().bfill()
        print(f"  {missing_fx} sales had no exact FX date match (weekend/gap) - forward/back-filled from nearest trading day")
    df["price_usd"] = df["price_tokens"] * df["mana_usd_rate"]
    assert len(df) == before
    return df


def remove_wash_trades(df):
    before = len(df)
    df = df[df["buyer"] != df["seller"]].copy()
    print(f"  removed {before - len(df)} same-buyer-seller (wash) trades")

    df = df.sort_values(["buyer", "seller", "timestamp"])
    df["prev_ts_same_pair"] = df.groupby(["buyer", "seller"])["timestamp"].shift(1)
    gap = (df["timestamp"] - df["prev_ts_same_pair"]).dt.total_seconds()
    suspicious = gap.notna() & (gap < 3600)
    print(f"  flagging {suspicious.sum()} rapid repeat trades between same pair (<1hr) as potential wash trades")
    df = df[~suspicious].drop(columns=["prev_ts_same_pair"])
    return df


def remove_price_outliers(df):
    before = len(df)
    log_price = np.log1p(df["price_usd"])
    mean, std = log_price.mean(), log_price.std()
    z = (log_price - mean) / std
    df = df[z.abs() <= 4].copy()
    print(f"  removed {before - len(df)} extreme price outliers (|z| > 4 on log USD price)")
    return df


def engineer_features(sales, tiles):
    tiles_valid = tiles.dropna(subset=["token_id"]).copy()
    tiles_valid["token_id"] = tiles_valid["token_id"].astype(str)
    sales["tokenId"] = sales["tokenId"].astype(str)

    merged = sales.merge(
        tiles_valid[["token_id", "x", "y", "tile_type", "estate_id", "name"]],
        left_on="tokenId", right_on="token_id", how="inner"
    )
    print(f"  matched {len(merged)}/{len(sales)} sales to parcel coordinates")

    merged["x"] = merged["x"].astype(int)
    merged["y"] = merged["y"].astype(int)

    # --- distance to Genesis Plaza (the central landmark) ---
    merged["dist_to_center"] = np.sqrt(
        (merged["x"] - GENESIS_PLAZA[0]) ** 2 + (merged["y"] - GENESIS_PLAZA[1]) ** 2
    )

    # --- distance to nearest plaza tile ---
    plaza_tiles = tiles[tiles["tile_type"] == "plaza"][["x", "y"]].astype(int).values
    road_tiles = tiles[tiles["tile_type"] == "road"][["x", "y"]].astype(int).values

    if len(plaza_tiles) > 0:
        plaza_kdtree = cKDTree(plaza_tiles)
        dist_plaza, _ = plaza_kdtree.query(merged[["x", "y"]].values, k=1)
        merged["dist_to_plaza"] = dist_plaza
    else:
        merged["dist_to_plaza"] = np.nan

    if len(road_tiles) > 0:
        road_kdtree = cKDTree(road_tiles)
        dist_road, _ = road_kdtree.query(merged[["x", "y"]].values, k=1)
        merged["dist_to_road"] = dist_road
    else:
        merged["dist_to_road"] = np.nan

    # --- estate membership + estate size ---
    merged["is_estate"] = merged["estate_id"].notna().astype(int)
    estate_sizes = tiles.groupby("estate_id").size().rename("estate_size")
    merged = merged.merge(estate_sizes, left_on="estate_id", right_index=True, how="left")
    merged["estate_size"] = merged["estate_size"].fillna(1)

    # --- district type (owned / unowned / plaza / road / district) ---
    merged["district_type"] = merged["tile_type"].fillna("unowned")

    # --- historical sale count per parcel (no future leakage: expanding count) ---
    merged = merged.sort_values("timestamp").reset_index(drop=True)
    merged["hist_sale_count"] = merged.groupby("tokenId").cumcount()

    # --- log price target: USD-denominated (primary) ---
    # Converting to USD at the historical daily MANA/USD rate removes most of
    # the token's own ~95% price-cycle swing from the dependent variable, so
    # the target reflects the market's USD valuation of the parcel rather than
    # a mix of land value and MANA's own exchange-rate history. MANA-denominated
    # log price is retained as a secondary/robustness target.
    merged["log_price"] = np.log1p(merged["price_usd"])
    merged["log_price_mana"] = np.log1p(merged["price_tokens"])

    # --- sale year (descriptive only) + piecewise-linear ("hinge") time trend
    #     control. Even after USD conversion, USD-denominated land prices trace
    #     a genuine boom-bust cycle (monthly medians rise from ~$500-1,000 in
    #     2018-2020 to a ~$16,000 peak around Nov 2021-Feb 2022, then decline to
    #     ~$100-200 by 2026) - this is Decentraland's own adoption/hype cycle,
    #     not simply MANA's token-price swing, and it is not monotonic, so a
    #     single linear trend underfits the hump. A hinge basis (two linear
    #     segments joined at the empirical peak) fits the boom-then-bust shape
    #     while still extrapolating LINEARLY past either end (unlike a
    #     quadratic, which curves back upward once far enough past the peak -
    #     an economically nonsensical prediction that a hinge avoids). The knot
    #     is placed at the observed peak month (Dec 2021), fixed BEFORE looking
    #     at the test period, using only descriptive monthly medians. ---
    merged["sale_year"] = merged["timestamp"].dt.year
    t0 = merged["timestamp"].min()
    merged["time_trend"] = (merged["timestamp"] - t0).dt.days / 365.25

    knot_date = pd.Timestamp("2021-12-01")
    knot_trend = (knot_date - t0).days / 365.25
    merged["trend_pre_peak"] = np.minimum(merged["time_trend"], knot_trend)
    merged["trend_post_peak"] = np.maximum(0.0, merged["time_trend"] - knot_trend)

    return merged


def time_based_split(df, cutoff_date=None, test_frac=0.2):
    """
    Time-based split. If cutoff_date is given, use it directly; otherwise fall
    back to a fixed test_frac by row count.

    Cutoff choice matters here beyond the usual no-leakage concern: USD land
    prices trace a boom (2018-2021) then bust (2022-2026) cycle peaking around
    Nov 2021-Feb 2022. A cutoff placed AT the peak (e.g. a naive 80/20 split by
    row count lands around March 2022) gives the model almost no post-peak
    training data to learn the decline from, so any trend term is fit almost
    entirely on the rising phase and extrapolates in the wrong direction once
    evaluated on the (declining) test period - not a leakage problem, but a
    "the model was never shown the regime change" problem. Extending the
    training window through the end of 2022 - which includes the full boom
    AND the first year of the bust - lets a trend term be estimated from data
    that actually contains a reversal, while test (2023-2026) remains strictly
    future and untouched.
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    if cutoff_date is None:
        cutoff_idx = int(len(df) * (1 - test_frac))
        cutoff_date = df.iloc[cutoff_idx]["timestamp"]
    else:
        cutoff_date = pd.Timestamp(cutoff_date)
    train = df[df["timestamp"] < cutoff_date].copy()
    test = df[df["timestamp"] >= cutoff_date].copy()
    print(f"  time split cutoff: {cutoff_date}")
    print(f"  train: {len(train)} ({train['timestamp'].min()} to {train['timestamp'].max()})")
    print(f"  test:  {len(test)} ({test['timestamp'].min()} to {test['timestamp'].max()})")
    return train, test


if __name__ == "__main__":
    print("Loading tiles...")
    tiles = load_tiles()
    print(f"  {len(tiles)} parcels loaded, {tiles['token_id'].notna().sum()} with token IDs")

    print("Loading sales...")
    sales = load_sales()
    print(f"  {len(sales)} raw sale records loaded")

    print("Cleaning sales (wash trades)...")
    sales = remove_wash_trades(sales)

    print("Removing price outliers...")
    sales = remove_price_outliers(sales)

    print("Engineering features...")
    df = engineer_features(sales, tiles)

    print("Splitting by time...")
    train, test = time_based_split(df, cutoff_date="2023-01-01")

    df.to_csv(f"{PROC_DIR}\\full_dataset.csv", index=False)
    train.to_csv(f"{PROC_DIR}\\train.csv", index=False)
    test.to_csv(f"{PROC_DIR}\\test.csv", index=False)
    tiles.to_csv(f"{PROC_DIR}\\tiles_clean.csv", index=False)

    print("\nDONE.")
    print(f"Full dataset: {len(df)} rows, {df.shape[1]} columns")
    print(df[["x", "y", "price_tokens", "log_price", "dist_to_center", "dist_to_plaza",
              "dist_to_road", "is_estate", "estate_size", "district_type",
              "hist_sale_count", "timestamp"]].describe(include="all").to_string())
