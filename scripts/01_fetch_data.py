"""
Fetch Decentraland parcel characteristics and LAND sale transaction history
directly from Decentraland's official public APIs (no auth required).

Sources:
  - https://api.decentraland.org/v2/tiles          (all parcel characteristics)
  - https://marketplace-api.decentraland.org/v1/sales (LAND sale transactions)
"""
import json
import time
import requests

RAW_DIR = r"D:\STUDY\RESEARCH WORKS\IIMB BAICONF\data\raw"
LAND_CONTRACT = "0xf87e31492faf9a91b02ee0deaad50d51d56d5d4d"

TILES_URL = "https://api.decentraland.org/v2/tiles"
SALES_URL = "https://marketplace-api.decentraland.org/v1/sales"


def fetch_tiles():
    print("Fetching all parcel tiles (characteristics)...")
    resp = requests.get(TILES_URL, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    tiles = data["data"]
    print(f"  -> {len(tiles)} parcels retrieved")
    with open(f"{RAW_DIR}\\tiles_raw.json", "w", encoding="utf-8") as f:
        json.dump(tiles, f)
    return tiles


def fetch_all_sales():
    print("Fetching all LAND sale transactions (paginated)...")
    all_sales = []
    skip = 0
    page_size = 1000
    total = None
    page_num = 0
    while True:
        url = f"{SALES_URL}?contractAddress={LAND_CONTRACT}&first={page_size}&skip={skip}"
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload["data"]
        if total is None:
            total = payload.get("total", 0)
            print(f"  total sales reported: {total}")
        if not batch:
            break
        all_sales.extend(batch)
        page_num += 1
        print(f"  page {page_num}: skip={skip}, got {len(batch)}, cumulative={len(all_sales)}")
        skip += page_size
        if len(batch) < page_size:
            break
        time.sleep(0.3)  # be polite to the API
        if skip > total + page_size and total:
            break
    print(f"  -> {len(all_sales)} total sale records retrieved")
    with open(f"{RAW_DIR}\\sales_raw.json", "w", encoding="utf-8") as f:
        json.dump(all_sales, f)
    return all_sales


if __name__ == "__main__":
    tiles = fetch_tiles()
    sales = fetch_all_sales()
    print("\nDONE.")
    print(f"Tiles: {len(tiles)}")
    print(f"Sales: {len(sales)}")
