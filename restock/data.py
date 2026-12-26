"""Download FreshRetailNet-50K and turn it into a (product, day) demand panel.

Real shelves run empty, and sales on such a day understate what customers wanted. The dataset marks every
out-of-stock hour, so demand is recovered as  sales / share of a normal day's sales that falls in in-stock hours.
Products that were out of stock too often are dropped, because their demand would be mostly guesswork.

    python -m restock.data            # -> data/panel.npz  (downloads ~115 MB once)
"""
import os
import urllib.request

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data")
URL = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/{}.parquet"
COLS = ["store_id", "product_id", "third_category_id", "dt", "sale_amount", "stock_hour6_22_cnt",
        "discount", "holiday_flag", "activity_flag"]
DAYS = 97                                   # 28 Mar - 2 Jul 2024


def main():
    import pandas as pd
    import pyarrow.parquet as pq

    os.makedirs(DATA, exist_ok=True)
    parts, profile = [], None
    for split in ("train", "eval"):
        path = os.path.join(DATA, f"{split}.parquet")
        if not os.path.exists(path):
            print("downloading", split)
            urllib.request.urlretrieve(URL.format(split), path)
        # read in slices: the hourly columns do not fit in 8 GB of memory at once
        for b in pq.ParquetFile(path).iter_batches(100_000, columns=COLS + ["hours_sale", "hours_stock_status"]):
            n = b.num_rows
            sale = b.column("hours_sale").flatten().to_numpy().reshape(n, 24)
            empty = b.column("hours_stock_status").flatten().to_numpy().reshape(n, 24)
            if profile is None:             # how a normal day's sales spread over the hours
                ok = empty[:, 6:22].sum(1) == 0
                profile = sale[ok].sum(0) / sale[ok].sum()
            d = b.select(COLS).to_pandas()
            d["in_stock"] = ((empty == 0) * profile).sum(1)
            parts.append(d)
    d = pd.concat(parts)
    d["demand"] = d.sale_amount / d.in_stock.clip(lower=0.3)
    d["sid"] = d.groupby(["store_id", "product_id"]).ngroup()
    d = d.sort_values(["sid", "dt"])
    size = d.groupby("sid").size()
    d = d[d.sid.isin(size[size == DAYS].index)]
    n = d.sid.nunique()
    grid = lambda c: d[c].to_numpy(np.float32).reshape(n, DAYS)
    stock = grid("in_stock")
    keep = (stock.mean(1) > 0.85) & ((stock < 0.3).mean(1) < 0.05)
    first = lambda c: d[c].to_numpy().reshape(n, DAYS)[keep, 0]
    np.savez(os.path.join(DATA, "panel.npz"), demand=grid("demand")[keep], discount=grid("discount")[keep],
             holiday=grid("holiday_flag")[keep], activity=grid("activity_flag")[keep], store=first("store_id"),
             product=first("product_id"), cat=first("third_category_id"),
             dates=d.dt.to_numpy()[:DAYS].astype("U10"), dow=pd.to_datetime(d.dt.to_numpy()[:DAYS]).dayofweek.to_numpy())
    print(f"{n} products with full history, {keep.sum()} kept, {len(np.unique(first('store_id')))} stores")


if __name__ == "__main__":
    main()
