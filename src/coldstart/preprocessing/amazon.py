"""
Amazon Reviews 2023 (McAuley Lab) loading for a single product category,
normalized into the project's canonical interaction schema.

CONFIRMED BUG, ALREADY WORKED AROUND (2026-09-22): as of `datasets`
5.0.1, script-based loading is removed outright, so
trust_remote_code=True silently fails with "trust_remote_code is not
supported anymore" even though the repo's own quick-start snippet uses
it. requirements.txt pins `datasets<4.0` to route around this -- this
file's load call itself does NOT need to change, only the installed
library version matters. If it still fails after installing the pinned
version: the McAuley-Lab repo is mid-migration to native Parquet
(some raw_meta_* categories already converted; raw_review_* categories
may not be yet). Fallback plan B if so: browse
https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/main
for a folder named raw_review_<category> containing .parquet files
directly, and load those with
`pd.read_parquet(hf_hub_download(repo_id=..., filename=..., repo_type="dataset"))`
instead of `load_dataset(...)` -- same downstream schema either way.

Confirmed schema as of the dataset's current README (checked
2026-09-22): fields are rating, title, text, images, asin,
parent_asin, user_id, timestamp (Unix MILLISECONDS), helpful_vote,
verified_purchase. We use parent_asin as item_id (it's the
product-level ID; asin is the variant-level ID and would fragment a
single product across colors/sizes).
"""

from __future__ import annotations

import pandas as pd


def load_amazon_category(category: str = "Video_Games") -> pd.DataFrame:
    from datasets import load_dataset  # imported lazily; only needed here

    config_name = f"raw_review_{category}"
    ds = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023", config_name, trust_remote_code=True
    )
    df = ds["full"].to_pandas()
    df = df.rename(columns={"parent_asin": "item_id"})
    # Amazon timestamps are Unix MILLISECONDS -- convert to seconds so
    # both datasets share a timestamp unit throughout the pipeline.
    df["timestamp"] = (df["timestamp"] // 1000).astype("int64")
    return df[["user_id", "item_id", "timestamp", "rating"]]
