"""
One-time patch for the pd.cut NaN-bucketing bug: re-applies the FIXED
assign_coldness_buckets() to already-processed calib.parquet /
test.parquet, overwriting only the two bucket columns. Does NOT touch
train.parquet, does NOT redownload or re-derive coldness values (those
were always correct -- only the final quantile-bucketing step had the
bug), and does NOT require retraining the model (it never used
calib/test bucket columns).

Run once per dataset, after updating src/coldstart/splits.py to the
fixed version:

    python scripts/patch_bucket_nan_bug.py --data-dir data/processed/movielens
    python scripts/patch_bucket_nan_bug.py --data-dir data/processed/amazon_video_games

Then re-run report_bucket_counts.py to confirm the fix (bucket counts
should now sum exactly to n, with no missing rows).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.splits import assign_coldness_buckets  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--n-buckets", type=int, default=3)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    calib_df = pd.read_parquet(data_dir / "calib.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    n_test_before = len(test_df)

    calib_df, test_df, user_edges = assign_coldness_buckets(
        calib_df, test_df, "user_coldness",
        n_buckets=args.n_buckets, bucket_col="user_coldness_bucket",
    )
    calib_df, test_df, item_edges = assign_coldness_buckets(
        calib_df, test_df, "item_coldness",
        n_buckets=args.n_buckets, bucket_col="item_coldness_bucket",
    )

    assert len(test_df) == n_test_before, "row count changed -- something is wrong, aborting without saving"
    assert not calib_df["user_coldness_bucket"].isna().any()
    assert not test_df["user_coldness_bucket"].isna().any()
    assert not calib_df["item_coldness_bucket"].isna().any()
    assert not test_df["item_coldness_bucket"].isna().any()

    calib_df.to_parquet(data_dir / "calib.parquet")
    test_df.to_parquet(data_dir / "test.parquet")

    print(f"Patched {data_dir}/calib.parquet and test.parquet -- no NaN buckets remain.")
    print(f"user_coldness edges (from calib): {user_edges}")
    print(f"item_coldness edges (from calib): {item_edges}")
    print("\ntest user_coldness_bucket counts:")
    print(test_df["user_coldness_bucket"].value_counts())
    print(f"  sum: {test_df['user_coldness_bucket'].value_counts().sum():,}  (should equal n_test = {n_test_before:,})")
    print("\ntest item_coldness_bucket counts:")
    print(test_df["item_coldness_bucket"].value_counts())
    print(f"  sum: {test_df['item_coldness_bucket'].value_counts().sum():,}  (should equal n_test = {n_test_before:,})")


if __name__ == "__main__":
    main()
    