"""
Consolidated evaluation of every method (M1-M5, paper Section 3.5) on
ONE checkpoint, producing the numbers that go into the paper:

  - coverage, marginal and per bucket, for real-item and UNK labels
    (same definitions as the per-method scripts; M1/M2/M3 should
    reproduce those runs exactly on the seed-0 checkpoints)
  - EXACT set sizes: every candidate item compared against its OWN
    threshold at the prediction time (see coldstart.set_size -- the
    earlier per-method scripts applied the true label's threshold to
    all candidates, which was wrong for label-conditional methods)
  - the half-life tau for M4/M5 chosen WITHOUT test data: calibrate on
    the first 80% of the calibration window, pick tau on the last 20%,
    recalibrate on the full window, evaluate on test once
  - the full tau sweep on test, reported only as sensitivity analysis

Sanity checks built in (all printed and saved in the JSON):
  - bucket labels recomputed from raw coldness must equal the stored
    labels exactly (else the script aborts)
  - label_inclusion_agreement: on sampled rows, "the true item is in
    the actual per-candidate set" must agree with the coverage
    indicator (expect >= 0.999; tiny gaps come from float32 vs float64
    score summation and same-timestamp tie-breaking in coldness counts)

Run once per checkpoint:

    python scripts/evaluate_all.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens \
        --out results/movielens/all_methods_seed0.json --device auto
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.conformal import (  # noqa: E402
    _masked_softmax,
    batched_nonconformity_scores,
    calibrate_threshold,
)
from coldstart.model.eval_data import build_calib_and_test_instances  # noqa: E402
from coldstart.model.sasrec import PAD_ID, SASRec, UNK_ID  # noqa: E402
from coldstart.mondrian import mondrian_calibrate  # noqa: E402
from coldstart.mondrian_recency import mondrian_recency_weighted_calibrate  # noqa: E402
from coldstart.recency_weighted import (  # noqa: E402
    effective_sample_size,
    recency_weighted_calibrate,
    recency_weights,
)
from coldstart.set_size import (  # noqa: E402
    aps_scores_all_candidates,
    bin_index_left_closed,
    bucket_index_right_closed,
    coldness_snapshots,
    scores_in_item_order,
    set_sizes,
)
from coldstart.weighted_conformal import (  # noqa: E402
    estimate_density_ratio_bins,
    weighted_calibrate_by_bin,
)

ITEM_BUCKETS = ["cold", "medium", "warm"]
USER_BUCKETS = ["zero_shot", "cold", "medium", "warm"]


def pick_device(requested: str) -> torch.device:
    if requested == "auto":
        if not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU.")
            return torch.device("cpu")
        n = torch.cuda.device_count()
        chosen = "cuda:1" if n > 1 else "cuda:0"
        print(f"Auto-selected device {chosen} ({n} GPU(s) visible).")
        return torch.device(chosen)
    return torch.device(requested)


# ---------------------------------------------------------------- buckets

def calib_edges(calib_coldness: np.ndarray, n_buckets: int = 3) -> np.ndarray:
    """Exactly the edge rule of coldstart.splits.assign_coldness_buckets."""
    nz = calib_coldness[calib_coldness > 0]
    edges = np.quantile(nz, np.linspace(0, 1, n_buckets + 1))
    edges[0] = 0
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) != n_buckets + 1:
        raise ValueError(f"degenerate coldness edges: {edges}")
    return edges


def labels_from_raw(coldness: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges[1:-1], coldness, side="left")
    labels = np.array(ITEM_BUCKETS, dtype=object)[idx]
    labels[coldness == 0] = "zero_shot"
    return labels


def check_stored_labels(name: str, raw: np.ndarray, stored: np.ndarray, edges: np.ndarray) -> None:
    recomputed = labels_from_raw(raw, edges)
    n_bad = int((recomputed != stored).sum())
    if n_bad:
        raise ValueError(f"{name}: {n_bad} stored bucket labels disagree with raw coldness + calib edges")


# ---------------------------------------------------------------- metrics

def _by_bucket(covered: np.ndarray, buckets: np.ndarray, names: list) -> dict:
    out = {}
    for b in names:
        m = buckets == b
        if m.any():
            out[b] = {"n": int(m.sum()), "coverage": float(covered[m].mean())}
    return out


def coverage_report(covered, real_mask, unk_mask, user_b, item_b, alpha) -> dict:
    by_item = _by_bucket(covered[real_mask], item_b[real_mask], ITEM_BUCKETS)
    worst = min(v["coverage"] for v in by_item.values())
    return {
        "marginal_all_labels": float(covered.mean()),
        "real": {
            "n": int(real_mask.sum()),
            "marginal": float(covered[real_mask].mean()),
            "by_item_bucket": by_item,
            "by_user_bucket": _by_bucket(covered[real_mask], user_b[real_mask], USER_BUCKETS),
            "worst_item_bucket_gap": (1 - alpha) - worst,
        },
        "unk": {
            "n": int(unk_mask.sum()),
            "marginal": float(covered[unk_mask].mean()) if unk_mask.any() else None,
        },
    }


def label_thresholds(spec: dict, user_b, item_b, bin_idx, unk_mask) -> np.ndarray:
    """Threshold of each instance's TRUE label under a method spec."""
    kind, q = spec["kind"], spec["q_real"]
    if kind == "scalar":
        thr = np.full(len(unk_mask), q, dtype=np.float64)
    elif kind == "user_bucket":
        thr = pd.Series(user_b).map(q).to_numpy(dtype=np.float64, copy=True)
    elif kind == "item_bucket":
        thr = pd.Series(item_b).map(q).to_numpy(dtype=np.float64, copy=True)
    elif kind == "item_bin":
        thr = np.array(q, dtype=np.float64)[bin_idx].copy()
    else:
        raise ValueError(kind)
    thr[unk_mask] = spec["q_unk"]
    if np.isnan(thr).any():
        raise ValueError(f"missing thresholds for {spec['name']}")
    return thr


def candidate_thresholds(spec, counts_f, row_user_b, vocab_size, device, item_inner, bin_inner, n_bins):
    """(B, V) threshold of EVERY candidate for a chunk of instances."""
    b = counts_f.shape[0]
    kind, q = spec["kind"], spec["q_real"]
    if kind == "scalar":
        thr = torch.full((b, vocab_size), float(q), dtype=torch.float64, device=device)
    elif kind == "user_bucket":
        per_row = torch.tensor([q[u] for u in row_user_b], dtype=torch.float64, device=device)
        thr = per_row.unsqueeze(1).expand(b, vocab_size).clone()
    elif kind == "item_bucket":
        q_arr = torch.tensor([q[name] for name in ITEM_BUCKETS], dtype=torch.float64, device=device)
        thr = q_arr[bucket_index_right_closed(counts_f, item_inner)]
    elif kind == "item_bin":
        q_arr = torch.tensor(np.asarray(q, dtype=np.float64), device=device)
        thr = q_arr[bin_index_left_closed(counts_f, bin_inner, n_bins)]
    else:
        raise ValueError(kind)
    thr[:, UNK_ID] = spec["q_unk"]
    thr[:, PAD_ID] = float("-inf")
    return thr


# ---------------------------------------------------------------- tau selection

def select_tau(scores, item_b, ts, real_mask, tau_grid, alpha) -> dict:
    """Calibrate on the first 80% of the calibration window (by time),
    score each tau on the last 20% by the largest |bucket coverage - (1-alpha)|
    over real-label item buckets. Ties go to the LARGER tau (milder weighting)."""
    cut = np.quantile(ts, 0.8)
    fit = real_mask & (ts < cut)
    val = real_mask & (ts >= cut)
    target = 1 - alpha

    def dev_of(covered_val):
        by = _by_bucket(covered_val, item_b[val], ITEM_BUCKETS)
        return max(abs(v["coverage"] - target) for v in by.values()), by

    report = {"cutoff_timestamp": float(cut), "n_fit": int(fit.sum()), "n_val": int(val.sum())}

    q2 = {k: v["q_hat"] for k, v in mondrian_calibrate(scores[fit], item_b[fit], alpha).items()}
    report["reference_M2_item"] = dict(zip(("max_abs_dev", "by_item_bucket"),
                                           dev_of(scores[val] <= pd.Series(item_b[val]).map(q2).to_numpy())))

    for method in ("M4", "M5"):
        rows = {}
        for tau in tau_grid:
            if method == "M4":
                q = recency_weighted_calibrate(scores[fit], recency_weights(ts[fit], tau), alpha)
                covered_val = scores[val] <= q
            else:
                qb = mondrian_recency_weighted_calibrate(scores[fit], item_b[fit], ts[fit], tau, alpha)
                qmap = {k: v["q_hat"] for k, v in qb.items()}
                covered_val = scores[val] <= pd.Series(item_b[val]).map(qmap).to_numpy()
            dev, by = dev_of(covered_val)
            rows[str(tau)] = {"max_abs_dev": dev, "by_item_bucket": by}
        best = min(sorted(tau_grid, reverse=True), key=lambda t: rows[str(t)]["max_abs_dev"])
        report[method] = {"per_tau": rows, "selected_tau": best}
    return report


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--tau-grid", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2, 0.4])
    parser.add_argument("--m3-bins", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-batch-size", type=int, default=512)
    parser.add_argument("--set-size-sample", type=int, default=50_000)
    parser.add_argument("--set-size-batch-size", type=int, default=256)
    parser.add_argument("--sample-seed", type=int, default=0,
                        help="keep fixed across checkpoints so every seed is sized on the same instances")
    args = parser.parse_args()

    t_start = time.time()
    device = pick_device(args.device)
    alpha = args.alpha
    data_dir, ckpt_dir = Path(args.data_dir), Path(args.checkpoint_dir)

    print("Loading data and checkpoint...")
    train_df = pd.read_parquet(data_dir / "train.parquet")
    calib_df = pd.read_parquet(data_dir / "calib.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    with open(ckpt_dir / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    with open(ckpt_dir / "config.json") as f:
        cfg = json.load(f)
    V = cfg["num_items"]
    model = SASRec(num_items=V, maxlen=cfg["maxlen"], d_model=cfg["d_model"], num_blocks=cfg["num_blocks"],
                   num_heads=cfg["num_heads"], dropout=cfg["dropout"]).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location=device))
    model.eval()
    print(f"  checkpoint seed={cfg.get('seed')}  vocab={V:,}")

    print("Building calib/test instances...")
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, vocab, maxlen=cfg["maxlen"])
    print(f"  calib={len(calib):,}  test={len(test):,}")

    item_edges = calib_edges(calib.item_coldness)
    user_edges = calib_edges(calib.user_coldness)
    for name, inst in (("calib", calib), ("test", test)):
        check_stored_labels(f"{name} item", inst.item_coldness, inst.item_coldness_bucket, item_edges)
        check_stored_labels(f"{name} user", inst.user_coldness, inst.user_coldness_bucket, user_edges)
    print(f"  bucket labels verified; item edges {item_edges[1:-1]}, user edges {user_edges[1:-1]}")

    print("Scoring calibration and test sets...")
    cs = batched_nonconformity_scores(model, calib.hist_matrix, calib.target_idx, device, args.score_batch_size)
    ts_ = batched_nonconformity_scores(model, test.hist_matrix, test.target_idx, device, args.score_batch_size)

    c_unk = calib.target_idx.numpy() == UNK_ID
    c_real = ~c_unk
    t_unk = test.target_idx.numpy() == UNK_ID
    t_real = ~t_unk
    c_ib, c_ub = calib.item_coldness_bucket, calib.user_coldness_bucket
    t_ib, t_ub = test.item_coldness_bucket, test.user_coldness_bucket

    print("Selecting tau on the calibration-window validation slice...")
    tau_report = select_tau(cs[c_real], c_ib[c_real], calib.timestamp[c_real].astype(np.float64),
                            np.ones(int(c_real.sum()), dtype=bool), args.tau_grid, alpha)
    tau4, tau5 = tau_report["M4"]["selected_tau"], tau_report["M5"]["selected_tau"]
    print(f"  selected tau: M4={tau4}  M5={tau5}")

    print("Calibrating all methods on the full calibration window...")
    q_unk = calibrate_threshold(cs[c_unk], alpha)
    specs = []
    specs.append({"name": "M1_standard", "kind": "scalar", "q_real": calibrate_threshold(cs, alpha)})
    specs[-1]["q_unk"] = specs[-1]["q_real"]  # M1 pools UNK with everything else
    specs.append({"name": "M2_mondrian_user", "kind": "user_bucket", "q_unk": q_unk,
                  "q_real": {k: v["q_hat"] for k, v in mondrian_calibrate(cs[c_real], c_ub[c_real], alpha).items()}})
    specs.append({"name": "M2_mondrian_item", "kind": "item_bucket", "q_unk": q_unk,
                  "q_real": {k: v["q_hat"] for k, v in mondrian_calibrate(cs[c_real], c_ib[c_real], alpha).items()}})

    bins = estimate_density_ratio_bins(calib.item_coldness[c_real], test.item_coldness[t_real], n_bins=args.m3_bins)
    n_bins = len(bins.clipped_ratio_per_bin)
    q_bins = weighted_calibrate_by_bin(cs[c_real], bins.clipped_ratio_per_bin[bins.calib_bin_idx],
                                       n_test_bins=n_bins, ratio_per_bin=bins.clipped_ratio_per_bin, alpha=alpha)
    specs.append({"name": "M3_shift_weighted_oracle", "kind": "item_bin", "q_real": q_bins, "q_unk": q_unk})
    t_bin = np.clip(np.digitize(test.item_coldness, bins.bin_edges[1:-1]), 0, n_bins - 1)

    c_ts = calib.timestamp.astype(np.float64)
    ess = {}
    for tau in args.tau_grid:
        w = recency_weights(c_ts[c_real], tau)
        ess[f"M4_tau{tau}"] = effective_sample_size(w)
        specs.append({"name": f"M4_recency_tau{tau}", "kind": "scalar", "q_unk": q_unk,
                      "q_real": recency_weighted_calibrate(cs[c_real], w, alpha)})
        qb = mondrian_recency_weighted_calibrate(cs[c_real], c_ib[c_real], c_ts[c_real], tau, alpha)
        ess[f"M5_tau{tau}"] = {k: v["effective_sample_size"] for k, v in qb.items()}
        specs.append({"name": f"M5_mondrian_recency_tau{tau}", "kind": "item_bucket", "q_unk": q_unk,
                      "q_real": {k: v["q_hat"] for k, v in qb.items()}})

    print("Coverage on test...")
    covered = {}
    results = {}
    for spec in specs:
        thr = label_thresholds(spec, t_ub, t_ib, t_bin, t_unk)
        covered[spec["name"]] = ts_ <= thr
        results[spec["name"]] = {"coverage": coverage_report(covered[spec["name"]], t_real, t_unk, t_ub, t_ib, alpha)}

    print("Exact per-candidate set sizes on a fixed test sample...")
    t0 = time.time()
    rng = np.random.default_rng(args.sample_seed)
    sample = rng.choice(len(test), size=min(args.set_size_sample, len(test)), replace=False)

    all_df = pd.concat([train_df[["item_id", "timestamp"]], calib_df[["item_id", "timestamp"]],
                        test_df[["item_id", "timestamp"]]], ignore_index=True)
    lookup = pd.Index(list(vocab.item_to_idx.keys()))
    pos = lookup.get_indexer(all_df["item_id"].to_numpy())
    vidx = np.where(pos >= 0, np.asarray(list(vocab.item_to_idx.values()))[np.maximum(pos, 0)], UNK_ID)
    ev_order = np.argsort(all_df["timestamp"].to_numpy(), kind="mergesort")
    ev_ts = all_df["timestamp"].to_numpy()[ev_order]
    ev_item = vidx[ev_order].astype(np.int64)

    item_inner = torch.tensor(item_edges[1:-1], dtype=torch.float64, device=device)
    bin_inner = torch.tensor(bins.bin_edges[1:-1], dtype=torch.float64, device=device)
    sizes = {s["name"]: np.empty(len(sample), dtype=np.int64) for s in specs}
    agree = {s["name"]: 0 for s in specs}

    with torch.no_grad():
        for positions, counts in coldness_snapshots(ev_ts, ev_item, test.timestamp[sample], V,
                                                    chunk_size=args.set_size_batch_size):
            rows = sample[positions]
            hist = test.hist_matrix[rows].to(device)
            probs = _masked_softmax(model.score_all_items(hist))
            s_sorted, order = aps_scores_all_candidates(probs)
            s_item = scores_in_item_order(s_sorted, order)
            true_idx = test.target_idx[rows].to(device).unsqueeze(1)
            counts_f = torch.from_numpy(counts).to(device).double()
            row_user_b = t_ub[rows]
            for spec in specs:
                thr = candidate_thresholds(spec, counts_f, row_user_b, V, device, item_inner, bin_inner, n_bins)
                sizes[spec["name"]][positions] = set_sizes(s_sorted, order, thr).cpu().numpy()
                in_set = (s_item.gather(1, true_idx) <= thr.gather(1, true_idx)).squeeze(1).cpu().numpy()
                agree[spec["name"]] += int((in_set == covered[spec["name"]][rows]).sum())
    print(f"  sized {len(sample):,} instances x {V:,} candidates x {len(specs)} methods ({time.time() - t0:.1f}s)")

    s_ub = t_ub[sample]
    for spec in specs:
        z = sizes[spec["name"]]
        results[spec["name"]]["set_size"] = {
            "mean": float(z.mean()), "median": float(np.median(z)), "p90": float(np.percentile(z, 90)),
            "by_user_bucket": {b: float(z[s_ub == b].mean()) for b in USER_BUCKETS if (s_ub == b).any()},
        }
        results[spec["name"]]["label_inclusion_agreement"] = agree[spec["name"]] / len(sample)
        q = spec["q_real"]
        results[spec["name"]]["thresholds"] = {
            "real": (list(map(float, q)) if isinstance(q, np.ndarray) else q),
            "unk": spec["q_unk"],
        }

    headline = {
        "M1_standard": "M1_standard",
        "M2_mondrian_user": "M2_mondrian_user",
        "M2_mondrian_item": "M2_mondrian_item",
        "M3_shift_weighted_oracle": "M3_shift_weighted_oracle",
        "M4_recency_selected": f"M4_recency_tau{tau4}",
        "M5_mondrian_recency_selected": f"M5_mondrian_recency_tau{tau5}",
    }
    out = {
        "data_dir": str(data_dir), "checkpoint_dir": str(ckpt_dir), "checkpoint_seed": cfg.get("seed"),
        "alpha": alpha, "n_calib": len(calib), "n_test": len(test),
        "n_calib_real": int(c_real.sum()), "n_test_real": int(t_real.sum()),
        "item_bucket_edges": list(map(float, item_edges)), "user_bucket_edges": list(map(float, user_edges)),
        "m3_clipped_ratio_range": [float(bins.clipped_ratio_per_bin.min()), float(bins.clipped_ratio_per_bin.max())],
        "tau_selection": tau_report,
        "effective_sample_size": ess,
        "set_size_sample_n": int(len(sample)), "set_size_sample_seed": args.sample_seed,
        "headline": {label: results[name] | {"method": name} for label, name in headline.items()},
        "all_methods": results,
        "runtime_seconds": time.time() - t_start,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== HEADLINE (real-item labels) ===")
    print(f"{'method':32s} {'marginal':>9s} {'cold':>7s} {'medium':>7s} {'warm':>7s} {'gap':>7s} "
          f"{'size':>9s} {'agree':>7s}")
    for label, block in out["headline"].items():
        r = block["coverage"]["real"]
        bi = r["by_item_bucket"]
        print(f"{label:32s} {r['marginal']:9.3f} {bi['cold']['coverage']:7.3f} {bi['medium']['coverage']:7.3f} "
              f"{bi['warm']['coverage']:7.3f} {r['worst_item_bucket_gap']:7.3f} {block['set_size']['mean']:9.1f} "
              f"{block['label_inclusion_agreement']:7.4f}")
    print(f"\nSaved to {args.out}  ({out['runtime_seconds']:.0f}s total)")


if __name__ == "__main__":
    main()