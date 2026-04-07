"""
Retrieval-GT Chemical Analysis
===============================
For every test sample, compare top-k retrieval candidates (from train DB)
against ground-truth at the chemical/formula level, then split results
into four categories (fix / break / both_match / both_fail) and report
which chemical features correlate with fix vs break.

Usage (CPU, no GPU needed):
    python scripts/analyze_retrieval_chemistry.py \
        --comparison_json results/2/.../comparison_summary.json \
        --output_dir results/retrieval_chemistry \
        --topk 10
"""

import argparse
import json
import sys
import os
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import faiss

# ── Element classification tables ──────────────────────────────────────────

ANIONS = {8, 9, 16, 17, 34, 35, 52, 53}  # O F S Cl Se Br Te I

TRANSITION_METALS = set(range(21, 31)) | set(range(39, 49)) | set(range(72, 81))
# 3d: Sc-Zn(21-30), 4d: Y-Cd(39-48), 5d: Hf-Hg(72-80)

RARE_EARTHS = set(range(57, 72))  # La-Lu (lanthanides)

ALKALINE_EARTHS = {4, 12, 20, 38, 56, 88}  # Be Mg Ca Sr Ba Ra

ALKALI_METALS = {3, 11, 19, 37, 55, 87}  # Li Na K Rb Cs Fr


def atomic_number_to_symbol(z):
    """Map atomic number to element symbol."""
    from pymatgen.core import Element
    try:
        return Element.from_Z(z).symbol
    except Exception:
        return f"Z{z}"


def get_anonymous_formula(atom_types):
    """Return anonymous formula string like 'A2B3C' (sorted descending count)."""
    counts = sorted(Counter(atom_types).values(), reverse=True)
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    parts = []
    for i, c in enumerate(counts):
        lbl = labels[i] if i < len(labels) else f"X{i}"
        parts.append(f"{lbl}{c}" if c > 1 else lbl)
    return "".join(parts)


def compute_chemical_features(gt_types, retr_types):
    """Compare two atom-type arrays and return a dict of chemical features.

    Args:
        gt_types: 1-D array of atomic numbers (ground truth)
        retr_types: 1-D array of atomic numbers (retrieved candidate)
    Returns:
        dict with boolean / int features
    """
    gt_set = set(int(z) for z in gt_types)
    retr_set = set(int(z) for z in retr_types)

    gt_counter = Counter(int(z) for z in gt_types)
    retr_counter = Counter(int(z) for z in retr_types)

    # Anonymous formula
    gt_anon = get_anonymous_formula(gt_types)
    retr_anon = get_anonymous_formula(retr_types)
    same_anon = (gt_anon == retr_anon)

    # Shared elements
    shared = gt_set & retr_set
    n_shared = len(shared)

    # Element subsets
    gt_anions = gt_set & ANIONS
    retr_anions = retr_set & ANIONS
    same_anions = (gt_anions == retr_anions)

    gt_tm = gt_set & TRANSITION_METALS
    retr_tm = retr_set & TRANSITION_METALS
    same_tm = (gt_tm == retr_tm)

    gt_re = gt_set & RARE_EARTHS
    retr_re = retr_set & RARE_EARTHS
    gt_ae = gt_set & ALKALINE_EARTHS
    retr_ae = retr_set & ALKALINE_EARTHS

    # Rare-earth / alkaline-earth category overlap
    re_ae_overlap = False
    if gt_re and retr_re:
        re_ae_overlap = True
    if gt_ae and retr_ae:
        re_ae_overlap = True
    if (gt_re and retr_ae) or (gt_ae and retr_re):
        re_ae_overlap = True

    # Rare-earth-only substitution:
    # Difference is ONLY in rare-earth elements, everything else identical
    diff = gt_set.symmetric_difference(retr_set)
    re_only_sub = (len(diff) > 0 and diff.issubset(RARE_EARTHS))

    # TM core change: TM sets differ
    tm_core_change = (gt_tm != retr_tm)

    # Anion species change
    anion_species_change = (gt_anions != retr_anions)

    # Anion stoichiometry change: same anion species but different counts
    anion_stoich_change = False
    if gt_anions == retr_anions and len(gt_anions) > 0:
        for z in gt_anions:
            if gt_counter.get(z, 0) != retr_counter.get(z, 0):
                anion_stoich_change = True
                break

    return {
        "same_anon_formula": same_anon,
        "n_shared_elements": n_shared,
        "n_gt_elements": len(gt_set),
        "n_retr_elements": len(retr_set),
        "same_anions": same_anions,
        "same_tm": same_tm,
        "re_ae_overlap": re_ae_overlap,
        "re_only_sub": re_only_sub,
        "tm_core_change": tm_core_change,
        "anion_species_change": anion_species_change,
        "anion_stoich_change": anion_stoich_change,
    }


def classify_sample(r):
    """Classify a sample into fix / break / both_match / both_fail."""
    bl = r["baseline_match"]
    rg = r["rag_match"]
    if not bl and rg:
        return "fix"
    if bl and not rg:
        return "break"
    if bl and rg:
        return "both_match"
    return "both_fail"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison_json", required=True,
                        help="Path to comparison_summary.json from compare_rag_baseline.py")
    parser.add_argument("--output_dir", default="results/retrieval_chemistry")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--data_path", default="/public/home/huangtianqi/res/PXRDGen/data/mp20")
    parser.add_argument("--train_db", default=None,
                        help="Path to retrieval_db/train (default: auto-detect)")
    parser.add_argument("--test_db", default=None,
                        help="Path to retrieval_db/test (default: auto-detect)")
    args = parser.parse_args()

    # Auto-detect DB paths
    script_dir = Path(__file__).resolve().parent.parent
    if args.train_db is None:
        args.train_db = str(script_dir / "retrieval_db" / "train")
    if args.test_db is None:
        args.test_db = str(script_dir / "retrieval_db" / "test")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load comparison results ─────────────────────────────────────────
    print("Loading comparison results...")
    with open(args.comparison_json) as f:
        comparison = json.load(f)
    all_results = comparison["all_results"]
    n_samples = len(all_results)
    print(f"  {n_samples} samples")

    # ── 2. Load retrieval databases ────────────────────────────────────────
    print("Loading train retrieval DB...")
    train_db = torch.load(Path(args.train_db) / "data.pt", map_location="cpu")
    train_atom_types = train_db["atom_types"]  # list of tensors
    train_mp_ids = train_db["mp_ids"]

    print("Loading test retrieval DB...")
    test_db = torch.load(Path(args.test_db) / "data.pt", map_location="cpu")
    test_xrd_embs = test_db["xrd_embeddings"].numpy().astype(np.float32)
    test_atom_types = test_db["atom_types"]  # list of tensors
    test_mp_ids = test_db["mp_ids"]

    # ── 3. Build FAISS index on train structure embeddings ─────────────────
    print("Loading train FAISS index...")
    index = faiss.read_index(str(Path(args.train_db) / "faiss_index.bin"))
    print(f"  FAISS index: {index.ntotal} vectors, dim={index.d}")

    # ── 4. Batch retrieval: all test → train ───────────────────────────────
    print(f"Retrieving top-{args.topk} for all {n_samples} test samples...")
    query = test_xrd_embs.copy()
    faiss.normalize_L2(query)

    # Retrieve extra to allow self-exclusion
    k_buffer = args.topk + 5
    all_dists, all_indices = index.search(query, k_buffer)

    # Build test mp_id → set for exclusion (shouldn't overlap since test/train split,
    # but just in case)
    test_mp_set = set(test_mp_ids)

    # Filter: exclude same mp_id if somehow present
    print("Filtering retrieval results...")
    retrieval_results = []  # list of (indices_list, dists_list) per sample
    for i in range(n_samples):
        test_mp = test_mp_ids[i]
        kept_idx = []
        kept_dist = []
        for j in range(k_buffer):
            tidx = int(all_indices[i, j])
            if train_mp_ids[tidx] == test_mp:
                continue
            kept_idx.append(tidx)
            kept_dist.append(float(all_dists[i, j]))
            if len(kept_idx) >= args.topk:
                break
        retrieval_results.append((kept_idx, kept_dist))

    # ── 5. Compute chemical features ───────────────────────────────────────
    print("Computing chemical features for all sample-retrieval pairs...")

    BOOL_FEATURES = [
        "same_anon_formula", "same_anions", "same_tm",
        "re_ae_overlap", "re_only_sub",
        "tm_core_change", "anion_species_change", "anion_stoich_change",
    ]

    rows = []
    for i in range(n_samples):
        if (i + 1) % 1000 == 0:
            print(f"  {i+1}/{n_samples}")

        r = all_results[i]
        category = classify_sample(r)
        gt_types = test_atom_types[i].numpy()

        retr_idx_list, retr_dist_list = retrieval_results[i]

        # Per-retrieval features
        per_retr_features = []
        for rank, (ridx, rdist) in enumerate(zip(retr_idx_list, retr_dist_list)):
            retr_types = train_atom_types[ridx].numpy()
            feats = compute_chemical_features(gt_types, retr_types)
            feats["rank"] = rank + 1
            feats["sim"] = rdist
            feats["train_idx"] = ridx
            feats["train_mp_id"] = train_mp_ids[ridx]
            per_retr_features.append(feats)

        # Aggregate to sample level: for each bool feature, record
        # (a) whether ANY in top-k satisfies it
        # (b) the best (lowest) rank that satisfies it
        sample_row = {
            "sample_idx": r["sample_idx"],
            "category": category,
            "rag_match": r["rag_match"],
            "baseline_match": r["baseline_match"],
            "rag_rmse": r["rag_rmse"],
            "baseline_rmse": r["baseline_rmse"],
            "top1_sim": retr_dist_list[0] if retr_dist_list else None,
            "mean_sim_topk": np.mean(retr_dist_list) if retr_dist_list else None,
        }

        for feat in BOOL_FEATURES:
            any_flag = False
            best_rank = None
            for pf in per_retr_features:
                if pf[feat]:
                    any_flag = True
                    if best_rank is None or pf["rank"] < best_rank:
                        best_rank = pf["rank"]
            sample_row[f"any_{feat}"] = any_flag
            sample_row[f"best_rank_{feat}"] = best_rank

        # Also record numeric aggregates
        n_shared_list = [pf["n_shared_elements"] for pf in per_retr_features]
        sample_row["max_shared_elements"] = max(n_shared_list) if n_shared_list else 0
        sample_row["mean_shared_elements"] = np.mean(n_shared_list) if n_shared_list else 0
        sample_row["n_gt_elements"] = int(per_retr_features[0]["n_gt_elements"]) if per_retr_features else 0

        # Store top-1 features separately for quick analysis
        if per_retr_features:
            t1 = per_retr_features[0]
            for feat in BOOL_FEATURES:
                sample_row[f"top1_{feat}"] = t1[feat]
            sample_row["top1_shared_elements"] = t1["n_shared_elements"]

        rows.append(sample_row)

    # ── 6. Build DataFrame ─────────────────────────────────────────────────
    df = pd.DataFrame(rows)
    csv_path = output_dir / "retrieval_chemistry_analysis.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved per-sample table: {csv_path}  ({len(df)} rows)")

    # ── 7. Category distribution & feature comparison ──────────────────────
    print("\n" + "=" * 70)
    print("CATEGORY DISTRIBUTION")
    print("=" * 70)
    cat_counts = df["category"].value_counts()
    for cat in ["fix", "break", "both_match", "both_fail"]:
        cnt = cat_counts.get(cat, 0)
        print(f"  {cat:12s}: {cnt:5d}  ({100*cnt/len(df):.1f}%)")

    print("\n" + "=" * 70)
    print("FEATURE RATES BY CATEGORY (any-in-top-k)")
    print("=" * 70)

    any_features = [f"any_{f}" for f in BOOL_FEATURES]
    summary_rows = []

    for cat in ["fix", "break", "both_match", "both_fail"]:
        sub = df[df["category"] == cat]
        n = len(sub)
        if n == 0:
            continue
        row = {"category": cat, "n": n}
        for af in any_features:
            rate = sub[af].mean()
            row[af] = f"{rate:.3f}"
        row["mean_top1_sim"] = f"{sub['top1_sim'].mean():.4f}"
        row["mean_shared_elements"] = f"{sub['mean_shared_elements'].mean():.2f}"
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    summary_csv = output_dir / "category_feature_rates.csv"
    summary_df.to_csv(summary_csv, index=False)

    # ── 8. Fix vs Break comparison ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("FIX vs BREAK — Feature rate difference (fix_rate - break_rate)")
    print("=" * 70)

    fix_df = df[df["category"] == "fix"]
    break_df = df[df["category"] == "break"]

    if len(fix_df) > 0 and len(break_df) > 0:
        diffs = []
        for af in any_features:
            fix_rate = fix_df[af].mean()
            break_rate = break_df[af].mean()
            diff = fix_rate - break_rate
            diffs.append({
                "feature": af.replace("any_", ""),
                "fix_rate": f"{fix_rate:.3f}",
                "break_rate": f"{break_rate:.3f}",
                "diff": f"{diff:+.3f}",
                "direction": "→ fix" if diff > 0.01 else ("→ break" if diff < -0.01 else "neutral"),
            })

        # Also add numeric features
        for nf, label in [("top1_sim", "top1_sim"), ("mean_shared_elements", "mean_shared_elems"),
                          ("max_shared_elements", "max_shared_elems")]:
            fix_val = fix_df[nf].mean()
            break_val = break_df[nf].mean()
            diff = fix_val - break_val
            diffs.append({
                "feature": label,
                "fix_rate": f"{fix_val:.3f}",
                "break_rate": f"{break_val:.3f}",
                "diff": f"{diff:+.3f}",
                "direction": "→ fix" if diff > 0.01 else ("→ break" if diff < -0.01 else "neutral"),
            })

        diffs.sort(key=lambda x: -abs(float(x["diff"])))
        diff_df = pd.DataFrame(diffs)
        print(diff_df.to_string(index=False))

        diff_csv = output_dir / "fix_vs_break_comparison.csv"
        diff_df.to_csv(diff_csv, index=False)
    else:
        print("  Insufficient fix or break samples for comparison.")

    # ── 9. Top-1 feature rates ─────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TOP-1 RETRIEVAL FEATURE RATES BY CATEGORY")
    print("=" * 70)

    top1_features = [f"top1_{f}" for f in BOOL_FEATURES]
    top1_rows = []
    for cat in ["fix", "break", "both_match", "both_fail"]:
        sub = df[df["category"] == cat]
        n = len(sub)
        if n == 0:
            continue
        row = {"category": cat, "n": n}
        for tf in top1_features:
            if tf in sub.columns:
                rate = sub[tf].mean()
                row[tf] = f"{rate:.3f}"
        top1_rows.append(row)

    top1_df = pd.DataFrame(top1_rows)
    print(top1_df.to_string(index=False))

    top1_csv = output_dir / "top1_feature_rates.csv"
    top1_df.to_csv(top1_csv, index=False)

    # ── 10. Best-rank distribution for key features ────────────────────────
    print("\n" + "=" * 70)
    print("BEST RANK DISTRIBUTION (median rank when feature present)")
    print("=" * 70)

    for feat in BOOL_FEATURES:
        col = f"best_rank_{feat}"
        rank_rows = []
        for cat in ["fix", "break", "both_match", "both_fail"]:
            sub = df[df["category"] == cat]
            vals = sub[col].dropna()
            if len(vals) == 0:
                rank_rows.append(f"  {cat:12s}: no samples with feature")
            else:
                rank_rows.append(
                    f"  {cat:12s}: median={vals.median():.0f}, "
                    f"mean={vals.mean():.1f}, "
                    f"n_present={len(vals)}/{len(sub)} ({100*len(vals)/len(sub):.1f}%)"
                )
        print(f"\n  [{feat}]")
        for rr in rank_rows:
            print(rr)

    print(f"\n\nAll outputs saved to {output_dir}/")


if __name__ == "__main__":
    main()
