"""
Generate per-sample case table with formulas and chemistry diff summaries.

Outputs:
  - case_table.csv           (9046 rows, one per test sample)
  - representative_fix.csv   (top 20+ fix cases)
  - representative_break.csv
  - representative_both_match.csv
  - representative_both_fail.csv

Usage (CPU partition):
    python scripts/generate_case_table.py \
        --comparison_json results/2/.../comparison_summary.json \
        --rag_pt   outputs/full_rag_new/last_sample1_0.pt \
        --baseline_pt /abs/path/to/baseline/last_sample1_0.pt \
        --output_dir results/retrieval_chemistry \
        --topk 10
"""

import argparse
import json
from collections import Counter, OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
import torch
from pymatgen.core import Element

# ── Element classification ─────────────────────────────────────────────────

ANIONS = {8, 9, 16, 17, 34, 35, 52, 53}
TRANSITION_METALS = set(range(21, 31)) | set(range(39, 49)) | set(range(72, 81))
RARE_EARTHS = set(range(57, 72))
ALKALINE_EARTHS = {4, 12, 20, 38, 56, 88}

_SYM_CACHE = {}


def sym(z):
    """Atomic number -> element symbol, cached."""
    if z not in _SYM_CACHE:
        try:
            _SYM_CACHE[z] = Element.from_Z(z).symbol
        except Exception:
            _SYM_CACHE[z] = f"Z{z}"
    return _SYM_CACHE[z]


def atom_types_to_formula(atom_types) -> str:
    """Convert array of atomic numbers to a sorted chemical formula string.
    Cations first (alphabetical), then anions (alphabetical).
    E.g. [56,56,25,8,8,8] -> 'Ba2Mn1O3'
    """
    counts = Counter(int(z) for z in atom_types)
    if not counts:
        return ""
    cation_part = []
    anion_part = []
    for z in sorted(counts.keys(), key=lambda x: sym(x)):
        s = f"{sym(z)}{counts[z]}" if counts[z] > 1 else sym(z)
        if z in ANIONS:
            anion_part.append(s)
        else:
            cation_part.append(s)
    return "".join(cation_part + anion_part)


def get_anonymous_formula(atom_types) -> str:
    """Anonymous formula, e.g. A2B3C -> sorted descending count."""
    counts = sorted(Counter(int(z) for z in atom_types).values(), reverse=True)
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    parts = []
    for i, c in enumerate(counts):
        lbl = labels[i] if i < len(labels) else f"X{i}"
        parts.append(f"{lbl}{c}" if c > 1 else lbl)
    return "".join(parts)


# ── Chemistry diff summary ─────────────────────────────────────────────────

def _element_category(z):
    if z in ANIONS:
        return "anion"
    if z in TRANSITION_METALS:
        return "tm"
    if z in RARE_EARTHS:
        return "re"
    if z in ALKALINE_EARTHS:
        return "ae"
    return "other"


def chemistry_diff(gt_types, retr_types) -> str:
    """Generate a concise human-readable chemistry diff between GT and retrieval.

    Examples:
        Ce -> Eu, Si3Rh1 unchanged
        Mn -> Co, O5 -> O6
        Fe -> V, O2F2 -> O3F1
        identical
    """
    gt_c = Counter(int(z) for z in gt_types)
    retr_c = Counter(int(z) for z in retr_types)

    if gt_c == retr_c:
        return "identical"

    gt_elems = set(gt_c.keys())
    retr_elems = set(retr_c.keys())

    common = gt_elems & retr_elems
    only_gt = gt_elems - retr_elems
    only_retr = retr_elems - gt_elems

    parts = []

    # 1. Try to match substitutions: pair up only_gt <-> only_retr by category
    only_gt_list = sorted(only_gt, key=lambda z: (_element_category(z), z))
    only_retr_list = sorted(only_retr, key=lambda z: (_element_category(z), z))

    matched_gt = set()
    matched_retr = set()

    for z_gt in only_gt_list:
        cat_gt = _element_category(z_gt)
        for z_retr in only_retr_list:
            if z_retr in matched_retr:
                continue
            if _element_category(z_retr) == cat_gt:
                parts.append(f"{sym(z_gt)}->{sym(z_retr)}")
                matched_gt.add(z_gt)
                matched_retr.add(z_retr)
                break

    # Unmatched additions/removals
    for z in only_gt_list:
        if z not in matched_gt:
            parts.append(f"-{sym(z)}{gt_c[z]}")
    for z in only_retr_list:
        if z not in matched_retr:
            parts.append(f"+{sym(z)}{retr_c[z]}")

    # 2. Stoichiometry changes in common elements
    stoich_changes = []
    for z in sorted(common, key=lambda x: sym(x)):
        if gt_c[z] != retr_c[z]:
            stoich_changes.append(f"{sym(z)}{gt_c[z]}->{retr_c[z]}")

    if stoich_changes:
        parts.append(", ".join(stoich_changes))

    # 3. Unchanged common elements (compact)
    unchanged = [z for z in common if gt_c[z] == retr_c[z]]
    if unchanged and len(parts) > 0:
        unch_str = "".join(f"{sym(z)}{gt_c[z]}" for z in sorted(unchanged, key=lambda x: sym(x)))
        parts.append(f"{unch_str} kept")

    return "; ".join(parts) if parts else "identical"


# ── Predicted formula extraction from .pt ──────────────────────────────────

def extract_predicted_formulas(pt_path: str):
    """Extract per-sample predicted formula strings from evaluation .pt file.

    Returns:
        list of str (formula per sample), length = num_samples
    """
    data = torch.load(pt_path, map_location="cpu")
    na = data["num_atoms"]
    at = data["atom_types"]
    has_eval = na.ndim >= 2
    if has_eval:
        na = na[0]
        at = at[0]
    na = na.numpy().astype(int)
    at = at.numpy()

    formulas = []
    offset = 0
    for n in na:
        types = at[offset:offset + n]
        formulas.append(atom_types_to_formula(types))
        offset += n
    return formulas


# ── Chemical feature flags (same logic as analyze_retrieval_chemistry.py) ──

def compute_bool_features(gt_types, retr_types) -> dict:
    gt_set = set(int(z) for z in gt_types)
    retr_set = set(int(z) for z in retr_types)
    gt_c = Counter(int(z) for z in gt_types)
    retr_c = Counter(int(z) for z in retr_types)

    gt_anon = get_anonymous_formula(gt_types)
    retr_anon = get_anonymous_formula(retr_types)

    gt_anions = gt_set & ANIONS
    retr_anions = retr_set & ANIONS
    gt_tm = gt_set & TRANSITION_METALS
    retr_tm = retr_set & TRANSITION_METALS

    anion_stoich_change = False
    if gt_anions == retr_anions and len(gt_anions) > 0:
        for z in gt_anions:
            if gt_c.get(z, 0) != retr_c.get(z, 0):
                anion_stoich_change = True
                break

    return {
        "same_anon_formula": gt_anon == retr_anon,
        "same_anions": gt_anions == retr_anions,
        "same_tm": gt_tm == retr_tm,
        "anion_species_change": gt_anions != retr_anions,
        "anion_stoich_change": anion_stoich_change,
    }


# ── Main ───────────────────────────────────────────────────────────────────

def classify(r):
    bl, rg = r["baseline_match"], r["rag_match"]
    if not bl and rg:
        return "fix"
    if bl and not rg:
        return "break"
    if bl and rg:
        return "both_match"
    return "both_fail"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison_json", required=True)
    parser.add_argument("--rag_pt", required=True)
    parser.add_argument("--baseline_pt", required=True)
    parser.add_argument("--output_dir", default="results/retrieval_chemistry")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--train_db", default=None)
    parser.add_argument("--test_db", default=None)
    parser.add_argument("--n_representative", type=int, default=30,
                        help="Number of representative cases per category")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent.parent
    if args.train_db is None:
        args.train_db = str(script_dir / "retrieval_db" / "train")
    if args.test_db is None:
        args.test_db = str(script_dir / "retrieval_db" / "test")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load comparison results ────────────────────────────────────────────
    print("Loading comparison results...")
    with open(args.comparison_json) as f:
        all_results = json.load(f)["all_results"]
    n_samples = len(all_results)
    print(f"  {n_samples} samples")

    # ── Load predicted formulas from .pt files ─────────────────────────────
    print("Extracting RAG predicted formulas...")
    rag_formulas = extract_predicted_formulas(args.rag_pt)
    print("Extracting baseline predicted formulas...")
    bl_formulas = extract_predicted_formulas(args.baseline_pt)

    # ── Load retrieval DBs ─────────────────────────────────────────────────
    print("Loading retrieval databases...")
    train_db = torch.load(Path(args.train_db) / "data.pt", map_location="cpu")
    test_db = torch.load(Path(args.test_db) / "data.pt", map_location="cpu")

    train_atom_types = train_db["atom_types"]
    train_mp_ids = train_db["mp_ids"]
    test_atom_types = test_db["atom_types"]
    test_mp_ids = test_db["mp_ids"]

    test_xrd_embs = test_db["xrd_embeddings"].numpy().astype(np.float32)

    # ── FAISS retrieval ────────────────────────────────────────────────────
    print("Running FAISS retrieval...")
    index = faiss.read_index(str(Path(args.train_db) / "faiss_index.bin"))
    query = test_xrd_embs.copy()
    faiss.normalize_L2(query)
    k_buf = args.topk + 5
    all_dists, all_idxs = index.search(query, k_buf)

    # ── Build case table ───────────────────────────────────────────────────
    BOOL_FEATS = ["same_anon_formula", "same_anions", "same_tm",
                  "anion_species_change", "anion_stoich_change"]

    print("Building case table...")
    rows = []
    for i in range(n_samples):
        if (i + 1) % 2000 == 0:
            print(f"  {i+1}/{n_samples}")

        r = all_results[i]
        category = classify(r)
        gt_types = test_atom_types[i].numpy()
        gt_formula = atom_types_to_formula(gt_types)

        # Filter retrieval (exclude self)
        test_mp = test_mp_ids[i]
        kept = []
        for j in range(k_buf):
            tidx = int(all_idxs[i, j])
            if train_mp_ids[tidx] == test_mp:
                continue
            kept.append((tidx, float(all_dists[i, j])))
            if len(kept) >= args.topk:
                break

        # Retrieval formulas for top-3
        retr_formulas = []
        retr_sims = []
        for rank in range(min(3, len(kept))):
            ridx, rdist = kept[rank]
            retr_formulas.append(atom_types_to_formula(train_atom_types[ridx].numpy()))
            retr_sims.append(rdist)
        while len(retr_formulas) < 3:
            retr_formulas.append("")
            retr_sims.append(None)

        # Compute any-in-topk boolean features
        any_feats = {f: False for f in BOOL_FEATS}
        best_match_rank = None
        best_match_score = -1
        best_match_formula = ""
        best_match_diff = ""

        for rank, (ridx, rdist) in enumerate(kept):
            retr_types = train_atom_types[ridx].numpy()
            bf = compute_bool_features(gt_types, retr_types)
            for f in BOOL_FEATS:
                if bf[f]:
                    any_feats[f] = True

            # Score for "best matching": prioritize same_anon > same_anions > shared count
            score = 0
            if bf["same_anon_formula"]:
                score += 100
            if bf["same_anions"]:
                score += 10
            if bf["same_tm"]:
                score += 5
            shared = len(set(int(z) for z in gt_types) & set(int(z) for z in retr_types))
            score += shared

            if score > best_match_score:
                best_match_score = score
                best_match_rank = rank + 1
                best_match_formula = atom_types_to_formula(retr_types)
                best_match_diff = chemistry_diff(gt_types, retr_types)

        row = OrderedDict()
        row["sample_idx"] = r["sample_idx"]
        row["category"] = category
        row["gt_formula"] = gt_formula
        row["baseline_formula"] = bl_formulas[i]
        row["rag_formula"] = rag_formulas[i]
        row["retrieval_rank1_formula"] = retr_formulas[0]
        row["retrieval_rank2_formula"] = retr_formulas[1]
        row["retrieval_rank3_formula"] = retr_formulas[2]
        row["top1_sim"] = f"{retr_sims[0]:.4f}" if retr_sims[0] is not None else ""
        row["same_anon_formula_any_topk"] = any_feats["same_anon_formula"]
        row["same_anions_any_topk"] = any_feats["same_anions"]
        row["same_tm_any_topk"] = any_feats["same_tm"]
        row["anion_species_change_any_topk"] = any_feats["anion_species_change"]
        row["anion_stoich_change_any_topk"] = any_feats["anion_stoich_change"]
        row["best_matching_retrieval_formula"] = best_match_formula
        row["best_match_rank"] = best_match_rank
        row["chemistry_diff_summary"] = best_match_diff
        row["rag_match"] = r["rag_match"]
        row["baseline_match"] = r["baseline_match"]
        row["rag_rmse"] = r["rag_rmse"]
        row["baseline_rmse"] = r["baseline_rmse"]

        rows.append(row)

    df = pd.DataFrame(rows)

    # ── Save full case table ───────────────────────────────────────────────
    case_csv = output_dir / "case_table.csv"
    df.to_csv(case_csv, index=False)
    print(f"\nSaved: {case_csv}  ({len(df)} rows)")

    # ── Representative cases per category ──────────────────────────────────
    N_REP = args.n_representative

    for cat in ["fix", "break", "both_match", "both_fail"]:
        sub = df[df["category"] == cat].copy()
        if len(sub) == 0:
            continue

        # Sort by most interesting: for fix/break use |improvement|, else rmse
        if cat == "fix":
            # largest improvement first (baseline_rmse - rag_rmse)
            sub["_sort"] = sub["baseline_rmse"].fillna(0) - sub["rag_rmse"].fillna(0)
            sub = sub.sort_values("_sort", ascending=False)
        elif cat == "break":
            # largest degradation first
            sub["_sort"] = sub["rag_rmse"].fillna(0) - sub["baseline_rmse"].fillna(0)
            sub = sub.sort_values("_sort", ascending=False)
        elif cat == "both_match":
            sub["_sort"] = sub["rag_rmse"].fillna(999)
            sub = sub.sort_values("_sort", ascending=True)
        else:
            sub["_sort"] = sub["rag_rmse"].fillna(999)
            sub = sub.sort_values("_sort", ascending=True)

        rep = sub.head(N_REP).drop(columns=["_sort"])
        rep_csv = output_dir / f"representative_{cat}.csv"
        rep.to_csv(rep_csv, index=False)
        print(f"Saved: {rep_csv}  ({len(rep)} rows)")

    # ── Print summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CHEMISTRY DIFF SUMMARY — SAMPLES BY CATEGORY")
    print("=" * 70)

    for cat in ["fix", "break"]:
        sub = df[df["category"] == cat]
        print(f"\n--- {cat.upper()} ({len(sub)} samples) — first 10 examples ---")
        if cat == "fix":
            sub = sub.sort_values("baseline_rmse", ascending=False)
        else:
            sub = sub.sort_values("rag_rmse", ascending=False)
        for _, row in sub.head(10).iterrows():
            print(f"  [{row['sample_idx']:>5d}] GT={row['gt_formula']:20s} "
                  f"rank1={row['retrieval_rank1_formula']:20s} "
                  f"diff: {row['chemistry_diff_summary']}")

    print(f"\nDone. All outputs in {output_dir}/")


if __name__ == "__main__":
    main()
