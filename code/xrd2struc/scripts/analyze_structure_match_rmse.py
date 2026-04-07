import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure



def load_first_structure(cif_path: Path) -> Structure:
    structures = Structure.from_file(str(cif_path))
    if isinstance(structures, Structure):
        return structures
    if len(structures) == 0:
        raise ValueError(f"No structure parsed from: {cif_path}")
    return structures[0]



def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)



def _to_int_list(atom_types):
    arr = _to_numpy(atom_types).reshape(-1)
    return [int(z) for z in arr.tolist()]



def _build_structure(frac_coords, atom_types, lengths, angles) -> Structure:
    frac_coords = _to_numpy(frac_coords)
    lengths = _to_numpy(lengths).reshape(-1).tolist()
    angles = _to_numpy(angles).reshape(-1).tolist()
    species = _to_int_list(atom_types)
    lattice = Lattice.from_parameters(*(lengths + angles))
    return Structure(lattice=lattice, species=species, coords=frac_coords, coords_are_cartesian=False)



def load_structures_from_pt(pt_path: Path, sample_idx: int, pred_eval_idx: int):
    data = torch.load(pt_path, map_location="cpu")

    if "num_atoms" not in data:
        raise KeyError(f"{pt_path} does not contain key 'num_atoms'.")
    if "input_data_batch" not in data:
        raise KeyError(f"{pt_path} does not contain key 'input_data_batch' for ground truth.")

    pred_num_atoms_all = _to_numpy(data["num_atoms"])
    has_eval_axis = pred_num_atoms_all.ndim >= 2
    pred_num_atoms = (
        pred_num_atoms_all[pred_eval_idx].astype(np.int64)
        if has_eval_axis
        else pred_num_atoms_all.astype(np.int64)
    )
    if sample_idx < 0 or sample_idx >= len(pred_num_atoms):
        raise IndexError(f"sample_idx={sample_idx} out of range [0, {len(pred_num_atoms) - 1}]")
    pred_offset = int(pred_num_atoms[:sample_idx].sum())
    pred_n = int(pred_num_atoms[sample_idx])

    pred_frac_all = _to_numpy(data["frac_coords"])
    pred_types_all = _to_numpy(data["atom_types"])
    pred_lengths_all = _to_numpy(data["lengths"])
    pred_angles_all = _to_numpy(data["angles"])
    if has_eval_axis:
        pred_frac_all = pred_frac_all[pred_eval_idx]
        pred_types_all = pred_types_all[pred_eval_idx]
        pred_lengths_all = pred_lengths_all[pred_eval_idx]
        pred_angles_all = pred_angles_all[pred_eval_idx]

    pred_struct = _build_structure(
        pred_frac_all[pred_offset:pred_offset + pred_n],
        pred_types_all[pred_offset:pred_offset + pred_n],
        pred_lengths_all[sample_idx],
        pred_angles_all[sample_idx],
    )

    batch = data["input_data_batch"]
    if hasattr(batch, "frac_coords"):
        gt_frac_all = batch.frac_coords
        gt_types_all = batch.atom_types
        gt_lengths_all = batch.lengths
        gt_angles_all = batch.angles
        gt_num_atoms = batch.num_atoms
    else:
        gt_frac_all = batch["frac_coords"]
        gt_types_all = batch["atom_types"]
        gt_lengths_all = batch["lengths"]
        gt_angles_all = batch["angles"]
        gt_num_atoms = batch["num_atoms"]

    gt_num_atoms = _to_numpy(gt_num_atoms).astype(np.int64)
    if sample_idx >= len(gt_num_atoms):
        raise IndexError(f"sample_idx={sample_idx} out of GT range [0, {len(gt_num_atoms) - 1}]")
    gt_offset = int(gt_num_atoms[:sample_idx].sum())
    gt_n = int(gt_num_atoms[sample_idx])

    gt_struct = _build_structure(
        _to_numpy(gt_frac_all)[gt_offset:gt_offset + gt_n],
        _to_numpy(gt_types_all)[gt_offset:gt_offset + gt_n],
        _to_numpy(gt_lengths_all)[sample_idx],
        _to_numpy(gt_angles_all)[sample_idx],
    )

    return pred_struct, gt_struct



def compute_match_metrics(pred_struct: Structure, gt_struct: Structure, matcher: StructureMatcher):
    is_match = bool(matcher.fit(pred_struct, gt_struct))
    rms_info = matcher.get_rms_dist(pred_struct, gt_struct)
    rms_dist = None if rms_info is None else float(rms_info[0])
    max_dist = None if rms_info is None else float(rms_info[1])
    return {
        "match": is_match,
        "rms_dist": rms_dist,
        "max_dist": max_dist,
    }



def summarize_results(results):
    total = len(results)
    matches = sum(1 for item in results if item["match"])

    rms_values = [item["rms_dist"] for item in results if item["rms_dist"] is not None]
    max_values = [item["max_dist"] for item in results if item["max_dist"] is not None]

    summary = {
        "num_samples": total,
        "num_matches": matches,
        "match_rate": (matches / total) if total else 0.0,
        "num_valid_rms": len(rms_values),
        "mean_rms_dist": float(np.mean(rms_values)) if rms_values else None,
        "median_rms_dist": float(np.median(rms_values)) if rms_values else None,
        "mean_max_dist": float(np.mean(max_values)) if max_values else None,
        "median_max_dist": float(np.median(max_values)) if max_values else None,
    }
    return summary



def build_result_entry(sample_idx, pred_source, gt_source, metrics):
    return {
        "sample_idx": sample_idx,
        "pred_source": pred_source,
        "gt_source": gt_source,
        "match": metrics["match"],
        "rms_dist": metrics["rms_dist"],
        "max_dist": metrics["max_dist"],
    }



def write_csv(output_csv: Path, results):
    fieldnames = [
        "sample_idx",
        "pred_source",
        "gt_source",
        "match",
        "rms_dist",
        "max_dist",
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in results:
            writer.writerow(item)



def analyze_pt_samples(pt_path: Path, sample_indices, pred_eval_idx: int, matcher: StructureMatcher):
    results = []
    for sample_idx in sample_indices:
        pred_struct, gt_struct = load_structures_from_pt(
            pt_path=pt_path,
            sample_idx=sample_idx,
            pred_eval_idx=pred_eval_idx,
        )
        pred_source = f"{pt_path} [pred_eval_idx={pred_eval_idx}, sample_idx={sample_idx}]"
        gt_source = f"{pt_path} [input_data_batch, sample_idx={sample_idx}]"
        metrics = compute_match_metrics(pred_struct, gt_struct, matcher)
        results.append(build_result_entry(sample_idx, pred_source, gt_source, metrics))
    return results



def analyze_single_cif_pair(pred_cif: Path, gt_cif: Path, matcher: StructureMatcher):
    pred_struct = load_first_structure(pred_cif)
    gt_struct = load_first_structure(gt_cif)
    metrics = compute_match_metrics(pred_struct, gt_struct, matcher)
    return build_result_entry(None, str(pred_cif), str(gt_cif), metrics)



def main():
    parser = argparse.ArgumentParser(
        description="Analyze structure match and RMS distance for one or more crystal pairs."
    )
    parser.add_argument(
        "--pt_path",
        type=Path,
        default=None,
        help="Optional: .pt output file to load one or more samples directly",
    )
    parser.add_argument(
        "--sample_idx",
        type=int,
        default=None,
        help="Single sample index in pt file (backward-compatible mode)",
    )
    parser.add_argument(
        "--sample_indices",
        type=int,
        nargs='+',
        default=None,
        help="One or more sample indices in pt file for batch analysis",
    )
    parser.add_argument(
        "--pred_eval_idx",
        type=int,
        default=0,
        help="Prediction eval index in pt file (default: 0)",
    )
    parser.add_argument(
        "--sample_dir",
        type=Path,
        default=None,
        help="Sample directory containing generated.cif and gt.cif",
    )
    parser.add_argument(
        "--pred_cif",
        type=Path,
        default=None,
        help="Predicted structure CIF path (default: <sample_dir>/generated.cif)",
    )
    parser.add_argument(
        "--gt_cif",
        type=Path,
        default=None,
        help="Ground truth CIF path (default: <sample_dir>/gt.cif)",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=None,
        help="Output json path",
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=None,
        help="Optional CSV path for multi-sample PT analysis",
    )
    parser.add_argument("--stol", type=float, default=0.5)
    parser.add_argument("--angle_tol", type=float, default=10.0)
    parser.add_argument("--ltol", type=float, default=0.3)
    args = parser.parse_args()

    matcher = StructureMatcher(stol=args.stol, angle_tol=args.angle_tol, ltol=args.ltol)

    use_pt_mode = args.pt_path is not None
    sample_indices = None
    if use_pt_mode:
        if args.sample_indices is not None and args.sample_idx is not None:
            raise ValueError("Use either --sample_idx or --sample_indices, not both.")
        if args.sample_indices is not None:
            sample_indices = list(dict.fromkeys(args.sample_indices))
        elif args.sample_idx is not None:
            sample_indices = [args.sample_idx]
        else:
            raise ValueError("--sample_idx or --sample_indices is required when using --pt_path.")
    elif args.sample_dir is None and (args.pred_cif is None or args.gt_cif is None):
        raise ValueError("Use --sample_dir or provide both --pred_cif and --gt_cif.")

    if use_pt_mode:
        results = analyze_pt_samples(args.pt_path, sample_indices, args.pred_eval_idx, matcher)
        summary = summarize_results(results)

        if args.output_json is not None:
            output_json = args.output_json
        elif len(sample_indices) == 1:
            output_json = args.pt_path.parent / f"{args.pt_path.stem}_sample_{sample_indices[0]:04d}_match_rmse.json"
        else:
            sample_tag = "_".join(str(idx) for idx in sample_indices)
            output_json = args.pt_path.parent / f"{args.pt_path.stem}_samples_{sample_tag}_match_rmse.json"

        if len(results) == 1:
            payload = {
                **results[0],
                "matcher": {
                    "stol": args.stol,
                    "angle_tol": args.angle_tol,
                    "ltol": args.ltol,
                },
            }
        else:
            payload = {
                "summary": summary,
                "results": results,
                "matcher": {
                    "stol": args.stol,
                    "angle_tol": args.angle_tol,
                    "ltol": args.ltol,
                },
            }

        if args.output_csv is not None:
            output_csv = args.output_csv
        elif len(results) > 1:
            output_csv = output_json.with_suffix('.csv')
        else:
            output_csv = None
    else:
        sample_dir = args.sample_dir
        pred_cif = args.pred_cif or (sample_dir / "generated.cif")
        gt_cif = args.gt_cif or (sample_dir / "gt.cif")

        if not pred_cif.exists():
            raise FileNotFoundError(f"Predicted CIF not found: {pred_cif}")
        if not gt_cif.exists():
            raise FileNotFoundError(f"Ground-truth CIF not found: {gt_cif}")

        payload = {
            **analyze_single_cif_pair(pred_cif, gt_cif, matcher),
            "matcher": {
                "stol": args.stol,
                "angle_tol": args.angle_tol,
                "ltol": args.ltol,
            },
        }
        output_json = args.output_json or (sample_dir / "match_rmse.json")
        output_csv = None

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    if use_pt_mode and output_csv is not None and len(results) > 1:
        write_csv(output_csv, results)

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Saved json to: {output_json}")
    if use_pt_mode and output_csv is not None and len(results) > 1:
        print(f"Saved csv to: {output_csv}")


if __name__ == "__main__":
    main()
