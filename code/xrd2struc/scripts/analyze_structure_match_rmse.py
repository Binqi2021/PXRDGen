import argparse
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


def main():
    parser = argparse.ArgumentParser(
        description="Analyze structure match and RMS distance for one crystal pair."
    )
    parser.add_argument(
        "--pt_path",
        type=Path,
        default=None,
        help="Optional: .pt output file to load one sample directly",
    )
    parser.add_argument(
        "--sample_idx",
        type=int,
        default=None,
        help="Sample index in pt file (required when --pt_path is used)",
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
        help="Output json path (default: <sample_dir>/match_rmse.json)",
    )
    parser.add_argument("--stol", type=float, default=0.5)
    parser.add_argument("--angle_tol", type=float, default=10.0)
    parser.add_argument("--ltol", type=float, default=0.3)
    args = parser.parse_args()

    use_pt_mode = args.pt_path is not None
    if use_pt_mode and args.sample_idx is None:
        raise ValueError("--sample_idx is required when using --pt_path.")
    if (not use_pt_mode) and args.sample_dir is None and (args.pred_cif is None or args.gt_cif is None):
        raise ValueError("Use --sample_dir or provide both --pred_cif and --gt_cif.")

    if use_pt_mode:
        pred_struct, gt_struct = load_structures_from_pt(
            pt_path=args.pt_path,
            sample_idx=args.sample_idx,
            pred_eval_idx=args.pred_eval_idx,
        )
        if args.output_json is not None:
            output_json = args.output_json
        else:
            output_json = args.pt_path.parent / f"{args.pt_path.stem}_sample_{args.sample_idx:04d}_match_rmse.json"
        pred_source = f"{args.pt_path} [pred_eval_idx={args.pred_eval_idx}, sample_idx={args.sample_idx}]"
        gt_source = f"{args.pt_path} [input_data_batch, sample_idx={args.sample_idx}]"
    else:
        sample_dir = args.sample_dir
        pred_cif = args.pred_cif or (sample_dir / "generated.cif")
        gt_cif = args.gt_cif or (sample_dir / "gt.cif")
        output_json = args.output_json or (sample_dir / "match_rmse.json")

        if not pred_cif.exists():
            raise FileNotFoundError(f"Predicted CIF not found: {pred_cif}")
        if not gt_cif.exists():
            raise FileNotFoundError(f"Ground-truth CIF not found: {gt_cif}")

        pred_struct = load_first_structure(pred_cif)
        gt_struct = load_first_structure(gt_cif)
        pred_source = str(pred_cif)
        gt_source = str(gt_cif)

    matcher = StructureMatcher(stol=args.stol, angle_tol=args.angle_tol, ltol=args.ltol)
    is_match = bool(matcher.fit(pred_struct, gt_struct))
    rms_info = matcher.get_rms_dist(pred_struct, gt_struct)
    rms_dist = None if rms_info is None else float(rms_info[0])

    result = {
        "pred_source": pred_source,
        "gt_source": gt_source,
        "match": is_match,
        "rms_dist": rms_dist,
        "matcher": {
            "stol": args.stol,
            "angle_tol": args.angle_tol,
            "ltol": args.ltol,
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved json to: {output_json}")


if __name__ == "__main__":
    main()
