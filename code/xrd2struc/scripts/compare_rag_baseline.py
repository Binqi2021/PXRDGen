import argparse
import json
from pathlib import Path
import numpy as np
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure
import matplotlib.pyplot as plt
from pymatgen.analysis.diffraction.xrd import XRDCalculator
import faiss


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


def lattice_params_to_matrix(lengths, angles):
    """Convert lattice parameters (a,b,c,alpha,beta,gamma) to 3x3 matrix"""
    a, b, c = lengths
    alpha, beta, gamma = np.radians(angles)

    cos_alpha, cos_beta, cos_gamma = np.cos([alpha, beta, gamma])
    sin_gamma = np.sin(gamma)

    val = (cos_alpha - cos_beta * cos_gamma) / sin_gamma
    val = np.clip(val, -1, 1)

    matrix = np.zeros((3, 3))
    matrix[0] = [a, 0, 0]
    matrix[1] = [b * cos_gamma, b * sin_gamma, 0]
    matrix[2] = [c * cos_beta, c * val, c * np.sqrt(max(1 - cos_beta**2 - val**2, 0))]
    return matrix


def build_structure_from_arrays(frac_coords, atom_types, lattice_matrix):
    """Build pymatgen Structure from arrays. Returns None on failure."""
    try:
        species = [int(z) for z in atom_types]
        lattice = Lattice(lattice_matrix)
        return Structure(lattice, species, frac_coords, coords_are_cartesian=False)
    except Exception as e:
        print(f"  Structure build failed: {e}")
        return None


def simulate_xrd_from_structure(structure, wavelength='CuKa', fwhm=0.2):
    """Simulate continuous PXRD from a pymatgen Structure via Gaussian broadening."""
    try:
        calculator = XRDCalculator(wavelength=wavelength)
        pattern = calculator.get_pattern(structure, two_theta_range=(10, 80))

        two_theta = np.linspace(10, 80, 750)
        sigma = fwhm / 2.35482
        intensity = np.zeros_like(two_theta)

        for peak_pos, peak_int in zip(pattern.x, pattern.y):
            intensity += peak_int * np.exp(-((two_theta - peak_pos) ** 2) / (2 * sigma ** 2))

        intensity = intensity / (intensity.max() + 1e-8)
        return two_theta, intensity
    except Exception as e:
        print(f"  XRD simulation failed: {e}")
        return None, None


def load_structures_from_pt(pt_path: Path, sample_idx: int, pred_eval_idx: int = 0):
    """Load predicted and ground truth structures from .pt file"""
    data = torch.load(pt_path, map_location="cpu")

    pred_num_atoms_all = _to_numpy(data["num_atoms"])
    has_eval_axis = pred_num_atoms_all.ndim >= 2
    pred_num_atoms = (
        pred_num_atoms_all[pred_eval_idx].astype(np.int64)
        if has_eval_axis
        else pred_num_atoms_all.astype(np.int64)
    )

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
    gt_offset = int(gt_num_atoms[:sample_idx].sum())
    gt_n = int(gt_num_atoms[sample_idx])

    gt_struct = _build_structure(
        _to_numpy(gt_frac_all)[gt_offset:gt_offset + gt_n],
        _to_numpy(gt_types_all)[gt_offset:gt_offset + gt_n],
        _to_numpy(gt_lengths_all)[sample_idx],
        _to_numpy(gt_angles_all)[sample_idx],
    )

    return pred_struct, gt_struct


def compute_match_and_rmse(pred_struct, gt_struct, stol=0.5, angle_tol=10.0, ltol=0.3):
    """Compute structure match and RMSE"""
    matcher = StructureMatcher(stol=stol, angle_tol=angle_tol, ltol=ltol)
    is_match = bool(matcher.fit(pred_struct, gt_struct))
    rms_info = matcher.get_rms_dist(pred_struct, gt_struct)
    rms_dist = None if rms_info is None else float(rms_info[0])
    return is_match, rms_dist


def main():
    parser = argparse.ArgumentParser(description='Compare RAG vs baseline model performance')
    parser.add_argument('--rag_pt', required=True, help='RAG model .pt file')
    parser.add_argument('--baseline_pt', required=True, help='Baseline model .pt file')
    parser.add_argument('--data_path', required=True, help='mp20 data directory')
    parser.add_argument('--retrieval_db', required=True, help='retrieval_db directory')
    parser.add_argument('--output_dir', default='rag_comparison')
    parser.add_argument('--top_n', type=int, default=5, help='Number of top improved/non-improved samples')
    parser.add_argument('--retrieval_topk', type=int, default=3, help='Top-k retrieved structures')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading RAG model results...")
    rag_data = torch.load(args.rag_pt, map_location='cpu')

    print("Loading baseline model results...")
    baseline_data = torch.load(args.baseline_pt, map_location='cpu')

    print("Loading test dataset...")
    test_data = torch.load(Path(args.data_path) / 'test.pt', map_location='cpu')

    print("Loading retrieval database...")
    db = torch.load(Path(args.retrieval_db) / 'test' / 'data.pt', map_location='cpu')
    db_xrd_emb = db['xrd_embeddings'].numpy().astype(np.float32)
    faiss.normalize_L2(db_xrd_emb)
    index = faiss.IndexFlatIP(db_xrd_emb.shape[1])
    index.add(db_xrd_emb)

    # Get number of samples
    rag_num_atoms = _to_numpy(rag_data["num_atoms"])
    has_eval_axis = rag_num_atoms.ndim >= 2
    if has_eval_axis:
        rag_num_atoms = rag_num_atoms[0]
    num_samples = len(rag_num_atoms)

    print(f"Analyzing {num_samples} samples...")

    # Compute metrics for all samples
    results = []
    for sample_idx in range(num_samples):
        try:
            rag_pred, gt = load_structures_from_pt(args.rag_pt, sample_idx, pred_eval_idx=0)
            baseline_pred, _ = load_structures_from_pt(args.baseline_pt, sample_idx, pred_eval_idx=0)

            rag_match, rag_rmse = compute_match_and_rmse(rag_pred, gt)
            baseline_match, baseline_rmse = compute_match_and_rmse(baseline_pred, gt)

            # Compute improvement metric (lower RMSE is better)
            if rag_rmse is not None and baseline_rmse is not None:
                improvement = baseline_rmse - rag_rmse  # positive = RAG is better
            else:
                improvement = None

            results.append({
                'sample_idx': sample_idx,
                'rag_match': rag_match,
                'rag_rmse': rag_rmse,
                'baseline_match': baseline_match,
                'baseline_rmse': baseline_rmse,
                'improvement': improvement
            })

            if (sample_idx + 1) % 100 == 0:
                print(f"  Processed {sample_idx + 1}/{num_samples} samples")

        except Exception as e:
            print(f"  Error processing sample {sample_idx}: {e}")
            continue

    # Filter valid results
    valid_results = [r for r in results if r['improvement'] is not None]

    # Sort by improvement
    valid_results.sort(key=lambda x: x['improvement'], reverse=True)

    # Get top improved and non-improved samples
    top_improved = valid_results[:args.top_n]
    top_non_improved = valid_results[-args.top_n:]

    print(f"\nTop {args.top_n} improved samples (RAG better than baseline):")
    for r in top_improved:
        print(f"  Sample {r['sample_idx']}: improvement={r['improvement']:.4f}, "
              f"RAG RMSE={r['rag_rmse']:.4f}, baseline RMSE={r['baseline_rmse']:.4f}")

    print(f"\nTop {args.top_n} non-improved samples (RAG worse than baseline):")
    for r in top_non_improved:
        print(f"  Sample {r['sample_idx']}: improvement={r['improvement']:.4f}, "
              f"RAG RMSE={r['rag_rmse']:.4f}, baseline RMSE={r['baseline_rmse']:.4f}")

    # Save summary
    summary = {
        'top_improved': top_improved,
        'top_non_improved': top_non_improved,
        'all_results': results
    }
    summary_path = output_dir / 'comparison_summary.json'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nGenerating visualizations for selected samples...")

    # Generate visualizations for selected samples
    selected_samples = top_improved + top_non_improved

    for result in selected_samples:
        sample_idx = result['sample_idx']
        print(f"\nProcessing sample {sample_idx}...")

        category = 'improved' if result in top_improved else 'non_improved'
        sample_dir = output_dir / category / f'sample_{sample_idx:04d}'
        sample_dir.mkdir(parents=True, exist_ok=True)

        # Load structures
        rag_pred, gt = load_structures_from_pt(args.rag_pt, sample_idx, pred_eval_idx=0)
        baseline_pred, _ = load_structures_from_pt(args.baseline_pt, sample_idx, pred_eval_idx=0)

        # Get retrieved structures
        q = db_xrd_emb[sample_idx:sample_idx+1].copy()
        faiss.normalize_L2(q)
        search_k = min(index.ntotal, max(args.retrieval_topk + 5, 10))
        _, idx = index.search(q, k=search_k)

        retrieved_indices = []
        for cand in idx[0]:
            cand = int(cand)
            if cand == sample_idx:
                continue
            if cand in retrieved_indices:
                continue
            retrieved_indices.append(cand)
            if len(retrieved_indices) >= args.retrieval_topk:
                break

        retrieved_structs = []
        for ri in retrieved_indices:
            retr_frac = db['frac_coords'][ri].numpy()
            retr_types = db['atom_types'][ri].numpy()
            retr_lat_params = db['lattices'][ri].numpy()
            retr_lat_mat = lattice_params_to_matrix(retr_lat_params[:3], retr_lat_params[3:])
            retr_struct = build_structure_from_arrays(retr_frac, retr_types, retr_lat_mat)
            retrieved_structs.append(retr_struct)

        # Save CIF files
        if gt:
            gt.to(filename=str(sample_dir / 'gt.cif'))
        if rag_pred:
            rag_pred.to(filename=str(sample_dir / 'rag_generated.cif'))
        if baseline_pred:
            baseline_pred.to(filename=str(sample_dir / 'baseline_generated.cif'))
        for rank, retr_struct in enumerate(retrieved_structs, start=1):
            if retr_struct:
                retr_struct.to(filename=str(sample_dir / f'retrieved_rank{rank}.cif'))

        # Simulate XRD and plot
        if gt and rag_pred and baseline_pred and len(retrieved_structs) > 0 and retrieved_structs[0]:
            _, gt_int = simulate_xrd_from_structure(gt)
            _, rag_int = simulate_xrd_from_structure(rag_pred)
            _, baseline_int = simulate_xrd_from_structure(baseline_pred)
            _, retr_int = simulate_xrd_from_structure(retrieved_structs[0])

            if all(x is not None for x in [gt_int, rag_int, baseline_int, retr_int]):
                two_theta = np.linspace(10, 80, 750)

                # Main comparison plot
                plt.figure(figsize=(12, 7))
                plt.plot(two_theta, gt_int, label='Ground Truth', color='black', linewidth=1.5, alpha=0.9)
                plt.plot(two_theta, rag_int, label='RAG Generated', color='red', linewidth=1.2, alpha=0.75)
                plt.plot(two_theta, baseline_int, label='Baseline Generated', color='orange', linewidth=1.2, alpha=0.75)
                plt.plot(two_theta, retr_int, label='Retrieved Rank 1', color='blue', linewidth=1.2, alpha=0.75)
                plt.xlabel('2θ (degrees)', fontsize=12)
                plt.ylabel('Intensity (a.u.)', fontsize=12)
                title = f'PXRD Comparison - Sample {sample_idx}\n'
                title += f'RAG RMSE: {result["rag_rmse"]:.4f}, Baseline RMSE: {result["baseline_rmse"]:.4f}, '
                title += f'Improvement: {result["improvement"]:.4f}'
                plt.title(title, fontsize=13)
                plt.legend(fontsize=10)
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(sample_dir / 'comparison.png', dpi=150)
                plt.close()

                # Save individual plots for retrieved structures
                rank_dir = sample_dir / f'retrieval_top{args.retrieval_topk}_sim'
                rank_dir.mkdir(exist_ok=True)

                # Ground truth
                plt.figure(figsize=(10, 4))
                plt.plot(two_theta, gt_int, color='black', linewidth=1.4)
                plt.xlabel('2θ (degrees)', fontsize=11)
                plt.ylabel('Intensity (a.u.)', fontsize=11)
                plt.title(f'Ground Truth PXRD - Sample {sample_idx}', fontsize=12)
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(rank_dir / 'groundtruth.png', dpi=150)
                plt.close()

                # Retrieved structures
                for rank, retr_struct in enumerate(retrieved_structs, start=1):
                    if retr_struct is None:
                        continue
                    two_theta_r, retr_int_r = simulate_xrd_from_structure(retr_struct)
                    if retr_int_r is None:
                        continue
                    plt.figure(figsize=(10, 4))
                    plt.plot(two_theta_r, retr_int_r, color='blue', linewidth=1.3)
                    plt.xlabel('2θ (degrees)', fontsize=11)
                    plt.ylabel('Intensity (a.u.)', fontsize=11)
                    plt.title(f'Retrieved Rank {rank} PXRD - Sample {sample_idx}', fontsize=12)
                    plt.grid(alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(rank_dir / f'retrieved_rank{rank}.png', dpi=150)
                    plt.close()

                print(f"  Saved to {sample_dir}/")

        # Save match and RMSE info
        match_info = {
            'sample_idx': sample_idx,
            'rag': {
                'match': result['rag_match'],
                'rmse': result['rag_rmse']
            },
            'baseline': {
                'match': result['baseline_match'],
                'rmse': result['baseline_rmse']
            },
            'improvement': result['improvement']
        }
        with open(sample_dir / 'match_rmse.json', 'w') as f:
            json.dump(match_info, f, indent=2)

    print(f"\nDone. Results saved to {output_dir}/")


if __name__ == '__main__':
    main()
