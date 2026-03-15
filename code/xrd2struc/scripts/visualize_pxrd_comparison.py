import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from pymatgen.core import Structure, Lattice
from pymatgen.analysis.diffraction.xrd import XRDCalculator
import faiss
import sys
sys.path.append('.')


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


def build_structure(frac_coords, atom_types, lattice_matrix):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--pt_path', required=True, help='Evaluation .pt file')
    parser.add_argument('--data_path', required=True, help='mp20 data directory')
    parser.add_argument('--retrieval_db', required=True, help='retrieval_db directory')
    parser.add_argument('--sample_indices', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--output_dir', default='pxrd_comparison')
    parser.add_argument('--retrieval_topk', type=int, default=3, help='Top-k retrieved structures to simulate')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading evaluation results...")
    eval_data = torch.load(args.pt_path, map_location='cpu')
    pred_frac_coords = eval_data['frac_coords'][0]
    pred_atom_types = eval_data['atom_types'][0]
    pred_lattices = eval_data['lattices'][0]
    pred_num_atoms = eval_data['num_atoms'][0]

    print("Loading test dataset...")
    test_data = torch.load(Path(args.data_path) / 'test.pt', map_location='cpu')

    print("Loading retrieval database...")
    db = torch.load(Path(args.retrieval_db) / 'test' / 'data.pt', map_location='cpu')
    db_xrd_emb = db['xrd_embeddings'].numpy().astype(np.float32)
    faiss.normalize_L2(db_xrd_emb)
    index = faiss.IndexFlatIP(db_xrd_emb.shape[1])
    index.add(db_xrd_emb)

    # Process samples
    atom_offset = 0
    for sample_idx in range(int(pred_num_atoms.shape[0])):
        n = int(pred_num_atoms[sample_idx])

        if sample_idx in args.sample_indices:
            print(f"\nProcessing sample {sample_idx}...")
            sample_dir = output_dir / f'sample_{sample_idx:04d}'
            sample_dir.mkdir(exist_ok=True)

            # 1. Ground truth structure
            gt_sample = test_data[sample_idx]
            gt_frac, gt_types, gt_lengths, gt_angles, _ = gt_sample['graph_arrays']
            gt_lat_mat = lattice_params_to_matrix(gt_lengths, gt_angles)
            gt_struct = build_structure(gt_frac, gt_types, gt_lat_mat)

            # 2. Predicted structure
            pred_frac = pred_frac_coords[atom_offset:atom_offset + n].numpy()
            pred_types = pred_atom_types[atom_offset:atom_offset + n].numpy()
            pred_lat_mat = pred_lattices[sample_idx].numpy()
            pred_struct = build_structure(pred_frac, pred_types, pred_lat_mat)

            # 3. Retrieved structures (top-k, skipping self-match)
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
                retr_struct = build_structure(retr_frac, retr_types, retr_lat_mat)
                retrieved_structs.append(retr_struct)

            # Save CIF files
            if gt_struct:
                gt_struct.to(filename=str(sample_dir / 'gt.cif'))
            if pred_struct:
                pred_struct.to(filename=str(sample_dir / 'generated.cif'))
            if len(retrieved_structs) > 0 and retrieved_structs[0]:
                retrieved_structs[0].to(filename=str(sample_dir / 'retrieved.cif'))
            for rank, retr_struct in enumerate(retrieved_structs, start=1):
                if retr_struct:
                    retr_struct.to(filename=str(sample_dir / f'retrieved_rank{rank}.cif'))

            # Simulate XRD and plot
            retr_struct_rank1 = retrieved_structs[0] if len(retrieved_structs) > 0 else None
            if gt_struct and pred_struct and retr_struct_rank1:
                _, gt_int = simulate_xrd_from_structure(gt_struct)
                _, pred_int = simulate_xrd_from_structure(pred_struct)
                _, retr_int = simulate_xrd_from_structure(retr_struct_rank1)

                if gt_int is not None and pred_int is not None and retr_int is not None:
                    two_theta = np.linspace(10, 80, 750)
                    plt.figure(figsize=(10, 6))
                    plt.plot(two_theta, gt_int, label='Ground Truth', color='black', linewidth=1.5, alpha=0.9)
                    plt.plot(two_theta, pred_int, label='Generated', color='red', linewidth=1.2, alpha=0.75)
                    plt.plot(two_theta, retr_int, label='Retrieved', color='blue', linewidth=1.2, alpha=0.75)
                    plt.xlabel('2θ (degrees)', fontsize=12)
                    plt.ylabel('Intensity (a.u.)', fontsize=12)
                    plt.title(f'PXRD Comparison - Sample {sample_idx}', fontsize=14)
                    plt.legend(fontsize=11)
                    plt.grid(alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(sample_dir / 'comparison.png', dpi=150)
                    plt.close()
                    print(f"  Saved to {sample_dir}/")
                else:
                    print(f"  XRD simulation failed")
            else:
                print(f"  Structure build failed")

            # Save individual simulations for retrieved top-k + ground truth in a separate folder
            rank_dir = sample_dir / f'retrieval_top{args.retrieval_topk}_sim'
            rank_dir.mkdir(exist_ok=True)
            if gt_struct:
                two_theta, gt_int = simulate_xrd_from_structure(gt_struct)
                if gt_int is not None:
                    plt.figure(figsize=(10, 4))
                    plt.plot(two_theta, gt_int, color='black', linewidth=1.4)
                    plt.xlabel('2θ (degrees)', fontsize=11)
                    plt.ylabel('Intensity (a.u.)', fontsize=11)
                    plt.title(f'Ground Truth PXRD - Sample {sample_idx}', fontsize=12)
                    plt.grid(alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(rank_dir / 'groundtruth.png', dpi=150)
                    plt.close()

            for rank, retr_struct in enumerate(retrieved_structs, start=1):
                if retr_struct is None:
                    continue
                two_theta, retr_int = simulate_xrd_from_structure(retr_struct)
                if retr_int is None:
                    continue
                plt.figure(figsize=(10, 4))
                plt.plot(two_theta, retr_int, color='blue', linewidth=1.3)
                plt.xlabel('2θ (degrees)', fontsize=11)
                plt.ylabel('Intensity (a.u.)', fontsize=11)
                plt.title(f'Retrieved Rank {rank} PXRD - Sample {sample_idx}', fontsize=12)
                plt.grid(alpha=0.3)
                plt.tight_layout()
                plt.savefig(rank_dir / f'retrieved_rank{rank}.png', dpi=150)
                plt.close()

        atom_offset += n

    print(f"\nDone. Results saved to {output_dir}/")


if __name__ == '__main__':
    main()
