import argparse
import json
import re
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
import torch
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Lattice, Structure


DEFAULT_SAMPLE_INDICES = [0, 1, 2, 3, 4]
MODEL_COLORS = [
    '#c44e52',
    '#dd8452',
    '#55a868',
    '#8172b2',
    '#64b5cd',
    '#937860',
    '#da8bc3',
    '#8c8c8c',
]


def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)



def _to_int_list(atom_types):
    arr = _to_numpy(atom_types).reshape(-1)
    return [int(z) for z in arr.tolist()]



def lattice_params_to_matrix(lengths, angles):
    """Convert lattice parameters (a,b,c,alpha,beta,gamma) to a 3x3 matrix."""
    a, b, c = _to_numpy(lengths).reshape(-1)[:3]
    alpha, beta, gamma = np.radians(_to_numpy(angles).reshape(-1)[:3])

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
        species = _to_int_list(atom_types)
        lattice = Lattice(_to_numpy(lattice_matrix))
        return Structure(lattice, species, _to_numpy(frac_coords), coords_are_cartesian=False)
    except Exception as exc:
        print(f"  Structure build failed: {exc}")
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
    except Exception as exc:
        print(f"  XRD simulation failed: {exc}")
        return None, None



def _sanitize_name(name: str) -> str:
    sanitized = re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('._-')
    return sanitized or 'model'



def _make_unique_names(names):
    counts = {}
    unique = []
    for name in names:
        base = _sanitize_name(name)
        count = counts.get(base, 0)
        unique_name = base if count == 0 else f"{base}_{count + 1}"
        counts[base] = count + 1
        unique.append(unique_name)
    return unique



def _infer_model_names(pt_paths):
    raw_names = []
    for pt_path in pt_paths:
        parent_name = pt_path.parent.name
        stem = pt_path.stem
        raw_names.append(parent_name if parent_name else stem)
    return _make_unique_names(raw_names)



def _resolve_pt_args(args):
    if args.pt_path is not None and args.pt_paths is not None:
        raise ValueError('Use either --pt_path or --pt_paths, not both.')
    if args.pt_path is None and args.pt_paths is None:
        raise ValueError('Provide --pt_path for single-model mode or --pt_paths for multi-model mode.')

    pt_paths = [Path(args.pt_path)] if args.pt_path is not None else [Path(p) for p in args.pt_paths]

    if args.model_names is not None:
        if len(args.model_names) != len(pt_paths):
            raise ValueError('--model_names must match the number of pt files.')
        model_names = _make_unique_names(args.model_names)
    else:
        model_names = _infer_model_names(pt_paths)

    return pt_paths, model_names



def load_prediction_data(pt_path: Path, pred_eval_idx: int):
    eval_data = torch.load(pt_path, map_location='cpu')

    pred_num_atoms_all = _to_numpy(eval_data['num_atoms'])
    has_eval_axis = pred_num_atoms_all.ndim >= 2
    if has_eval_axis:
        if pred_eval_idx < 0 or pred_eval_idx >= pred_num_atoms_all.shape[0]:
            raise IndexError(
                f'pred_eval_idx={pred_eval_idx} out of range [0, {pred_num_atoms_all.shape[0] - 1}] for {pt_path}'
            )
        pred_num_atoms = pred_num_atoms_all[pred_eval_idx].astype(np.int64)
    else:
        pred_num_atoms = pred_num_atoms_all.astype(np.int64)

    pred_frac_all = _to_numpy(eval_data['frac_coords'])
    pred_types_all = _to_numpy(eval_data['atom_types'])
    pred_lengths_all = _to_numpy(eval_data['lengths']) if 'lengths' in eval_data else None
    pred_angles_all = _to_numpy(eval_data['angles']) if 'angles' in eval_data else None
    pred_lattices_all = _to_numpy(eval_data['lattices']) if 'lattices' in eval_data else None

    if has_eval_axis:
        pred_frac_all = pred_frac_all[pred_eval_idx]
        pred_types_all = pred_types_all[pred_eval_idx]
        if pred_lengths_all is not None:
            pred_lengths_all = pred_lengths_all[pred_eval_idx]
        if pred_angles_all is not None:
            pred_angles_all = pred_angles_all[pred_eval_idx]
        if pred_lattices_all is not None:
            pred_lattices_all = pred_lattices_all[pred_eval_idx]

    offsets = np.zeros(len(pred_num_atoms), dtype=np.int64)
    if len(pred_num_atoms) > 1:
        offsets[1:] = np.cumsum(pred_num_atoms[:-1], dtype=np.int64)

    return {
        'pt_path': str(pt_path),
        'num_atoms': pred_num_atoms,
        'offsets': offsets,
        'frac_coords': pred_frac_all,
        'atom_types': pred_types_all,
        'lengths': pred_lengths_all,
        'angles': pred_angles_all,
        'lattices': pred_lattices_all,
    }



def _get_pred_lattice_matrix(model_data, sample_idx):
    if model_data['lengths'] is not None and model_data['angles'] is not None:
        return lattice_params_to_matrix(model_data['lengths'][sample_idx], model_data['angles'][sample_idx])

    if model_data['lattices'] is None:
        raise KeyError('Prediction file does not contain lengths/angles or lattices.')

    lattice_value = _to_numpy(model_data['lattices'][sample_idx])
    if lattice_value.shape == (3, 3):
        return lattice_value

    flat_value = lattice_value.reshape(-1)
    if flat_value.size == 6:
        return lattice_params_to_matrix(flat_value[:3], flat_value[3:])

    raise ValueError(f'Unsupported lattice shape {tuple(lattice_value.shape)} for sample {sample_idx}.')



def build_pred_structure(model_data, sample_idx):
    offset = int(model_data['offsets'][sample_idx])
    n_atoms = int(model_data['num_atoms'][sample_idx])
    frac_coords = model_data['frac_coords'][offset:offset + n_atoms]
    atom_types = model_data['atom_types'][offset:offset + n_atoms]
    lattice_matrix = _get_pred_lattice_matrix(model_data, sample_idx)
    return build_structure(frac_coords, atom_types, lattice_matrix)



def load_gt_structure(test_data, sample_idx):
    gt_sample = test_data[sample_idx]
    if 'graph_arrays' not in gt_sample:
        raise KeyError('Expected graph_arrays in test sample.')

    gt_frac, gt_types, gt_lengths, gt_angles, _ = gt_sample['graph_arrays']
    gt_lat_mat = lattice_params_to_matrix(gt_lengths, gt_angles)
    return build_structure(gt_frac, gt_types, gt_lat_mat)



def get_retrieved_structures(db, index, db_xrd_emb, sample_idx, retrieval_topk):
    q = db_xrd_emb[sample_idx:sample_idx + 1].copy()
    faiss.normalize_L2(q)
    search_k = min(index.ntotal, max(retrieval_topk + 5, 10))
    _, idx = index.search(q, k=search_k)

    retrieved_indices = []
    for cand in idx[0]:
        cand = int(cand)
        if cand == sample_idx:
            continue
        if cand in retrieved_indices:
            continue
        retrieved_indices.append(cand)
        if len(retrieved_indices) >= retrieval_topk:
            break

    retrieved_structs = []
    for ri in retrieved_indices:
        retr_frac = db['frac_coords'][ri].numpy()
        retr_types = db['atom_types'][ri].numpy()
        retr_lat_params = db['lattices'][ri].numpy()
        retr_lat_mat = lattice_params_to_matrix(retr_lat_params[:3], retr_lat_params[3:])
        retr_struct = build_structure(retr_frac, retr_types, retr_lat_mat)
        retrieved_structs.append(retr_struct)

    return retrieved_indices, retrieved_structs



def _save_retrieval_plots(sample_dir, sample_idx, retrieval_topk, gt_struct, retrieved_structs):
    rank_dir = sample_dir / f'retrieval_top{retrieval_topk}_sim'
    rank_dir.mkdir(exist_ok=True)

    if gt_struct is not None:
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



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default=None, help='Unused compatibility argument.')
    parser.add_argument('--pt_path', default=None, help='Single evaluation .pt file (backward-compatible mode).')
    parser.add_argument('--pt_paths', nargs='+', default=None, help='Two or more evaluation .pt files to compare.')
    parser.add_argument('--model_names', nargs='+', default=None, help='Optional names matching the pt file order.')
    parser.add_argument(
        '--selected_models',
        nargs='+',
        default=None,
        help='Subset of model names to render in plots. Default: all loaded models.',
    )
    parser.add_argument(
        '--retrieval_model',
        default=None,
        help='Model name treated as the RAG/reference model for retrieval alignment.',
    )
    parser.add_argument('--pred_eval_idx', type=int, default=0, help='Prediction eval index to load from each .pt.')
    parser.add_argument('--data_path', required=True, help='mp20 data directory')
    parser.add_argument('--retrieval_db', required=True, help='retrieval_db directory')
    parser.add_argument('--sample_indices', type=int, nargs='+', default=DEFAULT_SAMPLE_INDICES)
    parser.add_argument('--output_dir', default='pxrd_comparison')
    parser.add_argument('--retrieval_topk', type=int, default=3, help='Top-k retrieved structures to simulate')
    args = parser.parse_args()

    pt_paths, model_names = _resolve_pt_args(args)

    if len(pt_paths) > 1 and args.retrieval_model is None:
        raise ValueError('--retrieval_model is required when using multiple pt files.')

    selected_models = model_names if args.selected_models is None else args.selected_models
    invalid_models = [name for name in selected_models if name not in model_names]
    if invalid_models:
        raise ValueError(f'Unknown selected model(s): {invalid_models}. Available models: {model_names}')

    retrieval_model = args.retrieval_model or model_names[0]
    if retrieval_model not in model_names:
        raise ValueError(f'Unknown retrieval model: {retrieval_model}. Available models: {model_names}')

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print('Loading evaluation results...')
    model_data_by_name = {}
    for model_name, pt_path in zip(model_names, pt_paths):
        print(f'  {model_name}: {pt_path}')
        model_data_by_name[model_name] = load_prediction_data(pt_path, pred_eval_idx=args.pred_eval_idx)

    reference_num_samples = len(model_data_by_name[retrieval_model]['num_atoms'])
    for model_name, model_data in model_data_by_name.items():
        if len(model_data['num_atoms']) != reference_num_samples:
            raise ValueError(
                f'Model {model_name} has {len(model_data["num_atoms"])} samples, '
                f'but retrieval model {retrieval_model} has {reference_num_samples}.'
            )

    print('Loading test dataset...')
    test_data = torch.load(Path(args.data_path) / 'test.pt', map_location='cpu')
    if len(test_data) < reference_num_samples:
        raise ValueError(
            f'Test dataset only has {len(test_data)} samples, expected at least {reference_num_samples}.'
        )

    print('Loading retrieval database...')
    db = torch.load(Path(args.retrieval_db) / 'test' / 'data.pt', map_location='cpu')
    db_xrd_emb = db['xrd_embeddings'].numpy().astype(np.float32)
    faiss.normalize_L2(db_xrd_emb)
    index = faiss.IndexFlatIP(db_xrd_emb.shape[1])
    index.add(db_xrd_emb)
    if index.ntotal < reference_num_samples:
        raise ValueError(
            f'Retrieval DB only has {index.ntotal} test entries, expected at least {reference_num_samples}.'
        )

    sample_indices = sorted(set(int(idx) for idx in args.sample_indices))
    for sample_idx in sample_indices:
        if sample_idx < 0 or sample_idx >= reference_num_samples:
            raise IndexError(f'sample_idx={sample_idx} out of range [0, {reference_num_samples - 1}]')

    model_colors = {
        model_name: MODEL_COLORS[idx % len(MODEL_COLORS)]
        for idx, model_name in enumerate(selected_models)
    }

    run_info = {
        'models': {
            model_name: model_data_by_name[model_name]['pt_path']
            for model_name in model_names
        },
        'selected_models': selected_models,
        'retrieval_model': retrieval_model,
        'pred_eval_idx': args.pred_eval_idx,
        'sample_indices': sample_indices,
        'retrieval_topk': args.retrieval_topk,
    }
    with open(output_dir / 'run_info.json', 'w', encoding='utf-8') as f:
        json.dump(run_info, f, indent=2, ensure_ascii=False)

    for sample_idx in sample_indices:
        print(f'\nProcessing sample {sample_idx}...')
        sample_dir = output_dir / f'sample_{sample_idx:04d}'
        sample_dir.mkdir(exist_ok=True)

        gt_struct = load_gt_structure(test_data, sample_idx)

        pred_structs = {}
        for model_name in selected_models:
            pred_structs[model_name] = build_pred_structure(model_data_by_name[model_name], sample_idx)

        retrieved_indices, retrieved_structs = get_retrieved_structures(
            db=db,
            index=index,
            db_xrd_emb=db_xrd_emb,
            sample_idx=sample_idx,
            retrieval_topk=args.retrieval_topk,
        )

        if gt_struct is not None:
            gt_struct.to(filename=str(sample_dir / 'gt.cif'))

        for model_name, pred_struct in pred_structs.items():
            if pred_struct is None:
                continue
            safe_name = _sanitize_name(model_name)
            pred_struct.to(filename=str(sample_dir / f'{safe_name}_generated.cif'))
            if len(selected_models) == 1:
                pred_struct.to(filename=str(sample_dir / 'generated.cif'))

        for rank, retr_struct in enumerate(retrieved_structs, start=1):
            if retr_struct is None:
                continue
            retr_struct.to(filename=str(sample_dir / f'retrieved_rank{rank}.cif'))
            if rank == 1:
                retr_struct.to(filename=str(sample_dir / 'retrieved.cif'))

        two_theta = np.linspace(10, 80, 750)
        plotted_anything = False
        plt.figure(figsize=(11, 6))

        if gt_struct is not None:
            _, gt_int = simulate_xrd_from_structure(gt_struct)
            if gt_int is not None:
                plt.plot(two_theta, gt_int, label='Ground Truth', color='black', linewidth=1.6, alpha=0.9)
                plotted_anything = True

        comparison_info = {
            'sample_idx': sample_idx,
            'retrieval_model': retrieval_model,
            'retrieved_indices': retrieved_indices,
            'models': {},
        }

        for model_name in selected_models:
            pred_struct = pred_structs[model_name]
            if pred_struct is None:
                comparison_info['models'][model_name] = {
                    'pt_path': model_data_by_name[model_name]['pt_path'],
                    'generated_cif': None,
                }
                continue

            _, pred_int = simulate_xrd_from_structure(pred_struct)
            if pred_int is not None:
                plt.plot(
                    two_theta,
                    pred_int,
                    label=model_name,
                    color=model_colors[model_name],
                    linewidth=1.2,
                    alpha=0.8,
                )
                plotted_anything = True

            comparison_info['models'][model_name] = {
                'pt_path': model_data_by_name[model_name]['pt_path'],
                'generated_cif': f'{_sanitize_name(model_name)}_generated.cif',
            }

        retr_struct_rank1 = retrieved_structs[0] if retrieved_structs else None
        if retr_struct_rank1 is not None:
            _, retr_int = simulate_xrd_from_structure(retr_struct_rank1)
            if retr_int is not None:
                plt.plot(
                    two_theta,
                    retr_int,
                    label=f'Retrieved Rank 1 [{retrieval_model}]',
                    color='blue',
                    linewidth=1.2,
                    alpha=0.75,
                )
                plotted_anything = True

        if plotted_anything:
            plt.xlabel('2θ (degrees)', fontsize=12)
            plt.ylabel('Intensity (a.u.)', fontsize=12)
            plt.title(f'PXRD Comparison - Sample {sample_idx}', fontsize=14)
            plt.legend(fontsize=10)
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(sample_dir / 'comparison.png', dpi=150)
            plt.close()
            print(f'  Saved to {sample_dir}/')
        else:
            plt.close()
            print('  Nothing could be plotted for this sample')

        _save_retrieval_plots(
            sample_dir=sample_dir,
            sample_idx=sample_idx,
            retrieval_topk=args.retrieval_topk,
            gt_struct=gt_struct,
            retrieved_structs=retrieved_structs,
        )

        with open(sample_dir / 'comparison_info.json', 'w', encoding='utf-8') as f:
            json.dump(comparison_info, f, indent=2, ensure_ascii=False)

    print(f'\nDone. Results saved to {output_dir}/')


if __name__ == '__main__':
    main()
