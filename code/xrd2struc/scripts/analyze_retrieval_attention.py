import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.append('.')

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch_geometric.data import Batch

from checkpoint_utils import add_checkpoint_args, get_checkpoint_selector, resolve_checkpoint
from pxrdgen.model.flow_shift_align import CSPFlow, CSPFlowRAG


def load_model(model_path: Path, ckpt_selector='best', oracle: bool = False):
    cfg = OmegaConf.load(model_path / '.hydra' / 'config.yaml')
    default_workpath = model_path.parent.parent
    workpath = Path(os.environ.get('PXRDGEN_WORKPATH', str(default_workpath)))
    if not (workpath / 'pre_ckpt').exists() and (default_workpath / 'pre_ckpt').exists():
        workpath = default_workpath
    OmegaConf.update(cfg, 'workpath', str(workpath), merge=True)

    ckpt_path = resolve_checkpoint(model_path, ckpt_selector)
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)

    if oracle:
        model_cfg['oracle_train_mode'] = False
        model_cfg['oracle_valid_mode'] = False
        model_cfg['oracle_test_mode'] = True
        model_cfg['oracle_test_db_path'] = str(Path(workpath) / 'retrieval_db' / 'test')

    orig_torch_load = torch.load

    def cpu_torch_load(*args, **kwargs):
        kwargs.setdefault('map_location', 'cpu')
        return orig_torch_load(*args, **kwargs)

    torch.load = cpu_torch_load
    try:
        target = model_cfg.get('_target_', '')
        if 'CSPFlowRAG' in target:
            model = CSPFlowRAG.load_from_checkpoint(str(ckpt_path), **model_cfg)
        else:
            model = CSPFlow.load_from_checkpoint(str(ckpt_path), **model_cfg)
    finally:
        torch.load = orig_torch_load

    model.eval()
    return model, cfg, ckpt_path


def resolve_sample_indices(args):
    if args.sample_indices:
        return sorted(set(int(x) for x in args.sample_indices))

    if args.results_dir is None:
        raise ValueError('Provide --sample_indices or --results_dir.')

    run_info_path = Path(args.results_dir) / 'run_info.json'
    if not run_info_path.exists():
        raise FileNotFoundError(f'run_info.json not found under {args.results_dir}')

    with open(run_info_path, 'r', encoding='utf-8') as f:
        run_info = json.load(f)

    if 'sample_indices' not in run_info:
        raise KeyError(f'sample_indices missing in {run_info_path}')

    return sorted(set(int(x) for x in run_info['sample_indices']))


def build_selected_batch(input_data_batch, sample_indices):
    data_list = input_data_batch.to_data_list()
    max_idx = len(data_list) - 1
    for idx in sample_indices:
        if idx < 0 or idx > max_idx:
            raise IndexError(f'sample_idx={idx} out of range [0, {max_idx}]')
    selected = [data_list[idx] for idx in sample_indices]
    return Batch.from_data_list(selected)


def compute_attention_details(model, batch):
    batch = batch.to(model.device)

    with torch.no_grad():
        _, aux, retrieval = model._encode_and_fuse(batch, exclude=False, return_retrieval=True)

    return {
        'indices': retrieval['indices'].detach().cpu(),
        'sims': retrieval['sims'].detach().cpu(),
        'attn_weights': aux['attn_weights'].detach().cpu(),
        'gate': aux['gate'].detach().cpu(),
        'top1_sim': aux['top1_sim'].detach().cpu(),
        'mean_sim': aux['mean_sim'].detach().cpu(),
        'sim_gap': aux['sim_gap'].detach().cpu(),
        'attn_entropy': aux['attn_entropy'].detach().cpu(),
        'attn_top1_weight': aux['attn_top1_weight'].detach().cpu(),
        'retrieval_delta_norm': aux['retrieval_delta_norm'].detach().cpu(),
        'fused_shift_norm': aux['fused_shift_norm'].detach().cpu(),
        'retrieval_stage': retrieval['stage'],
        'use_oracle': retrieval['use_oracle'],
    }


def summarize_rank_counts(per_sample, top1_threshold):
    rank_counts = {1: 0, 2: 0, 3: 0}
    near_one_counts = {1: 0, 2: 0, 3: 0}

    for item in per_sample:
        rank = item['most_confident_rank']
        rank_counts[rank] = rank_counts.get(rank, 0) + 1
        if item['attn_top1_weight'] >= top1_threshold:
            near_one_counts[rank] = near_one_counts.get(rank, 0) + 1

    total = len(per_sample)
    rank_fractions = {str(k): (rank_counts.get(k, 0) / total if total else 0.0) for k in sorted(rank_counts)}
    return rank_counts, rank_fractions, near_one_counts


def write_csv(csv_path: Path, per_sample):
    fieldnames = [
        'sample_idx',
        'most_confident_rank',
        'attn_top1_weight',
        'gate',
        'attn_entropy',
        'top1_sim',
        'mean_sim',
        'sim_gap',
        'retrieval_delta_norm',
        'fused_shift_norm',
        'retrieved_idx_rank1',
        'retrieved_idx_rank2',
        'retrieved_idx_rank3',
        'retrieved_mp_id_rank1',
        'retrieved_mp_id_rank2',
        'retrieved_mp_id_rank3',
        'attn_weight_rank1',
        'attn_weight_rank2',
        'attn_weight_rank3',
        'sim_rank1',
        'sim_rank2',
        'sim_rank3',
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in per_sample:
            row = {
                'sample_idx': item['sample_idx'],
                'most_confident_rank': item['most_confident_rank'],
                'attn_top1_weight': item['attn_top1_weight'],
                'gate': item['gate'],
                'attn_entropy': item['attn_entropy'],
                'top1_sim': item['top1_sim'],
                'mean_sim': item['mean_sim'],
                'sim_gap': item['sim_gap'],
                'retrieval_delta_norm': item['retrieval_delta_norm'],
                'fused_shift_norm': item['fused_shift_norm'],
            }
            for rank in range(1, 4):
                idx_key = f'retrieved_idx_rank{rank}'
                mp_key = f'retrieved_mp_id_rank{rank}'
                attn_key = f'attn_weight_rank{rank}'
                sim_key = f'sim_rank{rank}'
                if rank <= len(item['retrieval']):
                    retr = item['retrieval'][rank - 1]
                    row[idx_key] = retr['db_index']
                    row[mp_key] = retr['mp_id']
                    row[attn_key] = retr['attn_weight']
                    row[sim_key] = retr['similarity']
                else:
                    row[idx_key] = ''
                    row[mp_key] = ''
                    row[attn_key] = ''
                    row[sim_key] = ''
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description='Analyze which retrieved top-k item the RAG model attends to most.')
    parser.add_argument('--pt_path', required=True, type=Path, help='RAG evaluation .pt file containing input_data_batch')
    parser.add_argument('--model_path', default=None, type=Path, help='Model directory with .hydra config and checkpoints')
    add_checkpoint_args(parser, default=None)
    parser.add_argument('--results_dir', default=None, type=Path, help='Optional results dir containing run_info.json for sample_indices')
    parser.add_argument('--sample_indices', nargs='+', type=int, default=None, help='Optional explicit sample indices')
    parser.add_argument('--top1_threshold', default=0.999, type=float, help='Threshold for counting near-one top1 attention')
    parser.add_argument('--output_json', default=None, type=Path, help='Optional output JSON path')
    parser.add_argument('--output_csv', default=None, type=Path, help='Optional output CSV path')
    args = parser.parse_args()

    pt_path = args.pt_path
    if not pt_path.exists():
        raise FileNotFoundError(f'pt_path not found: {pt_path}')

    model_path = args.model_path or pt_path.parent
    if not model_path.exists():
        raise FileNotFoundError(f'model_path not found: {model_path}')

    sample_indices = resolve_sample_indices(args)

    saved = torch.load(pt_path, map_location='cpu')
    if 'input_data_batch' not in saved:
        raise KeyError(f'input_data_batch missing in {pt_path}')

    default_selector = saved.get('checkpoint_path') or saved.get('checkpoint_selector') or 'best'
    ckpt_selector = get_checkpoint_selector(args, default=default_selector)

    model, cfg, ckpt_path = load_model(model_path, ckpt_selector=ckpt_selector, oracle=False)
    if not hasattr(model, 'retriever') or not hasattr(model, 'retrieval_fusion'):
        raise TypeError(f'Model loaded from {model_path} is not a RAG model with retrieval fusion')

    selected_batch = build_selected_batch(saved['input_data_batch'], sample_indices)
    details = compute_attention_details(model, selected_batch)

    retriever_mp_ids = model.retriever.mp_ids
    indices = details['indices'].tolist()
    sims = details['sims'].tolist()
    attn_weights = details['attn_weights'].tolist()

    per_sample = []
    for row_idx, sample_idx in enumerate(sample_indices):
        weights = [float(x) for x in attn_weights[row_idx]]
        sims_row = [float(x) for x in sims[row_idx]]
        idx_row = [int(x) for x in indices[row_idx]]
        most_confident_rank = int(max(range(len(weights)), key=lambda i: weights[i])) + 1

        retrieval = []
        for rank_idx, (db_index, sim_value, attn_value) in enumerate(zip(idx_row, sims_row, weights), start=1):
            mp_id = retriever_mp_ids[db_index] if db_index >= 0 else None
            retrieval.append({
                'rank': rank_idx,
                'db_index': db_index,
                'mp_id': mp_id,
                'similarity': sim_value,
                'attn_weight': attn_value,
            })

        per_sample.append({
            'sample_idx': sample_idx,
            'most_confident_rank': most_confident_rank,
            'attn_top1_weight': float(details['attn_top1_weight'][row_idx].item()),
            'gate': float(details['gate'][row_idx].item()),
            'attn_entropy': float(details['attn_entropy'][row_idx].item()),
            'top1_sim': float(details['top1_sim'][row_idx].item()),
            'mean_sim': float(details['mean_sim'][row_idx].item()),
            'sim_gap': float(details['sim_gap'][row_idx].item()),
            'retrieval_delta_norm': float(details['retrieval_delta_norm'][row_idx].item()),
            'fused_shift_norm': float(details['fused_shift_norm'][row_idx].item()),
            'retrieval': retrieval,
        })

    rank_counts, rank_fractions, near_one_counts = summarize_rank_counts(per_sample, args.top1_threshold)

    summary = {
        'pt_path': str(pt_path),
        'model_path': str(model_path),
        'checkpoint_path': str(ckpt_path),
        'checkpoint_selector': ckpt_selector,
        'retrieval_db_path': str(model.hparams.retrieval_db_path),
        'retrieval_k': int(model.hparams.retrieval_k),
        'retrieval_stage': details['retrieval_stage'],
        'use_oracle': bool(details['use_oracle']),
        'sample_indices': sample_indices,
        'num_samples': len(sample_indices),
        'top1_threshold': args.top1_threshold,
        'most_confident_rank_counts': rank_counts,
        'most_confident_rank_fractions': rank_fractions,
        'near_one_top1_weight_counts_by_rank': near_one_counts,
        'near_one_top1_weight_total': int(sum(item['attn_top1_weight'] >= args.top1_threshold for item in per_sample)),
        'per_sample': per_sample,
    }

    output_json = args.output_json
    if output_json is None:
        if args.results_dir is not None:
            output_json = args.results_dir / 'retrieval_attention_stats.json'
        else:
            output_json = model_path / 'retrieval_attention_stats.json'
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    output_csv = args.output_csv
    if output_csv is None:
        if args.results_dir is not None:
            output_csv = args.results_dir / 'retrieval_attention_stats.csv'
        else:
            output_csv = model_path / 'retrieval_attention_stats.csv'
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output_csv, per_sample)

    print(f'Loaded checkpoint: {ckpt_path}')
    print(f'Retrieval DB: {model.hparams.retrieval_db_path}')
    print(f'Analyzed samples: {sample_indices}')
    print('Most confident rank counts:')
    for rank in sorted(rank_counts):
        print(f'  rank{rank}: {rank_counts[rank]} ({rank_fractions[str(rank)]:.1%})')
    print(f'Near-one top1 attention (>= {args.top1_threshold}): {summary["near_one_top1_weight_total"]}/{len(sample_indices)}')
    print(f'Saved JSON to: {output_json}')
    print(f'Saved CSV to: {output_csv}')


if __name__ == '__main__':
    main()
