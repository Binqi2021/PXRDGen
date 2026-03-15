"""
Build retrieval database for RAG.

FAISS index is built on structure embeddings (from CL encoder_struc).
Query at runtime uses XRD embeddings (from CL encoder_xrd) for cross-modal retrieval.
Encoder weights are frozen — the same CL checkpoint is used at build time and train time
to keep query embeddings aligned with the database.

Builds separate databases per split under one parent directory:
  retrieval_db/
    train/   — used during training (with self-exclusion by mp_id)
    valid/   — for retrieval quality analysis
    test/    — for retrieval quality analysis

Each sub-directory contains:
  faiss_index.bin  : IndexFlatIP on L2-normalized structure embeddings
  data.pt          : all per-sample data (embeddings, lattices, coords, etc.)
  metadata.json    : build config, normalization stats

Usage:
    cd code/xrd2struc
    python scripts/build_retrieval_db.py \
        --data_path ../../data/mp20 \
        --cl_ckpt ../../data/outs/CL/T_t_0_05/last_one.ckpt \
        --output_dir retrieval_db \
        --splits train valid test \
        --batch_size 64
"""

import argparse
import json
import sys
import os
from pathlib import Path
from datetime import datetime

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../CL'))

from app.model.encoder_xrd import xrd_encoder_T, xrd_encoder_CNN
from app.model.encoder_struc import struc_encoder


def load_cl_encoders(ckpt_path, device):
    """Load CL checkpoint and return (encoder_xrd, encoder_struc) in eval mode."""
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = ckpt['state_dict']
    hp = ckpt['hyper_parameters']

    # Determine XRD encoder type from checkpoint weights
    xrd_sd = {k.replace('encoder_xrd.', ''): v for k, v in sd.items() if k.startswith('encoder_xrd.')}
    if 'transformer_encoder_layer.self_attn.in_proj_weight' in xrd_sd or \
       'transformer_encoder.layers.0.self_attn.in_proj_weight' in xrd_sd:
        encoder_xrd = xrd_encoder_T(
            hidden_size=hp['encoder_xrd'].get('hidden_size', 128),
            num_layers=hp['encoder_xrd'].get('num_layers', 4),
            num_heads=hp['encoder_xrd'].get('num_heads', 4),
            dropout=hp['encoder_xrd'].get('dropout', 0.1),
            latent_size=hp['encoder_xrd'].get('latent_size', 256),
        )
        encoder_type = 'Transformer'
    else:
        encoder_xrd = xrd_encoder_CNN()
        encoder_type = 'CNN'

    encoder_xrd.load_state_dict(xrd_sd)
    encoder_xrd.to(device).eval()

    struc_sd = {k.replace('encoder_struc.', ''): v for k, v in sd.items() if k.startswith('encoder_struc.')}
    enc_struc = struc_encoder()
    enc_struc.load_state_dict(struc_sd)
    enc_struc.to(device).eval()

    print(f"Loaded CL encoders ({encoder_type} XRD encoder)")
    return encoder_xrd, enc_struc, encoder_type


def make_batch(raw_data_list, indices):
    """Create a PyG batch from raw data dicts by index."""
    data_list = []
    for idx in indices:
        d = raw_data_list[idx]
        frac_coords, atom_types, lengths, angles, num_atoms = d['graph_arrays']
        xrd_array = d['xrd_array']
        data_list.append(Data(
            frac_coords=torch.Tensor(frac_coords),
            atom_types=torch.LongTensor(atom_types),
            lengths=torch.Tensor(lengths).view(1, -1),
            angles=torch.Tensor(angles).view(1, -1),
            num_atoms=num_atoms,
            num_nodes=num_atoms,
            xrd_array=torch.Tensor(xrd_array[:-1]).view(1, -1),
        ))
    return Batch.from_data_list(data_list)


@torch.no_grad()
def encode_all(raw_data, encoder_xrd, enc_struc, device, batch_size=64):
    """Encode all samples, return (xrd_embs, struc_embs) as L2-normalized numpy."""
    N = len(raw_data)
    xrd_embs, struc_embs = [], []

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch = make_batch(raw_data, range(start, end)).to(device)

        xrd_emb = F.normalize(encoder_xrd(batch.xrd_array), dim=-1)
        struc_emb = F.normalize(enc_struc(batch), dim=-1)

        xrd_embs.append(xrd_emb.cpu().numpy())
        struc_embs.append(struc_emb.cpu().numpy())

        if (start // batch_size) % 50 == 0:
            print(f"    {end}/{N}")

    return np.concatenate(xrd_embs), np.concatenate(struc_embs)


def build_split_db(split_name, raw_data, xrd_embs, struc_embs, output_dir, cl_ckpt, encoder_type, data_path):
    """Build and save one split's retrieval database."""
    N = len(raw_data)
    split_dir = Path(output_dir) / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    # Collect per-sample data
    mp_ids, frac_coords_list, atom_types_list = [], [], []
    lengths_list, angles_list, num_atoms_list = [], [], []

    for d in raw_data:
        fc, at, le, an, na = d['graph_arrays']
        mp_ids.append(d['mp_id'])
        frac_coords_list.append(torch.Tensor(fc))
        atom_types_list.append(torch.LongTensor(at))
        lengths_list.append(le)
        angles_list.append(an)
        num_atoms_list.append(na)

    # Raw lattices (unnormalized) — let the model decide how to normalize
    lengths_arr = np.array(lengths_list, dtype=np.float32)
    angles_arr = np.array(angles_list, dtype=np.float32)
    lattices_raw = np.concatenate([lengths_arr, angles_arr], axis=1)  # (N, 6)

    # Compute stats for metadata (consumers can use these if needed)
    lattice_mean = lattices_raw.mean(axis=0)
    lattice_std = lattices_raw.std(axis=0)
    lattice_std[lattice_std < 1e-8] = 1.0

    # FAISS index on structure embeddings
    struc_embs = struc_embs.astype('float32')
    xrd_embs = xrd_embs.astype('float32')
    dim = struc_embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(struc_embs)

    # Save
    faiss.write_index(index, str(split_dir / 'faiss_index.bin'))

    torch.save({
        'struc_embeddings': torch.from_numpy(struc_embs),
        'xrd_embeddings': torch.from_numpy(xrd_embs),
        'lattices': torch.from_numpy(lattices_raw),
        'num_atoms': torch.tensor(num_atoms_list, dtype=torch.long),
        'frac_coords': frac_coords_list,
        'atom_types': atom_types_list,
        'mp_ids': mp_ids,
    }, split_dir / 'data.pt')

    metadata = {
        'split': split_name,
        'index_on': 'structure_embedding',
        'embedding_dim': dim,
        'num_samples': N,
        'lattice_mean': lattice_mean.tolist(),
        'lattice_std': lattice_std.tolist(),
        'cl_ckpt': os.path.abspath(cl_ckpt),
        'encoder_type': encoder_type,
        'data_path': os.path.abspath(data_path),
        'build_time': datetime.now().isoformat(),
    }
    with open(split_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    # Sanity check: top-1 self-retrieval (xrd query -> struc index)
    n_check = min(100, N)
    query = xrd_embs[:n_check].copy()  # already L2-normalized from encode_all
    _, top1_indices = index.search(query, 1)
    self_hit = np.sum(top1_indices[:, 0] == np.arange(n_check))
    print(f"  {split_name}/  ({N} samples, dim={dim}, self-hit@1={self_hit}/{n_check})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--cl_ckpt', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='retrieval_db')
    parser.add_argument('--splits', nargs='+', default=['train', 'valid', 'test'])
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    encoder_xrd, enc_struc, encoder_type = load_cl_encoders(args.cl_ckpt, device)

    for split in args.splits:
        print(f"\n=== Building {split} ===")
        path = os.path.join(args.data_path, f'{split}.pt')
        raw_data = torch.load(path)
        print(f"  Loaded {len(raw_data)} samples")

        print(f"  Encoding...")
        xrd_embs, struc_embs = encode_all(
            raw_data, encoder_xrd, enc_struc, device, args.batch_size
        )

        build_split_db(
            split, raw_data, xrd_embs, struc_embs,
            args.output_dir, args.cl_ckpt, encoder_type, args.data_path
        )

    print(f"\nDone. All databases saved under {args.output_dir}/")


if __name__ == '__main__':
    main()
