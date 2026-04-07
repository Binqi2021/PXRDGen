"""
Precompute retrieval cache for RAG training.

Since the XRD encoder is frozen, retrieval results are deterministic for each
training sample. This script precomputes top-K results (with self-exclusion)
and saves them as a lookup table keyed by mp_id.

At training time, the model skips FAISS search entirely and does a dict lookup.

Usage:
    cd code/xrd2struc
    python scripts/precompute_retrieval.py \
        --db_path retrieval_db/train \
        --k 10 \
        --output retrieval_db/train/cache_k10.pt
"""

import argparse
import sys
import os
import json

import faiss
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--db_path', type=str, required=True)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    faiss.omp_set_num_threads(4)

    db_path = args.db_path
    k = args.k
    output = args.output or os.path.join(db_path, f'cache_k{k}.pt')

    # Load DB
    data = torch.load(os.path.join(db_path, 'data.pt'), map_location='cpu')
    index = faiss.read_index(os.path.join(db_path, 'faiss_index.bin'))

    xrd_embs = data['xrd_embeddings'].numpy().astype('float32')
    struc_embs = data['struc_embeddings'].numpy().astype('float32')
    mp_ids = data['mp_ids']
    N = len(mp_ids)

    print(f"DB: {db_path} ({N} samples, dim={xrd_embs.shape[1]})")
    print(f"Precomputing top-{k} with self-exclusion...")

    # Search with buffer for exclusion
    k_buffer = k + 10
    batch_size = 1024

    all_struc_embs = np.zeros((N, k, struc_embs.shape[1]), dtype=np.float32)
    all_sims = np.full((N, k), -1e9, dtype=np.float32)
    all_indices = np.zeros((N, k), dtype=np.int64)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        queries = xrd_embs[start:end]
        D, I = index.search(queries, k_buffer)

        for b in range(end - start):
            global_idx = start + b
            mp_to_exclude = mp_ids[global_idx]
            kept = 0
            for j in range(k_buffer):
                idx = I[b, j]
                if mp_ids[idx] == mp_to_exclude:
                    continue
                all_struc_embs[global_idx, kept] = struc_embs[idx]
                all_sims[global_idx, kept] = D[b, j]
                all_indices[global_idx, kept] = idx
                kept += 1
                if kept == k:
                    break
            # Pad if needed
            if kept < k:
                for fill in range(kept, k):
                    if kept > 0:
                        all_struc_embs[global_idx, fill] = all_struc_embs[global_idx, kept - 1]
                        all_indices[global_idx, fill] = all_indices[global_idx, kept - 1]

        if (start // batch_size) % 5 == 0:
            print(f"  {end}/{N}")

    # Build mp_id -> index mapping
    mp_id_to_idx = {mp: i for i, mp in enumerate(mp_ids)}

    cache = {
        'struc_embs': torch.from_numpy(all_struc_embs),  # (N, K, D)
        'sims': torch.from_numpy(all_sims),               # (N, K)
        'indices': torch.from_numpy(all_indices),         # (N, K)
        'mp_id_to_idx': mp_id_to_idx,
        'k': k,
    }

    output_dir = os.path.dirname(output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    torch.save(cache, output)
    print(f"Saved cache to {output}")
    print(f"  struc_embs: {cache['struc_embs'].shape}")
    print(f"  sims: {cache['sims'].shape}")
    print(f"  indices: {cache['indices'].shape}")
    print(f"  mean top1 sim: {all_sims[:, 0].mean():.4f}")


if __name__ == '__main__':
    main()
