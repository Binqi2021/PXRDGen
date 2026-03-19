"""
XRD Retriever — retrieves similar structures from pre-built FAISS database.

FAISS index is built on structure embeddings. Query uses XRD embeddings
for cross-modal retrieval (leveraging CL alignment).
Self-exclusion by mp_id during training.
"""
import torch
import faiss
import numpy as np
from pathlib import Path
import json


class XRDRetriever:

    def __init__(self, db_path, k=1):
        self.db_path = Path(db_path)
        self.k = k

        with open(self.db_path / 'metadata.json', 'r') as f:
            self.metadata = json.load(f)

        self.index = faiss.read_index(str(self.db_path / 'faiss_index.bin'))

        data = torch.load(self.db_path / 'data.pt', map_location='cpu')
        self.struc_embeddings = data['struc_embeddings'].numpy().copy()  # (N, D)
        self.lattices = data['lattices'].numpy().copy()                    # (N, 6) raw
        self.num_atoms = data['num_atoms']                        # (N,) tensor
        self.frac_coords = data['frac_coords']                    # list of (n_i, 3)
        self.atom_types = data['atom_types']                      # list of (n_i,)
        self.mp_ids = data['mp_ids']                              # list of str

        N = self.metadata['num_samples']
        D = self.metadata['embedding_dim']
        print(f"Retriever loaded: {self.db_path} ({N} samples, dim={D}, k={k})")

        # Lazy-built index for oracle lookups
        self._mp_id_to_idx = None

        # Precomputed retrieval cache (loaded on demand)
        self._cache = None

    def load_cache(self, cache_path):
        """Load precomputed retrieval cache to skip FAISS at training time."""
        self._cache = torch.load(cache_path, map_location='cpu')
        print(f"Retrieval cache loaded: {cache_path} "
              f"({len(self._cache['mp_id_to_idx'])} entries, k={self._cache['k']})")

    def lookup_cache(self, mp_ids):
        """Look up precomputed retrieval results by mp_id.

        Args:
            mp_ids: list of str, length B
        Returns:
            struc_embs: (B, K, D) tensor
            sims: (B, K) tensor
        """
        indices = [self._cache['mp_id_to_idx'][mp] for mp in mp_ids]
        return (
            self._cache['struc_embs'][indices],
            self._cache['sims'][indices],
        )

    def retrieve(self, query_embedding):
        """
        Retrieve Top-K nearest structures.

        Args:
            query_embedding: (B, D) tensor — L2-normalized XRD embeddings
        Returns:
            struc_embs: (B, K, D) CPU tensor
            similarities: (B, K) CPU tensor
            indices: (B, K) CPU tensor
        """
        query_np = query_embedding.detach().cpu().numpy().astype('float32')
        distances, indices = self.index.search(query_np, self.k)
        struc_embs = self.struc_embeddings[indices]  # (B, K, D)

        return (
            torch.from_numpy(struc_embs).float(),
            torch.from_numpy(distances).float(),
            torch.from_numpy(indices).long(),
        )

    def retrieve_with_exclusion(self, query_embedding, exclude_mp_ids):
        """
        Retrieve Top-K, excluding specified mp_ids (self-exclusion during training).

        Args:
            query_embedding: (B, D) tensor
            exclude_mp_ids: list of str, length B
        Returns:
            struc_embs: (B, K, D) CPU tensor
            similarities: (B, K) CPU tensor
            indices: (B, K) CPU tensor
        """
        B = query_embedding.shape[0]
        query_np = query_embedding.detach().cpu().numpy().astype('float32')

        # Retrieve extra candidates to allow filtering
        k_buffer = self.k + 10
        distances, indices = self.index.search(query_np, k_buffer)

        filtered_indices = np.zeros((B, self.k), dtype=np.int64)
        filtered_distances = np.full((B, self.k), -1e9, dtype=np.float32)

        for b in range(B):
            mp_to_exclude = exclude_mp_ids[b]
            kept = 0
            for j in range(k_buffer):
                idx = indices[b, j]
                if self.mp_ids[idx] == mp_to_exclude:
                    continue
                filtered_indices[b, kept] = idx
                filtered_distances[b, kept] = distances[b, j]
                kept += 1
                if kept == self.k:
                    break
            # Pad with last valid result and -1e9 similarity (softmax will zero it out)
            if kept < self.k:
                for fill in range(kept, self.k):
                    filtered_indices[b, fill] = filtered_indices[b, max(kept - 1, 0)]
                    # filtered_distances already initialized to -1e9

        struc_embs = self.struc_embeddings[filtered_indices]

        return (
            torch.from_numpy(struc_embs).float(),
            torch.from_numpy(filtered_distances).float(),
            torch.from_numpy(filtered_indices).long(),
        )

    def lookup_by_mp_ids(self, mp_ids):
        """Look up GT structure embeddings by mp_id (for oracle mode).

        Args:
            mp_ids: list of str, length B
        Returns:
            struc_embs: (B, 1, D) tensor — GT embeddings as K=1
            sims: (B, 1) tensor — all ones (perfect match)
        """
        if self._mp_id_to_idx is None:
            self._mp_id_to_idx = {mp: i for i, mp in enumerate(self.mp_ids)}

        indices = []
        for mp in mp_ids:
            if mp not in self._mp_id_to_idx:
                raise KeyError(
                    f"[ORACLE] mp_id '{mp}' not found in DB at {self.db_path}. "
                    f"DB has {len(self._mp_id_to_idx)} entries."
                )
            indices.append(self._mp_id_to_idx[mp])

        embs = self.struc_embeddings[indices]  # (B, D)
        return (
            torch.from_numpy(embs).float().unsqueeze(1),  # (B, 1, D)
            torch.ones(len(mp_ids), 1),                     # (B, 1)
        )
