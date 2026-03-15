"""
XRD retriever - retrieves similar lattice parameters from pre-built database
"""
import torch
import faiss
import numpy as np
from pathlib import Path
import json


class XRDRetriever:
    """Retrieves lattice parameters from pre-built database"""

    def __init__(self, db_path, k=1, device='cuda'):
        """
        Args:
            db_path: Path to retrieval database directory
            k: Top-K retrieval
            device: 'cuda' or 'cpu'
        """
        self.db_path = Path(db_path)
        self.k = k
        self.device = device

        # Load metadata
        with open(self.db_path / 'metadata.json', 'r') as f:
            self.metadata = json.load(f)

        print(f"Loading retrieval DB from {db_path}")
        print(f"  - Num samples: {self.metadata['num_samples']}")
        print(f"  - Embedding dim: {self.metadata['embedding_dim']}")
        print(f"  - Metric: {self.metadata['metric']}")

        # Load FAISS index
        self.index = faiss.read_index(str(self.db_path / 'faiss_index.bin'))

        # Load lattice parameters (normalized)
        self.lattices = np.load(self.db_path / 'lattices.npy')  # (N, 6)

        # Load normalization stats for denormalization
        norm_stats_path = self.db_path / 'normalization_stats.json'
        if norm_stats_path.exists():
            with open(norm_stats_path, 'r') as f:
                norm_stats = json.load(f)
            self.lattice_mean = np.array(norm_stats['lattice_mean'], dtype=np.float32)
            self.lattice_std = np.array(norm_stats['lattice_std'], dtype=np.float32)
        else:
            raise FileNotFoundError(
                f"normalization_stats.json not found in {self.db_path}. "
                f"Please rebuild the database with build_retrieval_index.py"
            )

        # Load structure embeddings and sample IDs
        self.structure_embs = np.load(self.db_path / 'structure_embeddings.npy')  # (N, 256)
        self.sample_ids = np.load(self.db_path / 'sample_ids.npy')  # (N,)

        print(f"✓ Retrieval DB loaded successfully")
        print(f"  - Lattices shape: {self.lattices.shape}")
        print(f"  - Structure embeddings shape: {self.structure_embs.shape}")
        print(f"  - Sample IDs shape: {self.sample_ids.shape}")

    def retrieve(self, query_embedding):
        """
        Retrieve Top-K most similar lattice parameters

        Args:
            query_embedding: (B, D) tensor - XRD embeddings

        Returns:
            retrieved_lattices: (B, K, 6) tensor - retrieved lattice parameters
            similarities: (B, K) tensor - retrieval distances/similarities
            indices: (B, K) tensor - retrieval indices
        """
        B = query_embedding.shape[0]
        query_np = query_embedding.detach().cpu().numpy().astype('float32')


        if self.metadata['metric'] == 'cosine':
            faiss.normalize_L2(query_np)

        # FAISS retrieval
        distances, indices = self.index.search(query_np, self.k)

        # Collect retrieval results
        retrieved_lattices = self.lattices[indices]  # (B, K, 6)

        # Denormalize lattices (lattices are z-score normalized in database)
        retrieved_lattices = retrieved_lattices * self.lattice_std + self.lattice_mean

        # Convert to tensor
        retrieved_lattices = torch.from_numpy(retrieved_lattices).float().to(self.device)
        similarities = torch.from_numpy(distances).float().to(self.device)
        indices_tensor = torch.from_numpy(indices).long().to(self.device)

        return retrieved_lattices, similarities, indices_tensor

    def retrieve_with_exclusion(self, query_embedding, exclude_ids):
        """
        Retrieve Top-K samples, excluding specified sample IDs

        Args:
            query_embedding: (B, D) tensor - XRD embeddings
            exclude_ids: (B,) tensor - sample IDs to exclude (self-exclusion)

        Returns:
            retrieved_lattices: (B, K, 6) tensor - retrieved lattice parameters
            similarities: (B, K) tensor - cosine similarities
            indices: (B, K) tensor - database indices
            valid_mask: (B, K) tensor - boolean mask for valid retrievals
        """
        B = query_embedding.shape[0]
        query_np = query_embedding.detach().cpu().numpy().astype('float32')

        if self.metadata['metric'] == 'cosine':
            faiss.normalize_L2(query_np)

        # Retrieve Top-(K+10) to have buffer for filtering
        k_buffer = self.k + 10
        distances, indices = self.index.search(query_np, k_buffer)

        # Filter out excluded IDs
        filtered_indices = []
        filtered_distances = []
        valid_masks = []

        exclude_ids_np = exclude_ids.detach().cpu().numpy()

        for b in range(B):
            valid_mask = self.sample_ids[indices[b]] != exclude_ids_np[b]
            valid_indices = indices[b][valid_mask][:self.k]
            valid_distances = distances[b][valid_mask][:self.k]

            # Track which positions are valid
            num_valid = len(valid_indices)
            batch_valid_mask = np.zeros(self.k, dtype=bool)
            batch_valid_mask[:num_valid] = True

            # Pad with last valid index (will be masked out in attention anyway)
            # This avoids retrieving lattices[0] for padding
            if num_valid < self.k:
                pad_len = self.k - num_valid
                pad_value = valid_indices[-1] if num_valid > 0 else 0
                valid_indices = np.concatenate([valid_indices, np.full(pad_len, pad_value, dtype=np.int64)])
                valid_distances = np.concatenate([valid_distances, np.zeros(pad_len, dtype=np.float32)])

            filtered_indices.append(valid_indices)
            filtered_distances.append(valid_distances)
            valid_masks.append(batch_valid_mask)

        indices = np.stack(filtered_indices)  # (B, K)
        distances = np.stack(filtered_distances)  # (B, K)
        valid_masks = np.stack(valid_masks)  # (B, K)

        # Collect retrieval results
        retrieved_lattices = self.lattices[indices]  # (B, K, 6)

        # Denormalize lattices (lattices are z-score normalized in database)
        retrieved_lattices = retrieved_lattices * self.lattice_std + self.lattice_mean

        # Convert to tensor
        retrieved_lattices = torch.from_numpy(retrieved_lattices).float().to(self.device)
        similarities = torch.from_numpy(distances).float().to(self.device)
        indices_tensor = torch.from_numpy(indices).long().to(self.device)
        valid_mask = torch.from_numpy(valid_masks).bool().to(self.device)

        return retrieved_lattices, similarities, indices_tensor, valid_mask

    def get_retrieved_data(self, indices):
        """
        Load all retrieved data from database given indices

        Args:
            indices: (B, K) tensor - database indices

        Returns:
            dict with keys:
                - 'lattices': (B, K, 6) tensor
                - 'structure_embs': (B, K, 256) tensor
        """
        indices_np = indices.detach().cpu().numpy()

        # Load lattices
        retrieved_lattices = self.lattices[indices_np]  # (B, K, 6)

        # Denormalize lattices
        retrieved_lattices = retrieved_lattices * self.lattice_std + self.lattice_mean

        retrieved_lattices = torch.from_numpy(retrieved_lattices).float().to(self.device)

        # Load structure embeddings
        retrieved_structure_embs = self.structure_embs[indices_np]  # (B, K, 256)
        retrieved_structure_embs = torch.from_numpy(retrieved_structure_embs).float().to(self.device)

        return {
            'lattices': retrieved_lattices,
            'structure_embs': retrieved_structure_embs
        }

    def get_stats(self):
        """Returns retrieval database statistics"""
        return {
            'num_samples': self.metadata['num_samples'],
            'embedding_dim': self.metadata['embedding_dim'],
            'metric': self.metadata['metric'],
            'lattice_stats': self.metadata.get('lattice_stats', {}),
        }
