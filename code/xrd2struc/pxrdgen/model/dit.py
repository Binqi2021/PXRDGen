"""Minimal DiT decoder for xrd2struc.

This module is intentionally scoped to the current project path:
encode -> retrieve -> fuse -> decode.

Forward signature is CSPNet-compatible:
    forward(time_emb, atom_types, frac_coords, lattices, num_atoms, node2graph, encoded_xrd)
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch

MAX_ATOMIC_NUM = 100


def get_pos_embedding(indices: torch.Tensor, emb_dim: int, max_len: int = 2048) -> torch.Tensor:
    """Sine/cosine position embeddings for token indices."""
    k = torch.arange(emb_dim // 2, device=indices.device)
    pos_sin = torch.sin(indices[..., None] * math.pi / (max_len ** (2 * k[None] / emb_dim)))
    pos_cos = torch.cos(indices[..., None] * math.pi / (max_len ** (2 * k[None] / emb_dim)))
    return torch.cat([pos_sin, pos_cos], dim=-1)


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """DiT block with adaLN-Zero conditioning."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            hidden_dim, num_heads=num_heads, dropout=0.0, bias=True, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(in_features=hidden_dim, hidden_features=int(hidden_dim * mlp_ratio))
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 6 * hidden_dim, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(c).chunk(6, dim=1)
        x_mod = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn(
            x_mod, x_mod, x_mod, key_padding_mask=key_padding_mask, need_weights=False
        )[0]
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class DiT(nn.Module):
    """Project-specific DiT decoder (drop-in replacement for CSPNet decoder)."""

    def __init__(
        self,
        hidden_dim: int = 512,
        num_layers: int = 6,
        nhead: int = 8,
        mlp_ratio: float = 4.0,
        latent_dim: int = 512,
        max_atoms: int = 100,
        ip: bool = True,
        pred_type: bool = False,
        **_ignored_kwargs,
    ):
        super().__init__()
        if hidden_dim % 2 != 0:
            raise ValueError(f"hidden_dim must be even for sine/cosine pos embedding, got {hidden_dim}.")
        if hidden_dim % nhead != 0:
            raise ValueError(
                f"hidden_dim must be divisible by nhead, got hidden_dim={hidden_dim}, nhead={nhead}."
            )

        self.hidden_dim = hidden_dim
        self.max_atoms = max_atoms
        self.ip = ip
        self.pred_type = pred_type

        self.atom_embed = nn.Embedding(max_atoms + 1, hidden_dim)
        self.coord_embed = nn.Linear(3, hidden_dim, bias=True)
        self.lattice_token_proj = nn.Linear(9, hidden_dim, bias=True)

        # Condition from [time_emb, encoded_xrd]. Input dim is kept configurable for compatibility.
        self.cond_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )

        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_dim, nhead, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )

        self.coord_out = nn.Linear(hidden_dim, 3, bias=False)
        self.lattice_out = nn.Linear(hidden_dim, 9, bias=False)
        if self.pred_type:
            self.type_out = nn.Linear(hidden_dim, MAX_ATOMIC_NUM)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        nn.init.normal_(self.atom_embed.weight, std=0.02)

        for block in self.blocks:
            nn.init.constant_(block.ada_ln[-1].weight, 0)
            nn.init.constant_(block.ada_ln[-1].bias, 0)

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1).to(dtype=x.dtype)
        return (x * mask.unsqueeze(-1)).sum(dim=1) / denom

    def _expect_condition_dim(self, cond: torch.Tensor) -> torch.Tensor:
        in_dim = self.cond_proj[0].in_features
        got_dim = cond.size(-1)
        if got_dim != in_dim:
            raise ValueError(
                "Condition dim mismatch for DiT. "
                f"Expected {in_dim} (decoder.latent_dim), got {got_dim}. "
                "Check time_dim / xrd latent size / decoder.latent_dim wiring."
            )
        return cond

    def _forward_blocks(self, x: torch.Tensor, c: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        key_padding_mask = ~valid_mask
        for block in self.blocks:
            x = block(x, c, key_padding_mask)
        x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x

    def forward(
        self,
        time_emb: torch.Tensor,
        atom_types: torch.Tensor,
        frac_coords: torch.Tensor,
        lattices: torch.Tensor,
        num_atoms: torch.Tensor,
        node2graph: torch.Tensor,
        encoded_xrd: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Input consistency checks: fail fast on invalid batch packing.
        if time_emb.dim() != 2:
            raise ValueError(f"time_emb must be 2D (B, Dt), got shape={tuple(time_emb.shape)}")
        if encoded_xrd.dim() != 2:
            raise ValueError(f"encoded_xrd must be 2D (B, Dx), got shape={tuple(encoded_xrd.shape)}")
        if frac_coords.dim() != 2 or frac_coords.size(-1) != 3:
            raise ValueError(f"frac_coords must be (N, 3), got shape={tuple(frac_coords.shape)}")
        if atom_types.dim() != 1:
            raise ValueError(f"atom_types must be (N,), got shape={tuple(atom_types.shape)}")
        if node2graph.dim() != 1:
            raise ValueError(f"node2graph must be (N,), got shape={tuple(node2graph.shape)}")
        if num_atoms.dim() != 1:
            raise ValueError(f"num_atoms must be (B,), got shape={tuple(num_atoms.shape)}")
        if lattices.dim() != 3 or tuple(lattices.shape[1:]) != (3, 3):
            raise ValueError(f"lattices must be (B, 3, 3), got shape={tuple(lattices.shape)}")

        batch_size = time_emb.size(0)
        num_nodes = frac_coords.size(0)
        if encoded_xrd.size(0) != batch_size:
            raise ValueError(
                f"Batch mismatch: time_emb has B={batch_size}, encoded_xrd has B={encoded_xrd.size(0)}."
            )
        if lattices.size(0) != batch_size:
            raise ValueError(
                f"Batch mismatch: time_emb has B={batch_size}, lattices has B={lattices.size(0)}."
            )
        if num_atoms.numel() != batch_size:
            raise ValueError(
                f"Batch mismatch: time_emb has B={batch_size}, num_atoms has B={num_atoms.numel()}."
            )
        if atom_types.numel() != num_nodes or node2graph.numel() != num_nodes:
            raise ValueError(
                "Node mismatch: atom_types/node2graph/frac_coords must share the same N. "
                f"Got atom_types={atom_types.numel()}, node2graph={node2graph.numel()}, frac_coords={num_nodes}."
            )
        num_atoms_sum = int(num_atoms.sum().item())
        if num_atoms_sum != num_nodes:
            raise ValueError(
                f"Packing mismatch: sum(num_atoms)={num_atoms_sum} but N={num_nodes} from frac_coords."
            )
        if node2graph.numel() > 0:
            if int(node2graph.min().item()) < 0 or int(node2graph.max().item()) >= batch_size:
                raise ValueError(
                    "node2graph contains invalid graph ids. "
                    f"Valid range is [0, {batch_size - 1}], got min={int(node2graph.min().item())}, "
                    f"max={int(node2graph.max().item())}."
                )

        atom_ids = atom_types.clamp(min=1, max=self.max_atoms)
        node_feat = self.atom_embed(atom_ids) + self.coord_embed(frac_coords)

        lattice_feat = self.lattice_token_proj(lattices.reshape(-1, 9))
        node_feat = node_feat + lattice_feat[node2graph]

        dense_x, mask = to_dense_batch(node_feat, node2graph)  # (B, Nmax, D), (B, Nmax)
        token_index = torch.cumsum(mask, dim=-1, dtype=torch.int64) - 1
        dense_x = dense_x + get_pos_embedding(token_index, self.hidden_dim) * mask.unsqueeze(-1)

        cond = self._expect_condition_dim(torch.cat([time_emb, encoded_xrd], dim=-1))
        cond = self.cond_proj(cond)
        dense_x = self._forward_blocks(dense_x, cond, mask)

        coord_dense = self.coord_out(dense_x)  # (B, Nmax, 3)
        pred_x = coord_dense[mask]  # (N_total, 3)

        graph_feat = self._masked_mean(dense_x, mask)  # (B, D)
        pred_l = self.lattice_out(graph_feat).view(-1, 3, 3)  # (B, 3, 3)
        if self.ip:
            pred_l = torch.einsum("bij,bjk->bik", pred_l, lattices)

        if self.pred_type:
            type_dense = self.type_out(dense_x)
            pred_type = type_dense[mask]
            return pred_l, pred_x, pred_type
        return pred_l, pred_x
