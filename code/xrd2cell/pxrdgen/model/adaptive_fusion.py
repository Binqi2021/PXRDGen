import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveFusion(nn.Module):
    """
    Modern cross-attention fusion with confidence-based gating

    Architecture:
    1. Encode retrieved lattices: (B, K, 6) → (B, K, 128)
    2. Combine with structure embeddings: (B, K, 128+256) = (B, K, 384)
    3. Cross-attention: Q from z_task, K/V from retrieved features
    4. Gating network: learns weight g from [z_task, z_ret, similarity_stats]
    5. Residual fusion: z_fused = z_task + g * z_ret
    """

    def __init__(self, task_dim=256, ret_dim=384, num_heads=4, dropout=0.1, confidence_threshold=0.6, sim_bias_scale=3.0):
        super().__init__()

        self.task_dim = task_dim
        self.ret_dim = ret_dim
        self.num_heads = num_heads
        self.head_dim = task_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sim_bias_scale = sim_bias_scale

        assert task_dim % num_heads == 0, f"task_dim ({task_dim}) must be divisible by num_heads ({num_heads})"

        # Projections for cross-attention
        self.q_proj = nn.Linear(task_dim, task_dim)
        self.k_proj = nn.Linear(ret_dim, task_dim)
        self.v_proj = nn.Linear(ret_dim, task_dim)
        self.out_proj = nn.Linear(task_dim, task_dim)

        # Lattice encoder (for retrieved lattices)
        self.lattice_encoder = nn.Sequential(
            nn.Linear(6, 64),
            nn.SiLU(),
            nn.Linear(64, 128)
        )

        # Gating network with similarity awareness
        self.gate_net = nn.Sequential(
            nn.Linear(task_dim * 2 + 3, 256),  # z_task + z_ret + sim_stats
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        # Learnable confidence threshold
        self.confidence_threshold = nn.Parameter(torch.tensor(confidence_threshold))

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(task_dim)
        self.ret_layer_norm = nn.LayerNorm(ret_dim)

        # Bias the gate to start partially open (~0.88)
        with torch.no_grad():
            gate_last_linear = self.gate_net[-2]
            if hasattr(gate_last_linear, "bias") and gate_last_linear.bias is not None:
                gate_last_linear.bias.fill_(2.0)

    def forward(self, z_task, retrieved_data, similarities, valid_mask=None):
        """
        Args:
            z_task: (B, task_dim) - task encoder output
            retrieved_data: dict with keys:
                - 'lattices': (B, K, 6) - retrieved lattice parameters
                - 'structure_embs': (B, K, 256) - structure embeddings from CL
            similarities: (B, K) - cosine similarities
            valid_mask: (B, K) - optional boolean mask for valid retrievals

        Returns:
            z_fused: (B, task_dim) - fused representation
            gate_weights: (B,) - gating weights for analysis
        """
        B, topk = similarities.shape

        # Encode retrieved lattices
        lattice_emb = self.lattice_encoder(retrieved_data['lattices'])  # (B, K, 128)

        # Combine lattice + structure embeddings
        ret_features = torch.cat([
            lattice_emb,  # (B, K, 128)
            retrieved_data['structure_embs']  # (B, K, 256)
        ], dim=-1)  # (B, K, 384)
        ret_features = self.ret_layer_norm(ret_features)

        # Cross-attention: Q from task, K/V from retrieval
        Q = self.q_proj(z_task).view(B, 1, self.num_heads, self.head_dim)  # (B, 1, H, D)
        K_proj = self.k_proj(ret_features).view(B, topk, self.num_heads, self.head_dim)  # (B, K, H, D)
        V_proj = self.v_proj(ret_features).view(B, topk, self.num_heads, self.head_dim)  # (B, K, H, D)

        # Transpose for attention: (B, H, 1, D) and (B, H, K, D)
        Q = Q.transpose(1, 2)
        K_proj = K_proj.transpose(1, 2)
        V_proj = V_proj.transpose(1, 2)

        # Scaled dot-product attention with similarity bias
        attn_scores = torch.matmul(Q, K_proj.transpose(-2, -1)) * self.scale  # (B, H, 1, K)

        # Add similarity bias (broadcast across heads)
        sim_bias = similarities.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, K)
        attn_scores = attn_scores + self.sim_bias_scale * sim_bias

        # Apply attention mask for invalid retrievals
        if valid_mask is not None:
            # Expand mask for multi-head attention: (B, 1, 1, K)
            mask = valid_mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(~mask, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)  # (B, H, 1, K)

        # Handle all-invalid case: if all retrievals are masked, softmax produces NaN
        # Replace NaN with uniform distribution over valid entries (or zeros if none valid)
        if valid_mask is not None:
            nan_mask = torch.isnan(attn_weights)
            if nan_mask.any():
                # Set to uniform over valid entries, or 0 if no valid entries
                num_valid = valid_mask.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1)
                uniform_weights = valid_mask.float() / num_valid.unsqueeze(1).unsqueeze(1)  # (B, 1, 1, K)
                attn_weights = torch.where(nan_mask, uniform_weights, attn_weights)

        attn_weights = self.dropout(attn_weights)

        # Apply attention
        attn_output = torch.matmul(attn_weights, V_proj)  # (B, H, 1, D)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, self.task_dim)

        z_ret = self.out_proj(attn_output)  # (B, task_dim)
        z_ret = self.layer_norm(z_ret)

        # Compute gating weight with similarity statistics (only from valid retrievals)
        if valid_mask is not None:
            # Mask out invalid similarities before computing stats
            masked_sims = similarities.masked_fill(~valid_mask, float("-inf"))
            num_valid = valid_mask.sum(dim=1).clamp(min=1)  # (B,)

            top1 = masked_sims.max(dim=1)[0]
            mean = similarities.mul(valid_mask).sum(dim=1) / num_valid
            var = ( (similarities * valid_mask - mean.unsqueeze(1)) ** 2 ).sum(dim=1) / num_valid
            sim_stats = torch.stack([
                top1,               # top-1 similarity over valid
                mean,               # average of valid similarities
                torch.sqrt(var) + 1e-8  # std of valid similarities
            ], dim=1)  # (B, 3)
        else:
            sim_stats = torch.stack([
                similarities.max(dim=1)[0],   # top-1 similarity
                similarities.mean(dim=1),      # average similarity
                similarities.std(dim=1, unbiased=False) + 1e-8  # similarity variance
            ], dim=1)  # (B, 3)

        gate_input = torch.cat([z_task, z_ret, sim_stats], dim=1)
        gate = self.gate_net(gate_input).squeeze(-1)  # (B,)

        # Soft confidence-based fallback (learnable, differentiable)
        top1_sim = sim_stats[:, 0]  # Use masked top-1 if available
        confidence_weight = torch.sigmoid(3.0 * (top1_sim - self.confidence_threshold))
        gate = gate * confidence_weight  # Soft gating based on confidence

        # Residual fusion
        z_fused = z_task + gate.unsqueeze(-1) * z_ret

        return z_fused, gate
