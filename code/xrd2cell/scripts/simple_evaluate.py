#!/usr/bin/env python
"""
Simple evaluation script for RAG model that bypasses Hydra config issues
"""
import torch
import sys
import os
sys.path.insert(0, '.')
os.environ['PXRDGEN_WORKPATH'] = '/public/home/huangtianqi/res/PXRDGen/code/xrd2cell'

from pathlib import Path
from pxrdgen.model.flow_shift_align import LFlow
from pxrdgen.data.dataset import CrystalDataset
from torch_geometric.data import DataLoader
from tqdm import tqdm
import numpy as np

# Paths
model_dir = Path('/public/home/huangtianqi/res/PXRDGen/code/xrd2cell/outputs/2026-03-03/cell_flow_rag_top3')
test_data_path = '/public/home/huangtianqi/res/PXRDGen/data/mp20/test.pt'

# Load checkpoint
ckpt_files = sorted(model_dir.glob('*.ckpt'))
print(f"Found checkpoints: {[c.name for c in ckpt_files]}")
ckpt_path = ckpt_files[-1]  # Use last checkpoint
print(f"Loading: {ckpt_path}")

# Load model directly from checkpoint
model = LFlow.load_from_checkpoint(str(ckpt_path), strict=False)
model.eval()
model.cuda()

print("✓ Model loaded")

# Load test data
test_dataset = CrystalDataset(test_data_path)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

print(f"✓ Test dataset loaded: {len(test_dataset)} samples")

# Sample predictions
print("\nGenerating predictions...")
pred_lattices = []
true_lattices = []

with torch.no_grad():
    for batch in tqdm(test_loader):
        batch = batch.cuda()

        # Sample lattice matrices
        pred_L = model.sample(batch, infer_timesteps=200)  # (B, 3, 3)

        # True lattice matrices
        from pxrdgen.model.diff_utils import lattice_params_to_matrix_torch
        true_L = lattice_params_to_matrix_torch(batch.lengths, batch.angles)

        pred_lattices.append(pred_L.cpu())
        true_lattices.append(true_L.cpu())

pred_lattices = torch.cat(pred_lattices, dim=0)  # (N, 3, 3)
true_lattices = torch.cat(true_lattices, dim=0)  # (N, 3, 3)

print(f"✓ Generated {len(pred_lattices)} predictions")

# Convert to lattice parameters
def lattice_matrix_to_params(L):
    """Convert (N, 3, 3) lattice matrices to (N, 6) parameters [a,b,c,α,β,γ]"""
    a = torch.norm(L[:, 0, :], dim=1)
    b = torch.norm(L[:, 1, :], dim=1)
    c = torch.norm(L[:, 2, :], dim=1)

    alpha = torch.acos(torch.sum(L[:, 1, :] * L[:, 2, :], dim=1) / (b * c)) * 180 / np.pi
    beta = torch.acos(torch.sum(L[:, 0, :] * L[:, 2, :], dim=1) / (a * c)) * 180 / np.pi
    gamma = torch.acos(torch.sum(L[:, 0, :] * L[:, 1, :], dim=1) / (a * b)) * 180 / np.pi

    return torch.stack([a, b, c, alpha, beta, gamma], dim=1)

pred_params = lattice_matrix_to_params(pred_lattices)  # (N, 6)
true_params = lattice_matrix_to_params(true_lattices)  # (N, 6)

# Compute MAPE
mape = torch.abs((pred_params - true_params) / true_params) * 100
mape_mean = mape.mean(dim=0)

print("\n" + "="*60)
print("Evaluation Results (MAPE %)")
print("="*60)
print(f"a:     {mape_mean[0]:.2f}%")
print(f"b:     {mape_mean[1]:.2f}%")
print(f"c:     {mape_mean[2]:.2f}%")
print(f"α:     {mape_mean[3]:.2f}%")
print(f"β:     {mape_mean[4]:.2f}%")
print(f"γ:     {mape_mean[5]:.2f}%")
print(f"Mean:  {mape_mean.mean():.2f}%")
print("="*60)

# Save results
output_file = model_dir / 'evaluation_results.pt'
torch.save({
    'pred_params': pred_params,
    'true_params': true_params,
    'mape': mape,
    'mape_mean': mape_mean,
}, output_file)

print(f"\n✓ Results saved to: {output_file}")
