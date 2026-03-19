"""Evaluate a trained CellRegressor checkpoint on the test set.

Usage:
    python scripts/evaluate.py --model_path outputs/YYYY-MM-DD/cell_reg --data_path /data/mp20
"""
import argparse
import torch
import numpy as np
from pathlib import Path
from torch_geometric.data import DataLoader

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pxrdgen.data.dataset import XRDDataset
from pxrdgen.model.regressor import CellRegressor


def mae(pred, target):
    return (pred - target).abs().mean(dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--data_path', default='/data/mp20')
    parser.add_argument('--batch_size', type=int, default=256)
    args = parser.parse_args()

    ckpt = Path(args.model_path) / 'last_one.ckpt'
    model = CellRegressor.load_from_checkpoint(str(ckpt))
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    dataset = XRDDataset(save_path=f'{args.data_path}/test.pt', split='test')
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    all_pred, all_target = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch)
            target = torch.cat([batch.lengths.view(-1, 3), batch.angles.view(-1, 3)], dim=-1)
            all_pred.append(pred.cpu())
            all_target.append(target.cpu())

    all_pred = torch.cat(all_pred, dim=0)
    all_target = torch.cat(all_target, dim=0)

    mae_per_param = mae(all_pred, all_target)
    labels = ['a', 'b', 'c', 'alpha', 'beta', 'gamma']
    print("MAE per lattice parameter:")
    for label, val in zip(labels, mae_per_param.tolist()):
        print(f"  {label}: {val:.4f}")
    print(f"  mean: {mae_per_param.mean().item():.4f}")


if __name__ == '__main__':
    main()
