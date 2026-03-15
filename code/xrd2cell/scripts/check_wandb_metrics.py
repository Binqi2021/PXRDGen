#!/usr/bin/env python3
"""
Check wandb metrics for a training run.
Usage: python scripts/check_wandb_metrics.py <run_id>
Example: python scripts/check_wandb_metrics.py mapg5sow
"""

import sys
import wandb
import pandas as pd

def check_metrics(run_id, project="tianqihuang17-xiamen-university/PXRDGen"):
    """Check and display metrics for a wandb run."""

    api = wandb.Api()
    run = api.run(f"{project}/{run_id}")

    print(f"=== Run: {run.name} ({run_id}) ===")
    print(f"Status: {run.state}")
    print(f"URL: {run.url}\n")

    # Get summary metrics
    summary = run.summary

    # Gate metrics
    print("=== Final Metrics (Summary) ===\n")
    print("Gate Metrics:")
    gate_keys = ['train/gate_mean', 'train/gate_std', 'train/gate_min', 'train/gate_max',
                 'val/gate_mean', 'val/gate_std']
    for key in gate_keys:
        if key in summary:
            print(f"  {key}: {summary[key]:.6f}")

    print("\nSimilarity Metrics:")
    sim_keys = ['train/top1_sim', 'train/top1_sim_mean', 'train/top3_sim_mean', 'val/top1_sim']
    for key in sim_keys:
        if key in summary:
            print(f"  {key}: {summary[key]:.6f}")

    print("\nLoss Metrics:")
    loss_keys = ['train_loss_epoch', 'val_loss', 'test_loss']
    for key in loss_keys:
        if key in summary:
            print(f"  {key}: {summary[key]:.6f}")

    print(f"\nTotal Epochs: {summary.get('epoch', 'N/A')}")

    # Get history for gate evolution
    print("\n=== Gate Evolution During Training ===\n")
    history = run.history()

    # Filter to rows with gate_mean
    history_with_gate = history[history['train/gate_mean'].notna()].copy()

    if len(history_with_gate) > 0:
        print(f"{'Epoch':<8} {'Gate Mean':<12} {'Gate Std':<12} {'Top1 Sim':<12} {'Train Loss':<12} {'Val Loss':<12}")
        print("-" * 75)

        # Group by epoch and show last value per epoch
        epochs = sorted(history_with_gate['epoch'].dropna().unique())

        # Show first 5, middle 5, last 5 epochs
        if len(epochs) > 15:
            display_epochs = list(epochs[:5]) + list(epochs[len(epochs)//2-2:len(epochs)//2+3]) + list(epochs[-5:])
            display_epochs = sorted(set(display_epochs))
        else:
            display_epochs = epochs

        for epoch in display_epochs:
            epoch_data = history_with_gate[history_with_gate['epoch'] == epoch]
            last_row = epoch_data.iloc[-1]

            gate_mean = last_row['train/gate_mean']
            gate_std = last_row['train/gate_std']
            top1_sim = last_row.get('train/top1_sim_mean', last_row.get('train/top1_sim', 0))
            train_loss = last_row.get('train_loss_epoch', 0)
            val_loss = last_row.get('val_loss', 0)

            print(f"{int(epoch):<8} {gate_mean:<12.6f} {gate_std:<12.6f} {top1_sim:<12.6f} {train_loss:<12.6f} {val_loss:<12.6f}")

        if len(epochs) > len(display_epochs):
            print(f"... ({len(epochs) - len(display_epochs)} epochs omitted) ...")

        # Summary
        print(f"\n=== Key Observations ===")
        first_epoch = history_with_gate[history_with_gate['epoch'] == epochs[0]].iloc[-1]
        last_epoch = history_with_gate[history_with_gate['epoch'] == epochs[-1]].iloc[-1]

        print(f"Epoch {int(epochs[0])}: gate_mean={first_epoch['train/gate_mean']:.6f}, gate_std={first_epoch['train/gate_std']:.6f}")
        print(f"Epoch {int(epochs[-1])}: gate_mean={last_epoch['train/gate_mean']:.6f}, gate_std={last_epoch['train/gate_std']:.6f}")

        final_gate = last_epoch['train/gate_mean']
        if final_gate > 0.1:
            print(f"\n✓ Gate is ACTIVE (mean={final_gate:.3f})")
        else:
            print(f"\n✗ Gate collapsed (mean={final_gate:.6e})")
    else:
        print("No gate metrics found in history")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/check_wandb_metrics.py <run_id>")
        print("Example: python scripts/check_wandb_metrics.py mapg5sow")
        sys.exit(1)

    run_id = sys.argv[1]
    check_metrics(run_id)
