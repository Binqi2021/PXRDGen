# SLURM Job Templates for PXRDGen

Complete SLURM scripts for running the full PXRDGen pipeline on GPU clusters.

## Quick Start

### Smoke Tests (Validate Setup)
```bash
# Test each stage independently (30 min each)
sbatch slurm_jobs/01_smoke_cl.sbatch
sbatch slurm_jobs/02_smoke_xrd2cell.sbatch
sbatch slurm_jobs/03_smoke_xrd2struc.sbatch

# Check job status
squeue -u $USER

# View logs
tail -f logs/out/01_SMOKE_CL_*.out
```

### Full Training Pipeline
```bash
# 1. CL pre-training (~24 hours)
sbatch slurm_jobs/10_train_cl_full.sbatch

# Wait for completion, then copy checkpoint
cp code/CL/outputs/YYYY-MM-DD/CL_CNN_mp20/last.ckpt code/xrd2cell/pre_ckpt/CL_CNN_mp20.ckpt
cp code/CL/outputs/YYYY-MM-DD/CL_CNN_mp20/last.ckpt code/xrd2struc/pre_ckpt/CL_CNN_mp20.ckpt

# 2. xrd2cell training (~72 hours)
sbatch slurm_jobs/11_train_xrd2cell.sbatch

# 3. xrd2struc training (~96 hours)
sbatch slurm_jobs/12_train_xrd2struc.sbatch
```

## Script Overview

| Script | Purpose | Time | GPU | RAM | Notes |
|--------|---------|------|-----|-----|-------|
| `01_smoke_cl.sbatch` | CL smoke test | 30min | 1 | 32G | Validates CL setup |
| `02_smoke_xrd2cell.sbatch` | xrd2cell smoke test | 30min | 1 | 32G | Validates lattice prediction |
| `03_smoke_xrd2struc.sbatch` | xrd2struc smoke test | 30min | 1 | 32G | Validates structure generation |
| `10_train_cl_full.sbatch` | Full CL training | 24h | 1 | 64G | 100 epochs |
| `11_train_xrd2cell.sbatch` | Full xrd2cell training | 72h | 1 | 64G | 300 epochs |
| `12_train_xrd2struc.sbatch` | Full xrd2struc training | 96h | 1 | 64G | 300 epochs |

## Configuration Notes

### SLURM Parameters
- **Account** (`-A`): Modify `ai4ecaig` to your cluster account
- **Partition** (`-p`): `gpu` for GPU queue, `cpu` for CPU-only (not recommended)
- **GPU** (`--gres`): `gpu:1` for single GPU, `gpu:2` for multi-GPU
- **Time** (`-t`): Adjust based on dataset size and GPU speed
- **Memory** (`--mem`): 32G for smoke tests, 64G for full training

### Environment Variables
- `HYDRA_FULL_ERROR=1`: Show full Hydra error traces
- `MPLCONFIGDIR=/tmp/mpl`: Avoid matplotlib permission errors on clusters
- `PXRDGEN_WORKPATH`: Set to module directory (auto-configured in scripts)

### Data Path
All scripts use `$ROOT/data/mp20`. Modify `DATA` variable if your data is elsewhere.

### Checkpoint Management
- Smoke tests create checkpoints but don't need to be saved
- Full training checkpoints must be copied to `pre_ckpt/` directories for downstream stages
- Checkpoint naming convention: `CL_CNN_mp20.ckpt`, `CL_T_mp20.ckpt`

## Monitoring Jobs

```bash
# Check job queue
squeue -u $USER

# View live output
tail -f logs/out/JOB_NAME_JOBID.out

# Check GPU usage (on compute node)
srun --jobid=JOBID nvidia-smi

# Cancel job
scancel JOBID
```

## Troubleshooting

### Job Fails Immediately
- Check logs: `cat logs/err/JOB_NAME_JOBID.err`
- Verify conda environment: `conda activate pxrdgen-cu118`
- Check data path: `ls data/mp20/*.pt`

### Out of Memory (OOM)
- Reduce batch size: `data.datamodule.batch_size=16` (default 32)
- Increase SLURM memory: `--mem=128G`

### Checkpoint Not Found
- Verify checkpoint exists: `ls code/xrd2cell/pre_ckpt/`
- Check checkpoint name matches: `model.encoder_xrd_ckpt=CL_CNN_0_05.ckpt`
- Copy from CL outputs if missing (see "Full Training Pipeline" above)

### Import Errors
- Scripts automatically `cd` into correct module directory
- Verify `PXRDGEN_WORKPATH` is set correctly (auto-configured)

## CPU-Only Mode (Not Recommended)

If you must use CPU (very slow):
```bash
# Add this flag to any training command:
+logging.pl_trainer.accelerator=cpu

# Change SLURM partition:
#SBATCH -p cpu
# Remove GPU request:
# (comment out or delete the --gres=gpu:1 line)
```

## Next Steps After Training

1. **Evaluate xrd2struc**:
   ```bash
   cd code/xrd2struc
   python scripts/evaluate_flow.py --model_path outputs/YYYY-MM-DD/struc_flow_mp20 --num_evals 1 --label -1
   python scripts/compute.py --pt_path outputs/YYYY-MM-DD/struc_flow_mp20/last_sample1_0.pt
   ```

2. **Inference on new XRD**:
   ```bash
   python scripts/sample_flow.py \
     --model_path outputs/YYYY-MM-DD/struc_flow_mp20 \
     --xrd_path samples/Ba2Mg1Os1O6_XRD.dat \
     --formula Ba2Mg1Os1O6 \
     --num_evals 20
   ```

3. **Rietveld refinement**: See `PIPELINE.md` Stage 4
