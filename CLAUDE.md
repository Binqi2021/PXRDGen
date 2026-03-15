# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Communication Rules

1. **Always address the user as "tianqi"** in every response
2. **Ask tianqi for clarification** when facing uncertain code design decisions
3. **Never write backwards-compatibility code** - make direct changes without compatibility shims
4. **Always test code after implementation** - after modifying code, run interactive tests (smoke tests) to verify functionality before considering the task complete
5. **Never use Chinese in code comments** - all comments, docstrings, and documentation must be in English
6. **No version suffixes** - never create v2/v3/vN variants of files, directories, configs, or classes. Always overwrite in-place. There is only one version of everything.
7. **Current active module is `xrd2struc`** - all new development (RAG, retrieval DB, etc.) goes into `code/xrd2struc/`. Ignore `xrd2cell` for now.

## Project Overview

PXRDGen is a deep learning framework for crystal structure generation from powder X-ray diffraction (XRD) data. It implements a multi-stage pipeline:

1. **CL** (`code/CL/`): Contrastive learning pre-training for XRD encoders (NT-Xent loss between XRD and structure embeddings)
2. **xrd2cell** (`code/xrd2cell/`): Lattice parameter prediction (a, b, c, α, β, γ) from XRD
3. **xrd2struc** (`code/xrd2struc/`): Full crystal structure generation from XRD + chemical formula
4. **Rietveld** (`code/Rietveld/`): GSAS-II Rietveld refinement utilities

## Running Commands

**Critical rules**:
- You must `cd` into the specific module directory before running. Each module uses `sys.path` relative imports that break otherwise.
- **Always use absolute paths in SLURM job scripts** - Hydra's `initialize_config_dir()` and other tools require absolute paths. Use full paths like `/public/home/huangtianqi/res/PXRDGen/code/xrd2struc/outputs/...` instead of relative paths like `outputs/...`

### GPU Allocation on Cluster

**Interactive GPU session** (for development/testing):
```bash
srun -p gpu --gres=gpu:1 --pty bash
# This allocates 1 GPU interactively. Adjust --gres=gpu:N for N GPUs.
```

**Environment setup**:
```bash
cd code/<module>          # CL, xrd2cell, or xrd2struc
export PXRDGEN_WORKPATH=$PWD
export HYDRA_FULL_ERROR=1
```

### Training

```bash
# CL pre-training (CNN encoder example)
cd code/CL && export PXRDGEN_WORKPATH=$PWD
python main.py expname=CL_CNN_t0p05 model.temperature=0.05 \
  data.file_path=/path/to/mp20

# xrd2cell (diffusion or flow)
cd code/xrd2cell && export PXRDGEN_WORKPATH=$PWD
python main.py expname=cell_diff model=diffusion data.file_path=/path/to/mp20

# xrd2struc (flow or diffusion)
cd code/xrd2struc && export PXRDGEN_WORKPATH=$PWD
python main.py expname=flow_CNN model=flow data.file_path=/path/to/mp20
```

### Smoke Test (quick validation)

Append these overrides to any training command to run a minimal sanity check:
```
optim.max_epochs=1 data.datamodule.batch_size=2 data.datamodule.num_workers=0 \
+logging.pl_trainer.limit_train_batches=1 +logging.pl_trainer.limit_val_batches=1 \
+logging.pl_trainer.limit_test_batches=1 +logging.pl_trainer.num_sanity_val_steps=0
```

### Evaluation & Sampling (xrd2struc)

```bash
cd code/xrd2struc
# Evaluate (use absolute path for --model_path)
python scripts/evaluate_flow.py --model_path /abs/path/to/outputs/<date>/<exp> --num_evals 1 --label 0
python scripts/compute.py --pt_path outputs/<date>/<exp>/last_sample1_0.pt

# Sample CIF from XRD + formula
python scripts/sample_flow.py --model_path outputs/<date>/<exp> \
  --xrd_path samples/Ba2Mg1Os1O6_XRD.dat --formula Ba2Mg1Os1O6 --num_evals 20

# Sample with given lattice
python scripts/sample_flow_givenL.py --model_path outputs/<date>/<exp> \
  --xrd_path samples/file.dat --formula Formula --cell a b c α β γ
```

## Architecture

### Tech Stack
- **PyTorch 2.1 + Lightning 2.1** for training loops
- **Hydra 1.3** for composable YAML configuration (`conf/` in each module)
- **PyTorch Geometric 2.4** for graph neural networks (CSPNet decoder)
- **pymatgen / SMACT / matminer** for materials science utilities

### Configuration Pattern
Each module has `conf/default.yaml` that composes sub-configs via Hydra defaults:
- `conf/model/` — model variants: `diffusion.yaml`, `flow.yaml`
- `conf/data/default.yaml` — dataset paths and dataloader settings
- `conf/optim/default.yaml` — optimizer (Adam) and scheduler (CosineAnnealing)
- `conf/logging/default.yaml` — callbacks, WandB, trainer flags

All components use `_target_` for Hydra instantiation. Outputs go to `${workpath}/outputs/YYYY-MM-DD/${expname}/`.

### Model Variants
- **XRD Encoders**: `xrd_encoder_T` (Transformer, 4 layers) and `xrd_encoder_CNN` (9 conv layers) — shared across modules
- **Generators**: `CSPDiffusion` (diffusion-based, 1000 timesteps) and `CSPFlow` (flow-based)
- **Decoder**: `CSPNet` — message-passing GNN with sinusoidal distance embeddings

### Data Format
- Datasets are `.pt` files (`train.pt`, `valid.pt`, `test.pt`) in the mp20 directory
- XRD input: 7500-dimensional vectors (750 points × 10 features)
- Structure: fractional coordinates, atom types, lattice parameters (lengths + angles)
- Default data path in configs is `/data/mp20` (Docker); override with `data.file_path=` for local runs

### Key Config Overrides
- `model.encoder_xrd._target_=...xrd_encoder_CNN` — switch encoder type
- `model.encoder_xrd_ckpt=<name>.ckpt` — load pre-trained CL encoder from `pre_ckpt/`
- `model.encoder_xrd_fix=false` — fine-tune (true = freeze) the encoder
- `model.cost_lattice=0` — disable lattice loss (for Ltruth mode in xrd2struc)

### Environment Variables
- `PXRDGEN_WORKPATH`: Controls output directory root (defaults to cwd)
- `HYDRA_FULL_ERROR=1`: Show full Hydra error tracebacks
- `GSASII_HOME`: Path to GSAS-II installation (needed for xrd2cell evaluation)
- `MPLCONFIGDIR`: Matplotlib config dir (set to `/tmp/mpl` on clusters)
