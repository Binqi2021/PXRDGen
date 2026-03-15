# PXRDGen Complete Pipeline

End-to-end workflow: CL pre-training → xrd2cell → xrd2struc → Rietveld refinement

## Prerequisites

```bash
conda activate pxrdgen-cu118
export HYDRA_FULL_ERROR=1
export MPLCONFIGDIR=/tmp/mpl
```

**Data**: Ensure `train.pt`, `valid.pt`, `test.pt` exist at your data path (default `/data/mp20`)
**GSAS-II**: Required for xrd2cell evaluation and Rietveld refinement. Set `GSASII_HOME` or modify line 2 in `code/Rietveld/GSAS_rietveld.py`

## Stage 1: CL Pre-training (XRD Encoder)

**Purpose**: Train XRD encoder with contrastive learning (NT-Xent loss)

```bash
cd code/CL && export PXRDGEN_WORKPATH=$PWD

# CNN encoder (recommended, faster)
python main.py expname=CL_CNN model.temperature=0.05 \
  data.file_path=/data/mp20 optim.max_epochs=100

# Transformer encoder (slower, potentially better)
python main.py expname=CL_T model.temperature=0.05 \
  model.encoder_xrd._target_=pxrdgen.model.encoder_xrd.xrd_encoder_T \
  data.file_path=/data/mp20 optim.max_epochs=100
```

**Output**: `outputs/YYYY-MM-DD/CL_CNN/last.ckpt`

**Deploy checkpoint**:
```bash
# Copy to xrd2cell and xrd2struc pre_ckpt directories
cp outputs/YYYY-MM-DD/CL_CNN/last.ckpt ../xrd2cell/pre_ckpt/CL_CNN.ckpt
cp outputs/YYYY-MM-DD/CL_CNN/last.ckpt ../xrd2struc/pre_ckpt/CL_CNN.ckpt
```

**Pitfall**: Checkpoint name must match `model.encoder_xrd_ckpt=` in downstream stages

## Stage 2: xrd2cell (Lattice Parameter Prediction)

**Purpose**: Predict a, b, c, α, β, γ from XRD

```bash
cd code/xrd2cell && export PXRDGEN_WORKPATH=$PWD

# Flow matching (recommended)
python main.py expname=cell_flow model=flow \
  model.encoder_xrd_ckpt=CL_CNN.ckpt model.encoder_xrd_fix=false \
  data.file_path=/data/mp20 optim.max_epochs=300

# Diffusion (alternative)
python main.py expname=cell_diff model=diffusion \
  model.encoder_xrd_ckpt=CL_CNN.ckpt model.encoder_xrd_fix=false \
  data.file_path=/data/mp20 optim.max_epochs=300
```

**Output**: `outputs/YYYY-MM-DD/cell_flow/last.ckpt`

**Evaluation** (requires GSAS-II):
```bash
python scripts/evaluate_flow.py --model_path outputs/YYYY-MM-DD/cell_flow \
  --num_evals 1 --label -1
```

**Pitfall**: `encoder_xrd_fix=false` fine-tunes encoder; `true` freezes it

## Stage 3: xrd2struc (Full Structure Generation)

**Purpose**: Generate fractional coordinates + lattice from XRD + chemical formula

```bash
cd code/xrd2struc && export PXRDGEN_WORKPATH=$PWD

# Flow matching (recommended)
python main.py expname=struc_flow model=flow \
  model.encoder_xrd_ckpt=CL_CNN.ckpt model.encoder_xrd_fix=false \
  data.file_path=/data/mp20 optim.max_epochs=300

# Diffusion (alternative)
python main.py expname=struc_diff model=diffusion \
  model.encoder_xrd_ckpt=CL_CNN.ckpt model.encoder_xrd_fix=false \
  data.file_path=/data/mp20 optim.max_epochs=300
```

**Output**: `outputs/YYYY-MM-DD/struc_flow/last.ckpt`

### Evaluation on Test Set

```bash
# Generate samples
python scripts/evaluate_flow.py --model_path outputs/YYYY-MM-DD/struc_flow \
  --num_evals 1 --label -1

# Compute metrics (match rate, RMS distance)
python scripts/compute.py --pt_path outputs/YYYY-MM-DD/struc_flow/last_sample1_0.pt
```

### Inference on New XRD

```bash
# From XRD + formula (predicts lattice)
python scripts/sample_flow.py \
  --model_path outputs/YYYY-MM-DD/struc_flow \
  --xrd_path samples/Ba2Mg1Os1O6_XRD.dat \
  --formula Ba2Mg1Os1O6 \
  --num_evals 20

# With known lattice (from xrd2cell or experiment)
python scripts/sample_flow_givenL.py \
  --model_path outputs/YYYY-MM-DD/struc_flow \
  --xrd_path samples/Ba2Mg1Os1O6_XRD.dat \
  --formula Ba2Mg1Os1O6 \
  --cell 5.8 5.8 8.2 90 90 120
```

**Output**: CIF files in `outputs/YYYY-MM-DD/struc_flow/samples/`

**Pitfall**: XRD file must be 2-column format (2θ, intensity), 5-80° range, 0.1° step

## Stage 4: Rietveld Refinement (Optional)

**Purpose**: Refine generated CIF against experimental XRD to improve accuracy

**Setup**: Modify line 2 in `code/Rietveld/GSAS_rietveld.py` to point to your GSAS-II installation:
```python
sys.path.insert(0, r'/path/to/GSAS-II/GSASII')
```

**Usage**: The script is hardcoded for a specific example. For custom refinement:
1. Create a directory like `code/Rietveld/YourCompound/`
2. Place `YourCompound_tar.cif` (ground truth) and `YourCompound_pre.cif` (generated) inside
3. Modify variables in `GSAS_rietveld.py`:
   - `work_dir`: path to your compound directory
   - `save_dir`: output directory
   - `name`: compound name

**Run**:
```bash
cd code/Rietveld
python GSAS_rietveld.py
```

**Output**:
- `YourCompound_refine_con_last.cif`: refined structure
- Rwp value (printed to console)
- RMS distance before/after refinement

**Pitfall**: Script is not generalized for batch processing. Requires manual modification per compound.

## Critical Pitfalls

1. **Working directory**: MUST `cd` into module directory before running. Relative imports break otherwise.
2. **PXRDGEN_WORKPATH**: Set to current module directory (`$PWD`), not repo root.
3. **Checkpoint naming**: Use simple names like `CL_CNN.ckpt` in `pre_ckpt/`, not full paths.
4. **Data path**: Override `data.file_path=/your/path` if not using `/data/mp20`.
5. **Encoder type mismatch**: If using Transformer checkpoint, add `model.encoder_xrd._target_=pxrdgen.model.encoder_xrd.xrd_encoder_T`.
6. **OOM errors**: Reduce `data.datamodule.batch_size=16` (default 32).
7. **XRD format**: Must be 2-column (2θ, intensity), 5-80°, 0.1° step for inference scripts.
8. **GSAS-II path**: Hardcoded in `code/Rietveld/GSAS_rietveld.py` line 2. Must modify manually.
9. **Matplotlib on cluster**: Set `export MPLCONFIGDIR=/tmp/mpl` to avoid permission errors.
10. **Hydra errors**: Set `export HYDRA_FULL_ERROR=1` for full stack traces.

## Quick Smoke Test

Validate setup without full training (1 epoch, 1 batch):

```bash
# Append to any training command:
optim.max_epochs=1 data.datamodule.batch_size=2 data.datamodule.num_workers=0 \
+logging.pl_trainer.limit_train_batches=1 +logging.pl_trainer.limit_val_batches=1 \
+logging.pl_trainer.limit_test_batches=1 +logging.pl_trainer.num_sanity_val_steps=0

# Example:
cd code/CL && export PXRDGEN_WORKPATH=$PWD
python main.py expname=smoke_test model.temperature=0.05 \
  data.file_path=/data/mp20 optim.max_epochs=1 data.datamodule.batch_size=2 \
  data.datamodule.num_workers=0 +logging.pl_trainer.limit_train_batches=1 \
  +logging.pl_trainer.limit_val_batches=1 +logging.pl_trainer.limit_test_batches=1 \
  +logging.pl_trainer.num_sanity_val_steps=0
```

## Typical Timeline

- **CL pre-training**: ~10-20 hours (100 epochs, single GPU)
- **xrd2cell**: ~30-50 hours (300 epochs)
- **xrd2struc**: ~50-80 hours (300 epochs)
- **Inference**: ~1-5 min per structure (20 samples)
- **Rietveld**: ~5-10 min per structure

## SLURM Batch Jobs

See [SLURM_RUN_GUIDE.md](SLURM_RUN_GUIDE.md) for cluster submission templates.
