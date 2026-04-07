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
+logging.pl_trainer.limit_test_batches=1 ++logging.pl_trainer.num_sanity_val_steps=0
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

## Cluster Rules (Jiagengyun HPC)

**Login node is for lightweight operations only:**
- `sbatch` / `squeue` / `scancel`
- Editing scripts and config files
- `scp` / `rsync` file transfers
- Viewing logs

**Never run resource-intensive tasks on the login node**, including:
- Python / R / MATLAB / Jupyter
- AI training or inference
- `make -j`, `cmake`, large compilations
- Batch data processing
- `parallel`, `xargs -P`, multi-threaded/multi-process tasks
- Starting databases, web servers, VS Code Server, RStudio Server

**Before suggesting any command**, check whether it violates the login-node-only-for-lightweight-ops rule. If there is any risk, warn tianqi and rewrite it as a compute-node solution:
- Use `sbatch` to submit batch jobs
- Use `srun` to request an interactive compute node

Examples:
```bash
# Interactive GPU session
srun -p gpu --gres=gpu:1 --pty bash

# Interactive CPU session for compilation
srun -p cpu -c 16 make -j16
```

### SLURM Job Submission Rules

**Account**: Always use `-A ai4ecaig` when submitting jobs. The `ai4ecintern` account has `GrpSubmitJobs=0` and will reject all submissions.
```bash
sbatch -A ai4ecaig <script.sh>
```

**Interactive sessions may be unavailable** — the cluster sometimes disables `srun --pty`. Default to writing `sbatch` scripts instead of suggesting interactive sessions.

**Choose the right partition for the task** — GPU resources are expensive and limited. Before writing a sbatch script, assess whether the task actually needs a GPU:
- **Use `-p gpu --gres=gpu:1`** only for: training, inference, evaluation, sampling, or any code that calls CUDA/PyTorch on tensors
- **Use `-p cpu`** for: plotting, visualization, data preprocessing, CIF file conversion, metric computation on CPU tensors, building retrieval databases, or any script that does not require GPU
- When in doubt, check if the script imports `torch.cuda` or uses `.to(device)` / `.cuda()`. If not, submit to CPU partition.

**File organization** — do not scatter scripts and logs across module directories:
- SLURM job scripts (`.sh`) go in: `/public/home/huangtianqi/res/PXRDGen/slurm_jobs/`
- SLURM log/err files go in: `/public/home/huangtianqi/res/PXRDGen/logs/`
- In sbatch scripts, set `-o` and `-e` to the `logs/` directory:
  ```
  #SBATCH -o /public/home/huangtianqi/res/PXRDGen/logs/<name>_%j.log
  #SBATCH -e /public/home/huangtianqi/res/PXRDGen/logs/<name>_%j.err
  ```

**SLURM script template** — every sbatch script must include:
```bash
#!/bin/bash
#SBATCH -J <job_name>
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o /public/home/huangtianqi/res/PXRDGen/logs/<job_name>_%j.log
#SBATCH -e /public/home/huangtianqi/res/PXRDGen/logs/<job_name>_%j.err

# Conda init (required — sbatch does not source .bashrc)
source /public/software/anaconda/anaconda3-2022.5/etc/profile.d/conda.sh
conda activate pxrdgen-cu118

cd /public/home/huangtianqi/res/PXRDGen/code/xrd2struc
export PXRDGEN_WORKPATH=$PWD
export HYDRA_FULL_ERROR=1
export MPLCONFIGDIR=/tmp/mpl
```

**Conda environment**: The project uses `pxrdgen-cu118` (Python 3.9). This means:
- No `X | None` union syntax — use `Optional[X]` from `typing`
- No `tuple[X, Y]` lowercase — use `Tuple[X, Y]` from `typing`
- No `dict[K, V]` lowercase — use `Dict[K, V]` from `typing`

### Hydra Override Syntax

- `+key=value` — append a NEW key (fails if key already exists)
- `++key=value` — append or override (safe for keys that may or may not exist)
- `key=value` — override an existing key

The `num_sanity_val_steps` key exists in `conf/logging/default.yaml`, so always use `++logging.pl_trainer.num_sanity_val_steps=0` (double plus).

### Data Paths

- Default config path `/data/mp20` is for Docker only
- On this cluster, use absolute path: `data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20`

### Multi-GPU Training (DDP)

**需要改的 3 处代码**：

1. **配置** (`conf/logging/default.yaml`)：加 `strategy: ddp`，改 `devices: [0,1,2,3]`（或 `devices: -1` 用所有卡）
2. **日志** (`flow_shift_align.py`)：所有 `self.log()` 和 `self.log_dict()` 加 `sync_dist=True`，否则 DDP 下每卡各自记日志会乱
3. **SLURM 脚本**：`--gres=gpu:N`，`--ntasks-per-node=N`（N = GPU 数）

**不需要改的**：
- DataModule：Lightning DDP 自动加 DistributedSampler，不需要手动处理
- Retriever：每个进程独立加载 FAISS index（~27MB），内存开销可忽略
- main.py：不需要改

**注意事项**：
- DDP 下 effective batch_size = per_gpu_batch_size × num_gpus，需要相应调整 lr 或 batch_size
- `retrieve_with_exclusion` 里有 Python for 循环，是 CPU 瓶颈，但多卡下每卡 batch 更小，影响不大
- Hydra override 示例：`logging.pl_trainer.devices=[0,1,2,3] +logging.pl_trainer.strategy=ddp`
