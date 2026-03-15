# PXRDGen：Slurm（Conda，无容器）从预训练到训练与评测全流程指南
本文档面向 Slurm 集群用户：你已经有可用的 conda 环境，想在集群上从 **CL 预训练** → **xrd2cell 训练/评测** → **xrd2struc（flow/diffusion）训练/评测** → **采样** 全部跑通。

## 0. 你需要知道的两条“铁律”
- 运行哪个模块就 `cd` 到哪个目录，否则 `sys.path.append('.')` 会导致导入失败：
  - CL：`code/CL`
  - xrd2cell：`code/xrd2cell`
  - xrd2struc：`code/xrd2struc`
- 强烈建议设置：
  - `export HYDRA_FULL_ERROR=1`（错误堆栈更完整）
  - `export PXRDGEN_WORKPATH=$PWD`（把 outputs 统一写到当前模块目录下）

## 0.1 本集群可用的分区（已自动探测）
`sinfo -s` 显示当前集群至少有以下分区：
- `gpu`：标准 GPU 分区（节点 GRES 显示为 `gpu:tesla:8`）
- `gpu-mig-2g-20gb`：A100 MIG 分区（节点 GRES 显示为 `gpu:nvidia_a100_2g.20gb:24`）
- `cpu`：CPU 分区
- `fat`：大内存分区

本指南默认用 `-p gpu --gres=gpu:1`。如果你要跑 MIG 分区，通常改成 `-p gpu-mig-2g-20gb --gres=gpu:nvidia_a100_2g.20gb:1`（以 `sinfo -o "%P %G"` 为准）。

## 1. 代码与路径假设（你不用再改 /code 硬编码）
仓库中的训练入口与默认输出路径已改成“跟随真实目录”：
- 训练入口的 `config_path` 会跟随脚本所在目录，不再要求 `/code/...`
- `workpath` 默认优先读环境变量 `PXRDGEN_WORKPATH`，否则是启动命令时的当前目录

因此你只需要在 Slurm 节点上：
- `cd /public/home/huangtianqi/res/PXRDGen/code/<module>`
- `export PXRDGEN_WORKPATH=$PWD`
- 用 hydra 覆盖 `data.file_path=/你的数据目录`

## 2. 数据准备（必须）
三个模块都默认读取同一种 pt 数据集切分（配置里写死路径拼接）：
- `train.pt`
- `valid.pt`
- `test.pt`

默认配置指向 `data.file_path=/data/mp20`（见各模块的 `conf/data/default.yaml`），无容器运行时你需要显式覆盖为你自己的目录，例如：
- `data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20`

## 3. 依赖检查（按你的 conda 环境为准）
项目在容器里使用过的关键依赖版本可参考 `environment/Dockerfile`，你本地 conda 环境至少要满足：
- `hydra-core>=1.3`
- `lightning>=2.1`
- `torch` 与集群 CUDA 匹配（以及 PyG 相关：`torch-geometric`、`torch-scatter`、`torch-sparse`、`torch-cluster`、`torch-spline-conv`）
- `pymatgen`、`smact`、`matminer`
- `fastdtw`、`p_tqdm`、`tqdm`、`chemparse`

xrd2cell 的某些评测/compute 依赖 GSAS-II：
- 推荐设置：`export GSASII_HOME=/path/to/GSAS-II/GSASII`
- 若不设置，会尝试 `~/g2full/GSAS-II` 或 `/g2full/GSAS-II`

## 4. 交互式“冒烟跑通”（跑少一点）
目标是验证：import、读数据、forward/backward、checkpoint/outputs 写入链路都没问题，但只跑极少 batch。核心策略：
- `optim.max_epochs=1`
- `logging.pl_trainer.limit_train_batches=1`
- `logging.pl_trainer.limit_val_batches=1`
- `logging.pl_trainer.num_sanity_val_steps=0`
- `data.datamodule.batch_size=2`
- `data.datamodule.num_workers=0`

### 4.1 申请交互资源（示例）
不同集群命令不同，给两种常见写法：

方式 A（salloc）：
```bash
salloc -A ai4ecaig -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=32G -t 00:30:00
```

方式 B（srun 一次性）：
```bash
srun -A ai4ecaig -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=32G -t 00:30:00 --pty bash
```

进入节点后：
```bash
source ~/.bashrc
conda activate <你的env>
export HYDRA_FULL_ERROR=1
```

### 4.2 推荐：一条 srun 命令直接冒烟（最接近真实跑法）
把下面三条分别跑一遍即可（都会在对应模块目录下产出 `outputs/YYYY-MM-DD/SMOKE_*/`）。

CL 冒烟：
```bash
srun -A ai4ecaig -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=32G -t 00:30:00 --pty bash -lc '
  source ~/.bashrc
  conda activate <你的env>
  export HYDRA_FULL_ERROR=1
  export MPLCONFIGDIR=/tmp/mpl; mkdir -p "$MPLCONFIGDIR"
  cd /public/home/huangtianqi/res/PXRDGen/code/CL
  export PXRDGEN_WORKPATH=$PWD
  python -u main.py \
    expname=SMOKE_CL \
    data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20 \
    optim.max_epochs=1 \
    data.datamodule.batch_size=2 data.datamodule.num_workers=0 \
    +logging.pl_trainer.limit_train_batches=1 \
    +logging.pl_trainer.limit_val_batches=1 \
    +logging.pl_trainer.limit_test_batches=1 \
    +logging.pl_trainer.num_sanity_val_steps=0
'
```

xrd2cell 冒烟（diffusion）：
```bash
srun -A ai4ecaig -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=32G -t 00:30:00 --pty bash -lc '
  source ~/.bashrc
  conda activate <你的env>
  export HYDRA_FULL_ERROR=1
  export MPLCONFIGDIR=/tmp/mpl; mkdir -p "$MPLCONFIGDIR"
  cd /public/home/huangtianqi/res/PXRDGen/code/xrd2cell
  export PXRDGEN_WORKPATH=$PWD
  python -u main.py \
    expname=SMOKE_XRD2CELL \
    data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20 \
    model=diffusion \
    optim.max_epochs=1 \
    data.datamodule.batch_size=2 data.datamodule.num_workers=0 \
    +logging.pl_trainer.limit_train_batches=1 \
    +logging.pl_trainer.limit_val_batches=1 \
    +logging.pl_trainer.limit_test_batches=1 \
    logging.pl_trainer.num_sanity_val_steps=0
'
```

xrd2struc 冒烟（flow）：
```bash
srun -A ai4ecaig -p gpu --gres=gpu:1 --cpus-per-task=4 --mem=32G -t 00:30:00 --pty bash -lc '
  source ~/.bashrc
  conda activate <你的env>
  export HYDRA_FULL_ERROR=1
  export MPLCONFIGDIR=/tmp/mpl; mkdir -p "$MPLCONFIGDIR"
  cd /public/home/huangtianqi/res/PXRDGen/code/xrd2struc
  export PXRDGEN_WORKPATH=$PWD
  python -u main.py \
    expname=SMOKE_XRD2STRUC \
    data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20 \
    model=flow \
    optim.max_epochs=1 \
    data.datamodule.batch_size=2 data.datamodule.num_workers=0 \
    +logging.pl_trainer.limit_train_batches=1 \
    +logging.pl_trainer.limit_val_batches=1 \
    +logging.pl_trainer.limit_test_batches=1 \
    logging.pl_trainer.num_sanity_val_steps=0
'
```

### 4.3 CL（预训练模块）冒烟（进入节点后手工跑）
```bash
cd /public/home/huangtianqi/res/PXRDGen/code/CL
export PXRDGEN_WORKPATH=$PWD

python main.py \
  expname=SMOKE_CL \
  data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20 \
  optim.max_epochs=1 \
  data.datamodule.batch_size=2 data.datamodule.num_workers=0 \
  +logging.pl_trainer.limit_train_batches=1 \
  +logging.pl_trainer.limit_val_batches=1 \
  +logging.pl_trainer.limit_test_batches=1 \
  +logging.pl_trainer.num_sanity_val_steps=0
```

成功标志：
- `outputs/YYYY-MM-DD/SMOKE_CL/` 出现 `.hydra/` 与 `last_one.ckpt`（或至少出现 hydra 运行目录）

### 4.4 xrd2cell 冒烟（diffusion，进入节点后手工跑）
```bash
cd /public/home/huangtianqi/res/PXRDGen/code/xrd2cell
export PXRDGEN_WORKPATH=$PWD

python main.py \
  expname=SMOKE_CELL \
  data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20 \
  model=diffusion \
  optim.max_epochs=1 \
  data.datamodule.batch_size=2 data.datamodule.num_workers=0 \
  +logging.pl_trainer.limit_train_batches=1 \
  +logging.pl_trainer.limit_val_batches=1 \
  +logging.pl_trainer.limit_test_batches=1 \
  logging.pl_trainer.num_sanity_val_steps=0
```

### 4.5 xrd2struc 冒烟（flow，进入节点后手工跑）
```bash
cd /public/home/huangtianqi/res/PXRDGen/code/xrd2struc
export PXRDGEN_WORKPATH=$PWD

python main.py \
  expname=SMOKE_STRUC \
  data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20 \
  model=flow \
  optim.max_epochs=1 \
  data.datamodule.batch_size=2 data.datamodule.num_workers=0 \
  +logging.pl_trainer.limit_train_batches=1 \
  +logging.pl_trainer.limit_val_batches=1 \
  +logging.pl_trainer.limit_test_batches=1 \
  logging.pl_trainer.num_sanity_val_steps=0
```

如果你在交互节点没有 GPU，把 trainer 改成 CPU：
```bash
logging.pl_trainer.accelerator=cpu logging.pl_trainer.devices=1
```

## 5. 全量流程：从预训练到训练与评测（建议顺序）
### 5.1 CL：训练 XRD encoder（预训练）
进入目录：
```bash
cd /public/home/huangtianqi/res/PXRDGen/code/CL
export PXRDGEN_WORKPATH=$PWD
```

示例（CNN encoder，temperature=0.05）：
```bash
python main.py \
  expname=CL_CNN_t0p05 \
  data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20 \
  model.temperature=0.05 \
  model.encoder_xrd._target_=app.model.encoder_xrd.xrd_encoder_CNN
```

预训练评测（Top-k accuracy）：
```bash
python -u scripts/test_all_accuracy.py --model_path outputs/YYYY-MM-DD/CL_CNN_t0p05 --label -1
```

### 5.2 xrd2cell：训练 lattice 模型（可选，但做 L_predict 会用到）
进入目录：
```bash
cd /public/home/huangtianqi/res/PXRDGen/code/xrd2cell
export PXRDGEN_WORKPATH=$PWD
```

训练（diffusion 示例；若要用预训练 encoder，可按需打开 encoder_xrd_fix/ckpt 参数）：
```bash
python main.py \
  expname=cell_diffusion_CNN \
  data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20 \
  model=diffusion \
  model.encoder_xrd._target_=pxrdgen.model.encoder_xrd.xrd_encoder_CNN \
  model.encoder_xrd_fix=false \
  model.encoder_xrd_ckpt=CL_CNN_1_0.ckpt
```

评测 lattice（upper 或 fastdtw 二选一）：
```bash
export GSASII_HOME=/path/to/GSAS-II/GSASII

python scripts/evaluate_flow_upper.py \
  --model_path outputs/YYYY-MM-DD/cell_diffusion_CNN --num_evals 1 --num_L_sample 20 --label -1

python scripts/evaluate_flow_fastdtw.py \
  --model_path outputs/YYYY-MM-DD/cell_diffusion_CNN --num_evals 1 --num_L_sample 20 --label -1
```

将 lattice 评测结果进一步 compute（如果你要把它喂给 xrd2struc 的 L_predict 流程，通常用 `.pt` 文件）：
- xrd2cell：`scripts/compute.py`

### 5.3 xrd2struc：训练结构生成（flow / diffusion）
进入目录：
```bash
cd /public/home/huangtianqi/res/PXRDGen/code/xrd2struc
export PXRDGEN_WORKPATH=$PWD
```

#### 5.3.1 使用 CL 的 encoder ckpt（推荐）
把 CL 输出的 ckpt 拷贝到：
- `code/xrd2struc/pre_ckpt/<你的名字>.ckpt`

然后训练 flow：
```bash
python main.py \
  expname=flow_CNN_0p05 \
  data.file_path=/path/to/mp20 \
  model=flow \
  model.encoder_xrd_fix=false \
  model.encoder_xrd._target_=pxrdgen.model.encoder_xrd.xrd_encoder_CNN \
  model.encoder_xrd_ckpt=CL_CNN_0_05.ckpt
```

#### 5.3.2 评测：先采样，再 compute 指标
```bash
MODEL_DIR=outputs/YYYY-MM-DD/flow_CNN_0p05

python scripts/evaluate_flow.py --model_path ${MODEL_DIR} --num_evals 1 --label -1 --order 0
python scripts/compute.py --pt_path ${MODEL_DIR}/last_sample1_0.pt
```

#### 5.3.3 Ltruth / Lpredict（给定晶胞或用 xrd2cell 预测晶胞）
Ltruth（训练时把 lattice loss 权重设成 0 的一种配置示例来自 train.sh）：
```bash
python main.py \
  expname=flow_CNN_L \
  data.file_path=/path/to/mp20 \
  model=flow \
  model.cost_lattice=0 \
  model.encoder_xrd_fix=false \
  model.encoder_xrd._target_=pxrdgen.model.encoder_xrd.xrd_encoder_CNN \
  model.encoder_xrd_ckpt=CL_CNN_0_05.ckpt
```

Lpredict（用 xrd2cell 生成的 lattice pt 作为输入）：
```bash
python scripts/evaluate_flow_L.py \
  --model_path outputs/YYYY-MM-DD/flow_CNN_L \
  --pt_path /path/to/xrd2cell/output_pt/last_sample1_L1000_upper.pt \
  --refine 1 --num_evals 1 --label -1 --order 1

python scripts/compute.py \
  --pt_path outputs/YYYY-MM-DD/flow_CNN_L/last_sample1_refine1_1.pt
```

## 6. 采样（给定 XRD + 化学式生成 cif）
这类脚本必须在 `code/xrd2struc` 目录下运行：

```bash
cd /public/home/huangtianqi/res/PXRDGen/code/xrd2struc

python scripts/sample_flow.py \
  --model_path outputs/YYYY-MM-DD/flow_CNN_0p05 \
  --save_path /path/to/save_dir \
  --xrd_path samples/Ba2Mg1Os1O6_XRD.dat \
  --formula Ba2Mg1Os1O6 \
  --num_evals 20 \
  --label -1
```

给定晶胞版本：
```bash
python scripts/sample_flow_givenL.py \
  --model_path outputs/YYYY-MM-DD/flow_CNN_L \
  --save_path /path/to/save_dir \
  --xrd_path samples/Ca2La2Fe2Sn2O12_XRD.dat \
  --formula Ca2La2Fe2Sn2O12 \
  --num_evals 20 \
  --label -1 \
  --cell 5.59256268 5.72476292 7.97820616 90.00272369 89.77783966 90.00427246
```

## 7. Slurm 作业脚本模板（训练/评测通用）
你可以把下面骨架复制成 `sbatch` 脚本使用（建议每个模块一份 job）。

```bash
#!/bin/bash
#SBATCH -J <job_name>
#SBATCH -A ai4ecaig
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

set -euo pipefail
source ~/.bashrc
conda activate <你的env>
export HYDRA_FULL_ERROR=1

cd /public/home/huangtianqi/res/PXRDGen/code/<module>
export PXRDGEN_WORKPATH=$PWD

python main.py \
  expname=<expname> \
  data.file_path=/path/to/mp20
```

## 8. 常见问题速查
- 导入报错（找不到 app/pxrdgen）：你没在模块目录下启动。回到本指南“铁律”。
- outputs 跑到奇怪位置：没设置 `PXRDGEN_WORKPATH`，或不是从模块目录启动。
- 想更快调参：用第 4 节的冒烟参数（limit batches + batch_size=2）。
- xrd2cell 的 fastdtw/upper 报 GSAS-II：设置 `GSASII_HOME`。
