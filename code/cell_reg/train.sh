#!/bin/bash
#SBATCH -J cell_reg_train
#SBATCH -p gpu
#SBATCH -A ai4ecaig
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o /public/home/huangtianqi/res/PXRDGen/code/cell_reg/train.log
#SBATCH -e /public/home/huangtianqi/res/PXRDGen/code/cell_reg/train.log

source /public/software/anaconda/anaconda3-2022.5/etc/profile.d/conda.sh
conda activate pxrdgen-cu118

cd /public/home/huangtianqi/res/PXRDGen/code/cell_reg
export PXRDGEN_WORKPATH=$PWD
export HYDRA_FULL_ERROR=1
export MPLCONFIGDIR=/tmp/mpl

python main.py expname=cell_reg \
  data.file_path=/public/home/huangtianqi/res/PXRDGen/data/mp20
