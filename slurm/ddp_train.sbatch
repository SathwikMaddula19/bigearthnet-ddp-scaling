#!/bin/bash
#SBATCH --job-name=bigearth_ddp
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:v100-sxm2:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/maddula.s/bigearth/logs/%x_%j.out
NGPU=${1:-2}
shift
module load anaconda3/2024.06
source activate bigearth
cd /home/maddula.s/bigearth
nvidia-smi
torchrun --standalone --nproc_per_node=$NGPU train_ddp.py "$@"
