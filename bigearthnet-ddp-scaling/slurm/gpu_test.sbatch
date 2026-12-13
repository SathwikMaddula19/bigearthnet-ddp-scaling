#!/bin/bash
#SBATCH --job-name=gpu_test
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/home/maddula.s/bigearth/logs/gpu_test_%j.out
nvidia-smi
module load anaconda3/2024.06
source activate bigearth
python -c "import torch; print('PyTorch', torch.__version__, '| GPUs visible:', torch.cuda.device_count())"
