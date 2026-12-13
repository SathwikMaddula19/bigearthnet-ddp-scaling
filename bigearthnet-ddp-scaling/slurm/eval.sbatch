#!/bin/bash
#SBATCH --job-name=bigearth_eval
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/maddula.s/bigearth/logs/eval_%j.out
module load anaconda3/2024.06
source activate bigearth
cd /home/maddula.s/bigearth
python -u evaluate.py --runs base_h5_g1 base_h5_g2 amp_h5_g1 amp_h5_g2 bs256_h5_g1 bs256_h5_g2
