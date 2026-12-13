#!/bin/bash
#SBATCH --job-name=bigearth_pack
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/home/maddula.s/bigearth/logs/pack_%j.out
module load anaconda3/2024.06
source activate bigearth
cd /home/maddula.s/bigearth
python -u pack_bigearthnet.py --archive /scratch/maddula.s/bigearthnet/BigEarthNet-S2.tar.zst --metadata /scratch/maddula.s/bigearthnet/metadata.parquet --out-dir /scratch/maddula.s/bigearthnet_h5
