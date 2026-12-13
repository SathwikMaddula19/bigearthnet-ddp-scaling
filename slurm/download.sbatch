#!/bin/bash
#SBATCH --job-name=bigearth_dl
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=/home/maddula.s/bigearth/logs/download_%j.out
cd /scratch/maddula.s/bigearthnet
BASE="https://zenodo.org/records/10891137/files"
wget -c "$BASE/metadata.parquet?download=1" -O metadata.parquet
wget -c "$BASE/metadata_for_patches_with_snow_cloud_or_shadow.parquet?download=1" -O metadata_for_patches_with_snow_cloud_or_shadow.parquet
wget -c "$BASE/BigEarthNet-S2.tar.zst?download=1" -O BigEarthNet-S2.tar.zst
echo "Checking file integrity..."
echo "2245ed2d1a93f6ce637d839bc856396e  BigEarthNet-S2.tar.zst" | md5sum -c -
echo "Extracting..."
tar -I zstd -xf BigEarthNet-S2.tar.zst
echo "DONE"
du -sh /scratch/maddula.s/bigearthnet
