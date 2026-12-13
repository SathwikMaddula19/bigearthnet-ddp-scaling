# Scaling Satellite Land-Use Classification with Multi-GPU Training

Distributed data-parallel training (PyTorch DDP) and data-loading optimization for multi-label land-use classification on **BigEarthNet v2.0** (Sentinel-2), run on Northeastern University's Explorer HPC cluster.

The goal of this project is not maximum accuracy. It measures **how training scales from 1 to 2 GPUs**, and **what limits that scaling**.

![Speedup by configuration](results/charts/01_speedup_by_config.png)

## Key results

| Finding | Result |
|---|---|
| DDP speedup, 1 → 2 V100 GPUs | **2.05×** (102% efficiency); **1.96×** against a 1-GPU run with matching data workers |
| Speedup with the same total data workers | **1.76×** (88% efficiency): the data pipeline limits scaling |
| Packed HDF5 vs raw GeoTIFF files | **11.6× faster**; GPU idle 10% vs 92% of each epoch |
| Mixed precision (AMP), 1 GPU | **1.63× faster**, 35% less GPU memory |
| AMP + DDP on 2 GPUs vs FP32 on 1 GPU | **2.99× faster** (~9,450 images/s) |
| Gradient all-reduce cost | ~1.24 ms per step, about **3%** of each epoch (NVLink) |
| Test micro-F1 (30k test patches) | **0.63–0.71** across configurations |

**Main takeaway:** two GPUs nearly double training speed, but only when data loading keeps up. The biggest gains came from removing the I/O bottleneck, not from adding GPUs.

## Repository structure

```
.
├── notebooks/
│   └── team9.ipynb            # Development notebook: data checks, demo run, results and charts
├── src/
│   ├── pack_bigearthnet.py    # Streams the compressed archive and packs a subset into HDF5
│   ├── train_ddp.py           # Training on 1 or N GPUs with DDP; logs performance per epoch
│   ├── evaluate.py            # Evaluates checkpoints on the full validation and test sets
│   └── make_charts.py         # Computes speedup/efficiency and draws all charts
├── slurm/
│   ├── download.sbatch        # Downloads the dataset to scratch storage
│   ├── pack.sbatch            # Runs the packing script
│   ├── ddp_train.sbatch       # Launches training with torchrun (GPU count as first argument)
│   ├── eval.sbatch            # Runs the final evaluation
│   └── gpu_test.sbatch        # Checks that 2 GPUs can be allocated in one job
├── results/
│   ├── results.csv            # Per-epoch performance log of all 14 training runs
│   ├── final_eval.csv         # Validation and test metrics of the trained models
│   └── charts/                # All figures and speedup_summary.csv
├── requirements.txt
└── LICENSE
```

## Dataset

[BigEarthNet v2.0](https://zenodo.org/records/10891137) (TU Berlin): 549,488 Sentinel-2 patches over 10 European countries, each 120 × 120 pixels and labeled with one or more of 19 land-cover classes.

This project uses:
- **220,000 patches** randomly sampled from the official splits (fixed seed): 160,000 train, 30,000 validation, 30,000 test
- **4 bands:** B02 (blue), B03 (green), B04 (red), B08 (near-infrared), all at 10 m resolution
- **25.38 GB** after packing into HDF5

The dataset is not included in this repository. Download it from Zenodo (see below).

## Method

**Data preparation.** The archive stores every band of every patch as a separate GeoTIFF, about 6.6 million small files. Extracting it on shared storage was impractical (about 15,000 files in 4 hours, almost entirely I/O wait). `pack_bigearthnet.py` instead streams the compressed archive once with `zstandard` and `tarfile`, decodes only the selected patches and bands in memory, and writes one chunked HDF5 file per split. This took 45.5 minutes for all 220,000 patches. It also saves 5,000 patches as raw GeoTIFFs for the raw-vs-HDF5 comparison.

**Model.** ResNet-18 (torchvision, random initialization) with a 4-channel first layer and a 19-class output layer, trained with `BCEWithLogitsLoss` (multi-label) and AdamW.

**Parallel training.** `train_ddp.py` runs on one or more GPUs with PyTorch DistributedDataParallel, launched by `torchrun`:
- A `DistributedSampler` gives each GPU a non-overlapping shard of the data.
- Each GPU holds a full model replica; gradients are averaged with an NCCL all-reduce during `backward()`.
- The learning rate is scaled linearly with the number of GPUs.
- Rank 0 handles validation, logging and checkpointing.

**Measurement.** Each epoch records wall-clock time, time spent waiting for the DataLoader, throughput, peak GPU memory, an all-reduce timing, loss and validation F1 to a CSV. Timing uses `dist.barrier()` and `torch.cuda.synchronize()`. Comparisons use steady-state epochs (epoch ≥ 1); the first epoch includes cold reads from storage.

**Experiments.** 14 training runs on NVIDIA V100-SXM2-32GB GPUs:
- Baseline (FP32, batch 128, 4 DataLoader workers per GPU) on 1 and 2 GPUs
- Equal total data workers on 2 GPUs
- Raw GeoTIFF vs HDF5 (5,000 patches) on 1 and 2 GPUs
- DataLoader workers: 0, 2, 4, 8
- Mixed precision (AMP) on 1 and 2 GPUs
- Batch size: 64, 128, 256

## Results

### Speedup and efficiency (steady-state epoch time)

| Configuration | 1 GPU (s) | 2 GPUs (s) | Speedup | Efficiency |
|---|---|---|---|---|
| FP32, batch 128, 4 workers per GPU | 50.58 | 24.72 | 2.05× | 102% |
| Same, vs 1 GPU with 8 workers | 48.54 | 24.72 | 1.96× | 98% |
| Equal total workers (4) | 50.58 | 28.76 | 1.76× | 88% |
| Batch 256 | 45.56 | 22.95 | 1.99× | 99% |
| AMP | 31.00 | 16.94 | 1.83× | 92% |
| Raw GeoTIFF files (5k patches) | 19.23 | 16.27 | 1.18× | 59% |

The above-linear baseline result comes from the 2-GPU job also having twice as many DataLoader workers. With equal total workers, efficiency is 88%. AMP scales less efficiently because compute shrinks while communication stays the same (Amdahl's law).

| Raw files vs HDF5 | Data workers |
|---|---|
| ![Raw vs HDF5](results/charts/04_raw_vs_hdf5.png) | ![DataLoader workers](results/charts/05_dataloader_workers.png) |

| Epoch time breakdown | AMP and batch size |
|---|---|
| ![Epoch time breakdown](results/charts/03_epoch_time_breakdown.png) | ![AMP and batch size](results/charts/06_amp_and_batch.png) |

### Model quality (full 30,000-patch test set)

| Run | GPUs | Test micro-F1 | Test macro-F1 | Test mAP |
|---|---|---|---|---|
| FP32, batch 128 | 1 | 0.710 | 0.559 | 0.627 |
| FP32, batch 128 | 2 | 0.668 | 0.505 | 0.600 |
| AMP | 1 | 0.633 | 0.454 | 0.548 |
| AMP | 2 | 0.664 | 0.497 | 0.601 |
| Batch 256 | 1 | 0.682 | 0.516 | 0.604 |
| Batch 256 | 2 | 0.654 | 0.480 | 0.581 |

Validation and test scores match closely (e.g. 0.711 vs 0.710 micro-F1). Models were trained for only 3 epochs, since the focus is performance; 2-GPU runs take half as many optimizer steps per epoch.

## How to run

The scripts were written for Northeastern's Explorer cluster (Slurm). On the cluster, all scripts lived in one folder (`/home/maddula.s/bigearth`), and the Slurm scripts `cd` into it. Paths such as `/home/maddula.s/...` and `/scratch/maddula.s/...` are defaults: change them with command-line flags, or edit the `cd` and path lines in the Slurm scripts to match this repository's layout.

### 1. Environment

```bash
module load anaconda3/2024.06
conda create -n bigearth python=3.11 -y
source activate bigearth
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Use a PyTorch build that matches the cluster's NVIDIA driver. A CUDA 13 build fails on a driver that supports CUDA 12.3; the CUDA 12.4 build works.

### 2. Download and pack the data

```bash
sbatch slurm/download.sbatch      # downloads BigEarthNet-S2.tar.zst and metadata.parquet
sbatch slurm/pack.sbatch          # streams the archive into train/validation/test HDF5 files
```

Do not extract the archive; `pack_bigearthnet.py` reads it directly. A quick test on 200 patches:

```bash
python src/pack_bigearthnet.py --archive BigEarthNet-S2.tar.zst --metadata metadata.parquet \
    --out-dir pack_test --test-run 200 --raw-count 20
```

### 3. Train

```bash
# 1 GPU baseline
sbatch --partition=courses-gpu --gres=gpu:v100-sxm2:1 --cpus-per-task=6 \
    slurm/ddp_train.sbatch 1 --epochs 3 --run-name base_h5_g1

# 2 GPUs with DDP
sbatch slurm/ddp_train.sbatch 2 --epochs 3 --run-name base_h5_g2

# Other experiments
sbatch slurm/ddp_train.sbatch 2 --epochs 3 --amp --run-name amp_h5_g2
sbatch slurm/ddp_train.sbatch 2 --epochs 3 --batch-size 256 --run-name bs256_h5_g2
sbatch slurm/ddp_train.sbatch 2 --epochs 2 --workers 2 --run-name w2_h5_g2
sbatch slurm/ddp_train.sbatch 2 --data-format raw --train-limit 5000 --epochs 3 --run-name raw5k_g2
```

Main options of `train_ddp.py`: `--epochs`, `--batch-size` (per GPU), `--workers` (per GPU), `--amp`, `--data-format {h5,raw}`, `--train-limit`, `--resume`.

On Explorer, `courses-gpu` allows one GPU per job; `gpu-short` allows two GPUs per job with a 2-hour limit. The training script checkpoints every epoch and stops before the time limit, so runs can continue with `--resume`.

### 4. Evaluate and make charts

```bash
sbatch slurm/eval.sbatch
python src/make_charts.py --results results/results.csv --out results/charts
```

## Limitations and future work

- Scaling was measured on 1 and 2 GPUs only (cluster limit of 2 GPUs per job).
- Each configuration was run once; repeated runs would quantify run-to-run variation.
- Training was limited to 3 epochs, and 4 of 12 spectral bands were used.
- Next steps: 4+ GPUs and multiple nodes, FSDP, all 12 bands, longer training with learning-rate warm-up.

## References

1. G. Sumbul et al., "BigEarthNet: A Large-Scale Benchmark Archive for Remote Sensing Image Understanding," IGARSS 2019.
2. K. Clasen et al., "reBEN: Refined BigEarthNet Dataset for Remote Sensing Image Analysis," IGARSS 2025. Dataset: https://zenodo.org/records/10891137
3. K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016.
4. S. Li et al., "PyTorch Distributed: Experiences on Accelerating Data Parallel Training," VLDB 2020.
5. P. Micikevicius et al., "Mixed Precision Training," ICLR 2018.

## Acknowledgments

Final project for CSYE 7105 (High-Performance Parallel Machine Learning and AI), Northeastern University, Fall 2026. Computing resources were provided by Northeastern University Research Computing (Explorer cluster).

## Author

**Sathwik Reddy Maddula**, M.S. in Information Systems, Northeastern University
[LinkedIn](https://www.linkedin.com/in/sathwik-maddula) · [GitHub](https://github.com/SathwikMaddula19)
