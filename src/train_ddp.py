"""
train_ddp.py
CSYE7105 Team 9 - Sathwik Reddy Maddula

Multi-label land-use classification on BigEarthNet (4 bands: B02, B03, B04, B08)
with PyTorch DistributedDataParallel (DDP). The same script runs on 1 GPU
(baseline) or several GPUs (parallel):

    torchrun --standalone --nproc_per_node=1 train_ddp.py --data-format h5 ...
    torchrun --standalone --nproc_per_node=2 train_ddp.py --data-format h5 ...

Each epoch appends one row of performance metrics to a results CSV:
epoch time, data-loading wait time, throughput (images/s), peak GPU memory,
estimated gradient all-reduce time, training loss, and validation F1 scores.
Checkpoints are saved every epoch so runs can resume within the 2-hour
time limit of the gpu-short partition.
"""

import argparse
import csv
import os
import socket
import time
from datetime import datetime

import h5py
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision
from sklearn.metrics import f1_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

SCALE = 10000.0  # Sentinel-2 L2A reflectance values are stored as integers ~0-10000


# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------
class H5Dataset(Dataset):
    """Reads patches from one packed HDF5 file. Each DataLoader worker opens its own handle."""

    def __init__(self, path, limit=0):
        self.path = path
        with h5py.File(path, "r") as f:
            self.n = f["images"].shape[0]
            self.classes = list(f.attrs["classes"])
        if limit > 0:
            self.n = min(self.n, limit)
        self.f = None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.f is None:
            self.f = h5py.File(self.path, "r")
        img = self.f["images"][i].astype(np.float32) / SCALE
        y = self.f["labels"][i].astype(np.float32)
        return torch.from_numpy(img), torch.from_numpy(y)


class RawTifDataset(Dataset):
    """Reads each patch from individual GeoTIFF band files (the 'many small files' baseline)."""

    def __init__(self, raw_dir, index_csv, classes, bands, limit=0):
        import rasterio  # imported here so the HDF5 path does not need it
        self.rasterio = rasterio
        df = pd.read_csv(index_csv)
        if limit > 0:
            df = df.iloc[:limit]
        self.ids = df["patch_id"].tolist()
        self.labels = df["labels"].tolist()
        self.raw_dir = raw_dir
        self.bands = bands
        self.class_idx = {c: i for i, c in enumerate(classes)}
        self.n_classes = len(classes)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        pid = self.ids[i]
        arrs = []
        for b in self.bands:
            with self.rasterio.open(os.path.join(self.raw_dir, pid, f"{pid}_{b}.tif")) as src:
                arrs.append(src.read(1))
        img = np.stack(arrs).astype(np.float32) / SCALE
        y = np.zeros(self.n_classes, dtype=np.float32)
        for lab in str(self.labels[i]).split("|"):
            if lab in self.class_idx:
                y[self.class_idx[lab]] = 1.0
        return torch.from_numpy(img), torch.from_numpy(y)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def build_model(arch, in_ch, n_classes):
    """torchvision ResNet with its first layer changed to accept in_ch spectral bands."""
    model = getattr(torchvision.models, arch)(weights=None)
    model.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def setup_distributed():
    """Initialise DDP when launched with torchrun; otherwise run as a single process."""
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank)
    return rank, world, local_rank


def is_dist():
    return dist.is_available() and dist.is_initialized()


def estimate_allreduce_ms(model, device, repeats=10):
    """Time an all-reduce of a tensor the size of all gradients (communication cost per step)."""
    if not is_dist():
        return 0.0
    n_params = sum(p.numel() for p in model.parameters())
    buf = torch.zeros(n_params, device=device)
    for _ in range(3):  # warm-up
        dist.all_reduce(buf)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(repeats):
        dist.all_reduce(buf)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / repeats * 1000.0


@torch.no_grad()
def evaluate(model, loader, device, amp):
    """Validation on rank 0 only. Returns micro and macro F1 at threshold 0.5."""
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x)
        preds.append((torch.sigmoid(out.float()) > 0.5).cpu().numpy())
        targets.append(y.numpy())
    p, t = np.concatenate(preds), np.concatenate(targets)
    model.train()
    return (f1_score(t, p, average="micro", zero_division=0),
            f1_score(t, p, average="macro", zero_division=0))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/scratch/maddula.s/bigearthnet_h5")
    ap.add_argument("--data-format", choices=["h5", "raw"], default="h5")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128, help="Per-GPU batch size")
    ap.add_argument("--lr", type=float, default=1e-3, help="Base LR, scaled by number of GPUs")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers per GPU")
    ap.add_argument("--amp", action="store_true", help="Use mixed precision")
    ap.add_argument("--train-limit", type=int, default=0, help="Use only N training patches (0 = all)")
    ap.add_argument("--val-limit", type=int, default=10000)
    ap.add_argument("--run-name", default="")
    ap.add_argument("--results-csv", default="/home/maddula.s/bigearth/results/results.csv")
    ap.add_argument("--checkpoint-dir", default="/scratch/maddula.s/checkpoints")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--time-limit-min", type=float, default=110,
                    help="Stop cleanly before this many minutes (gpu-short max is 120)")
    args = ap.parse_args()

    job_start = time.time()
    rank, world, local_rank = setup_distributed()
    device = torch.device("cuda", local_rank)
    torch.backends.cudnn.benchmark = True
    bands = ["B02", "B03", "B04", "B08"]

    run_name = args.run_name or (f"{args.data_format}_g{world}_bs{args.batch_size}"
                                 f"_w{args.workers}{'_amp' if args.amp else ''}")

    # ----- Data -----
    val_ds = H5Dataset(os.path.join(args.data_dir, "validation.h5"), args.val_limit)
    classes = val_ds.classes
    if args.data_format == "h5":
        train_ds = H5Dataset(os.path.join(args.data_dir, "train.h5"), args.train_limit)
    else:
        train_ds = RawTifDataset(os.path.join(args.data_dir, "raw"),
                                 os.path.join(args.data_dir, "raw_index.csv"),
                                 classes, bands, args.train_limit)

    sampler = DistributedSampler(train_ds, shuffle=True) if is_dist() else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              shuffle=(sampler is None), num_workers=args.workers,
                              pin_memory=True, drop_last=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    # ----- Model, loss, optimizer -----
    model = build_model(args.arch, len(bands), len(classes)).to(device)
    if is_dist():
        model = DDP(model, device_ids=[local_rank])
    core = model.module if is_dist() else model
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr * world)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    # ----- Resume from checkpoint -----
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(args.checkpoint_dir, f"{run_name}.pt")
    start_epoch = 0
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        core.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"] + 1
        if rank == 0:
            print(f"Resumed from {ckpt_path} at epoch {start_epoch}", flush=True)

    if rank == 0:
        gpu = torch.cuda.get_device_name(device)
        print(f"Run {run_name} | GPUs: {world} x {gpu} | train samples: {len(train_ds)} "
              f"| per-GPU batch: {args.batch_size} | workers/GPU: {args.workers} "
              f"| AMP: {args.amp}", flush=True)
        os.makedirs(os.path.dirname(args.results_csv), exist_ok=True)
        new_file = not os.path.exists(args.results_csv)
        csv_f = open(args.results_csv, "a", newline="")
        writer = csv.writer(csv_f)
        if new_file:
            writer.writerow(["timestamp", "run_name", "host", "gpu", "world_size", "data_format",
                             "batch_per_gpu", "workers", "amp", "epoch", "train_samples",
                             "epoch_time_s", "data_wait_s", "compute_s", "throughput_img_s",
                             "peak_mem_gb", "allreduce_ms", "train_loss",
                             "val_micro_f1", "val_macro_f1"])

    last_epoch_time = 0.0
    for epoch in range(start_epoch, args.epochs):
        # Stop before the time limit so the job ends cleanly with a checkpoint
        elapsed_min = (time.time() - job_start) / 60
        if elapsed_min + last_epoch_time / 60 * 1.2 > args.time_limit_min:
            if rank == 0:
                print(f"Stopping before epoch {epoch} to stay within the time limit. "
                      f"Resubmit with --resume to continue.", flush=True)
            break

        if sampler is not None:
            sampler.set_epoch(epoch)
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        data_wait, n_seen, loss_sum, n_batches = 0.0, 0, 0.0, 0

        if is_dist():
            dist.barrier()
        torch.cuda.synchronize()
        t_epoch = time.perf_counter()
        t_fetch = time.perf_counter()

        for x, y in train_loader:
            data_wait += time.perf_counter() - t_fetch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            # Simple GPU-side augmentation: random horizontal/vertical flips
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[2])

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()   # DDP all-reduces gradients during backward
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item()
            n_batches += 1
            n_seen += x.size(0)
            t_fetch = time.perf_counter()

        torch.cuda.synchronize()
        if is_dist():
            dist.barrier()
        epoch_time = time.perf_counter() - t_epoch
        last_epoch_time = epoch_time

        # Combine metrics across GPUs
        stats = torch.tensor([n_seen, loss_sum, n_batches, data_wait], device=device,
                             dtype=torch.float64)
        if is_dist():
            dist.all_reduce(stats)
        total_seen = stats[0].item()
        mean_loss = stats[1].item() / max(stats[2].item(), 1)
        mean_wait = stats[3].item() / world
        peak_mem = torch.cuda.max_memory_allocated(device) / 1e9
        allreduce_ms = estimate_allreduce_ms(core, device)

        if rank == 0:
            micro, macro = evaluate(core, val_loader, device, args.amp)
            throughput = total_seen / epoch_time
            print(f"Epoch {epoch} | time {epoch_time:.1f}s | data wait {mean_wait:.1f}s | "
                  f"{throughput:.0f} img/s | peak mem {peak_mem:.2f} GB | "
                  f"all-reduce {allreduce_ms:.2f} ms | loss {mean_loss:.4f} | "
                  f"val micro-F1 {micro:.4f} macro-F1 {macro:.4f}", flush=True)
            writer.writerow([datetime.now().isoformat(timespec="seconds"), run_name,
                             socket.gethostname(), torch.cuda.get_device_name(device), world,
                             args.data_format, args.batch_size, args.workers, args.amp, epoch,
                             len(train_ds), round(epoch_time, 2), round(mean_wait, 2),
                             round(epoch_time - mean_wait, 2), round(throughput, 1),
                             round(peak_mem, 3), round(allreduce_ms, 3), round(mean_loss, 5),
                             round(micro, 4), round(macro, 4)])
            csv_f.flush()
            torch.save({"model": core.state_dict(), "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch}, ckpt_path)
        if is_dist():
            dist.barrier()

    if rank == 0:
        csv_f.close()
        print(f"Finished {run_name} in {(time.time() - job_start) / 60:.1f} min", flush=True)
    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
