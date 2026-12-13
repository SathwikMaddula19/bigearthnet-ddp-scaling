"""
evaluate.py
CSYE7105 Team 9 - Sathwik Reddy Maddula

Loads trained checkpoints and evaluates them on the FULL validation set (30,000
patches) and FULL test set (30,000 patches), so that all 220,000 packed patches
are used in the project (160k train + 30k validation + 30k test).

Metrics: micro-F1, macro-F1 (threshold 0.5) and mean average precision (mAP).
Results are written to /home/maddula.s/bigearth/results/final_eval.csv

Usage:
    python evaluate.py --runs base_h5_g1 base_h5_g2 amp_h5_g1 amp_h5_g2
"""

import argparse
import csv
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader

from train_ddp import H5Dataset, build_model  # reuse the exact dataset and model code


@torch.no_grad()
def run_eval(model, loader, device):
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        probs.append(torch.sigmoid(model(x).float()).cpu().numpy())
        targets.append(y.numpy())
    p, t = np.concatenate(probs), np.concatenate(targets)
    pred = (p > 0.5).astype(np.float32)
    # mAP over classes that appear at least once in this split
    present = t.sum(axis=0) > 0
    return {
        "micro_f1": f1_score(t, pred, average="micro", zero_division=0),
        "macro_f1": f1_score(t, pred, average="macro", zero_division=0),
        "mAP": average_precision_score(t[:, present], p[:, present], average="macro"),
        "n": len(t),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="Run names (checkpoint file names)")
    ap.add_argument("--data-dir", default="/scratch/maddula.s/bigearthnet_h5")
    ap.add_argument("--checkpoint-dir", default="/scratch/maddula.s/checkpoints")
    ap.add_argument("--out", default="/home/maddula.s/bigearth/results/final_eval.csv")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda")
    splits = {s: H5Dataset(os.path.join(args.data_dir, f"{s}.h5")) for s in ("validation", "test")}
    loaders = {s: DataLoader(d, batch_size=256, shuffle=False, num_workers=args.workers,
                             pin_memory=True) for s, d in splits.items()}
    n_classes = len(splits["test"].classes)

    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["run_name", "split", "n_samples", "micro_f1", "macro_f1", "mAP", "eval_time_s"])
        for run in args.runs:
            ckpt = os.path.join(args.checkpoint_dir, f"{run}.pt")
            if not os.path.exists(ckpt):
                print(f"Skipping {run}: no checkpoint at {ckpt}", flush=True)
                continue
            model = build_model("resnet18", 4, n_classes).to(device)
            state = torch.load(ckpt, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            for split, loader in loaders.items():
                t = time.time()
                m = run_eval(model, loader, device)
                el = time.time() - t
                print(f"{run:15s} {split:10s} n={m['n']}  micro-F1 {m['micro_f1']:.4f}  "
                      f"macro-F1 {m['macro_f1']:.4f}  mAP {m['mAP']:.4f}  ({el:.1f}s)", flush=True)
                w.writerow([run, split, m["n"], round(m["micro_f1"], 4), round(m["macro_f1"], 4),
                            round(m["mAP"], 4), round(el, 1)])
                f.flush()


if __name__ == "__main__":
    main()
