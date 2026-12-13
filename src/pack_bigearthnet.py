"""
pack_bigearthnet.py
CSYE7105 Team 9 - Sathwik Reddy Maddula

Streams the BigEarthNet v2.0 Sentinel-2 archive (BigEarthNet-S2.tar.zst)
WITHOUT extracting it to millions of small files. It keeps a random subset of
patches and a chosen set of bands, and writes them into one HDF5 file per split.

It also writes a small set of raw GeoTIFF files (a few thousand training
patches) so the project can compare "raw small files" vs. "packed HDF5" loading.

Outputs (in --out-dir):
    train.h5, validation.h5, test.h5
        images     uint16 [N, n_bands, 120, 120]
        labels     uint8  [N, n_classes]  (multi-hot)
        patch_ids  string [N]
        attrs: bands, classes
    raw/<patch_id>/<patch_id>_<band>.tif   (raw subset, training patches only)
    raw_index.csv                           (patch_id + labels for the raw subset)
    subset.csv                              (every selected patch_id, split, labels)
"""

import argparse
import csv
import os
import tarfile
import time

import h5py
import numpy as np
import pandas as pd
import zstandard as zstd
from rasterio.io import MemoryFile


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True, help="Path to BigEarthNet-S2.tar.zst")
    p.add_argument("--metadata", required=True, help="Path to metadata.parquet")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bands", nargs="+", default=["B02", "B03", "B04", "B08"])
    p.add_argument("--n-train", type=int, default=160000)
    p.add_argument("--n-val", type=int, default=30000)
    p.add_argument("--n-test", type=int, default=30000)
    p.add_argument("--raw-count", type=int, default=5000,
                   help="Number of training patches to also save as raw .tif files")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-run", type=int, default=0,
                   help="If > 0, stop after this many patches (quick test)")
    return p.parse_args()


def select_subset(meta, n_per_split, seed):
    """Random sample per split with a fixed seed, so every run uses the same patches."""
    parts = []
    for split, n in n_per_split.items():
        rows = meta[meta["split"] == split]
        n = min(n, len(rows))
        parts.append(rows.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True)


def decode_tif(data):
    with MemoryFile(data) as mem:
        with mem.open() as src:
            return src.read(1)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    raw_dir = os.path.join(args.out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    t_start = time.time()

    # ---------- 1. Choose the subset from the metadata ----------
    meta = pd.read_parquet(args.metadata)
    print(f"Metadata patches: {len(meta)}", flush=True)
    classes = sorted({lab for labs in meta["labels"] for lab in labs})
    class_idx = {c: i for i, c in enumerate(classes)}
    print(f"Classes ({len(classes)}): {classes}", flush=True)

    n_per_split = {"train": args.n_train, "validation": args.n_val, "test": args.n_test}
    subset = select_subset(meta, n_per_split, args.seed)
    print(subset["split"].value_counts().to_string(), flush=True)

    # Pick which training patches also get saved as raw files
    train_ids = subset.loc[subset["split"] == "train", "patch_id"]
    raw_ids = set(train_ids.sample(n=min(args.raw_count, len(train_ids)),
                                   random_state=args.seed))

    info = {}  # patch_id -> (split, multi-hot labels)
    for pid, split, labs in zip(subset["patch_id"], subset["split"], subset["labels"]):
        y = np.zeros(len(classes), dtype=np.uint8)
        for lab in labs:
            y[class_idx[lab]] = 1
        info[pid] = (split, y)

    with open(os.path.join(args.out_dir, "subset.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patch_id", "split", "labels"])
        for pid, split, labs in zip(subset["patch_id"], subset["split"], subset["labels"]):
            w.writerow([pid, split, "|".join(labs)])

    # ---------- 2. Create one HDF5 file per split ----------
    n_bands = len(args.bands)
    band_pos = {b: i for i, b in enumerate(args.bands)}
    counts = subset["split"].value_counts().to_dict()
    h5 = {}
    for split, n in counts.items():
        f = h5py.File(os.path.join(args.out_dir, f"{split}.h5"), "w")
        f.create_dataset("images", shape=(n, n_bands, 120, 120), dtype="uint16",
                         chunks=(1, n_bands, 120, 120), maxshape=(None, n_bands, 120, 120))
        f.create_dataset("labels", shape=(n, len(classes)), dtype="uint8",
                         maxshape=(None, len(classes)))
        f.create_dataset("patch_ids", shape=(n,), dtype=h5py.string_dtype(), maxshape=(None,))
        f.attrs["bands"] = args.bands
        f.attrs["classes"] = classes
        h5[split] = f
    next_index = {split: 0 for split in counts}

    # ---------- 3. Stream through the archive ----------
    total_needed = len(info) if args.test_run <= 0 else min(args.test_run, len(info))
    buffers = {}       # patch_id -> {band: array}
    written = 0
    raw_written = 0
    raw_rows = []
    members_seen = 0

    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    with open(args.archive, "rb") as fh, dctx.stream_reader(fh) as reader:
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            for member in tar:
                members_seen += 1
                if not member.isfile() or not member.name.endswith(".tif"):
                    continue
                pid = os.path.basename(os.path.dirname(member.name))
                if pid not in info:
                    continue
                band = os.path.basename(member.name)[len(pid) + 1:-4]  # e.g. B02
                if band not in band_pos:
                    continue

                data = tar.extractfile(member).read()
                buffers.setdefault(pid, {})[band] = decode_tif(data)

                if pid in raw_ids:
                    pdir = os.path.join(raw_dir, pid)
                    os.makedirs(pdir, exist_ok=True)
                    with open(os.path.join(pdir, f"{pid}_{band}.tif"), "wb") as out:
                        out.write(data)

                if len(buffers[pid]) == n_bands:
                    split, y = info[pid]
                    i = next_index[split]
                    img = np.stack([buffers[pid][b] for b in args.bands]).astype(np.uint16)
                    h5[split]["images"][i] = img
                    h5[split]["labels"][i] = y
                    h5[split]["patch_ids"][i] = pid
                    next_index[split] += 1
                    del buffers[pid]
                    written += 1

                    if pid in raw_ids:
                        raw_written += 1
                        raw_rows.append([pid, "|".join(classes[j] for j in np.flatnonzero(y))])

                    if written % 5000 == 0:
                        el = time.time() - t_start
                        print(f"[{el/60:6.1f} min] patches written: {written}/{total_needed} "
                              f"({written/el:.1f}/s), raw: {raw_written}, "
                              f"archive members read: {members_seen}", flush=True)

                    if written >= total_needed:
                        break

    # ---------- 4. Finish ----------
    for split, f in h5.items():
        n_done = next_index[split]
        if n_done < f["images"].shape[0]:
            print(f"Note: {split} has {n_done} of {f['images'].shape[0]} patches; trimming.",
                  flush=True)
            for name in ("images", "labels", "patch_ids"):
                f[name].resize((n_done,) + f[name].shape[1:])
        f.attrs["n_valid"] = n_done
        f.close()

    with open(os.path.join(args.out_dir, "raw_index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patch_id", "labels"])
        w.writerows(raw_rows)

    el = time.time() - t_start
    print(f"DONE in {el/60:.1f} min. Patches written: {written}, raw patches: {raw_written}",
          flush=True)
    for split in next_index:
        path = os.path.join(args.out_dir, f"{split}.h5")
        print(f"  {split}: {next_index[split]} patches, {os.path.getsize(path)/1e9:.2f} GB",
              flush=True)


if __name__ == "__main__":
    main()
