#!/usr/bin/env python3
"""Raw clips -> the window caches that training reads (anchor_attention/raw.py; the same records that a `raw: true`
source builds on the fly).

    python src/scripts/precompute.py --config src/configs/train.yaml --raw data/mw_dataset \
        --captions data/mw_dataset/captions.jsonl --out data/mw_dataset_precomputed
    multi-GPU: torchrun --standalone --nproc_per_node=N src/scripts/precompute.py ...   (windows split across ranks)

Per window: win/, ref_frames/, depth_init/, depth_target/ and (with a caption) text/ under --out. A window whose files exist is
skipped, so a rerun resumes.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchor_attention.data import keep  # noqa: E402
from anchor_attention.raw import RawEncoder, RawWindows, record_paths, save_record  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="for paths.wan_ckpt (VAE, umt5-xxl)")
    ap.add_argument("--raw", required=True, help="root of the raw clips")
    ap.add_argument("--out", required=True, help="cache root")
    ap.add_argument("--step", type=int, default=1, help="raw frames per sample (1 = every frame)")
    ap.add_argument("--split", default=None, help="<split>_clips of <raw>/split.json (default: every clip)")
    ap.add_argument("--captions", default=None, help="captions jsonl, or a directory of captions*.jsonl")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = OmegaConf.load(args.config)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local); dev = torch.device("cuda", local)

    ds = RawWindows(args.raw, args.step, args.split, args.captions)
    clips = sorted({w["clip_dir"] for w in ds.windows})                         # a rank owns whole clips
    mine = {c for i, c in enumerate(clips) if i % world == rank}

    def done(w):
        paths = record_paths(args.out, w["index"])
        need = ["win", "ref", "depth_init", "depth_target"]
        need += ["text"] if (w["clip_dir"], w["start"]) in ds.captions else []
        return all(paths[k].exists() for k in need)

    todo = [i for i, w in enumerate(ds.windows) if w["clip_dir"] in mine and not done(w)][:args.limit]
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] [r{rank}] {m}", flush=True)
    log(f"{len(ds)} windows, {len(ds.captions)} captions | todo {len(todo)} -> {args.out}")
    if not todo:
        return
    enc = RawEncoder(cfg.paths.wan_ckpt, dev, text=bool(ds.captions))
    loader = DataLoader(Subset(ds, todo), batch_size=1, shuffle=False, num_workers=args.workers, collate_fn=keep)
    t0 = time.time()
    for n, (item,) in enumerate(loader, 1):
        save_record(enc(item), args.out)
        if n % 50 == 0 or n == len(todo):
            el = time.time() - t0
            log(f"{n}/{len(todo)} | {el / n:.2f} s/window | eta {(len(todo) - n) * el / n / 3600:.2f} h")


if __name__ == "__main__":
    main()
