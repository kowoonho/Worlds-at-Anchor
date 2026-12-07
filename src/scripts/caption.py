#!/usr/bin/env python3
"""Qwen3-VL captions of raw windows (anchor_attention/captions.py) -> captions jsonl, the `captions` input of a raw
source, of src/scripts/precompute.py and of src/scripts/sample.py.

    python src/scripts/caption.py --raw data/mw_dataset/training_samples \
        --model checkpoints/Qwen3-VL-8B-Instruct --out data/captions/train
    several GPUs: one process per GPU with --shards N --shard k (each appends to <out>/captions.shard<k>.jsonl)
    evaluation clips: --eval (one caption per clip, from the first chunk: frames 0 .. 48)

Per window: five frames of each agent over the target chunk (its latent frames 0, 3, 6, 9, 12), resized to 320 x 576
and then to 448 x 256 tiles; greedy decoding; a rejected answer is asked again with a new style, up to --retries times.
Rows: {"index", "clip_dir", "start", "frames", "scene", "view1", "view2", "ok", ...}. Windows with an "ok" row are
skipped, so a rerun resumes.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchor_attention.captions import TILE, caption_window, load_qwen  # noqa: E402
from anchor_attention.constants import INIT_ROW, H, W, WINDOW  # noqa: E402
from anchor_attention.raw import ROLES, clip_info, list_eval_windows, list_raw_windows  # noqa: E402
from anchor_attention.video_io import decode_frames, resize_crop  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="root of the raw clips")
    ap.add_argument("--out", required=True, help="output directory (captions*.jsonl)")
    ap.add_argument("--model", default="checkpoints/Qwen3-VL-8B-Instruct")
    ap.add_argument("--step", type=int, default=1, help="raw frames per sample (1 = every frame)")
    ap.add_argument("--split", default=None, help="<split>_clips of <raw>/split.json (default: every clip)")
    ap.add_argument("--eval", action="store_true", help="evaluation clips (one caption per clip, for sample.py)")
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import torch
    from PIL import Image
    if args.eval:                                   # frames 0, 12, .., 48 of the first chunk
        wins, offsets = list_eval_windows(args.raw, args.split), list(range(0, 49, 12))
    else:                                           # samples 48, 60, .., 96 = the target chunk
        wins, offsets = list_raw_windows(args.raw, args.step, args.split), \
            [s * args.step for s in range(INIT_ROW, WINDOW, 12)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for p in out.glob("captions*.jsonl"):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("ok"):
                done.add((r["clip_dir"], int(r["start"])))
    todo = [w for w in wins[args.shard::args.shards] if (w["clip_dir"], w["start"]) not in done][:args.limit]
    print(f"[caption {args.shard}/{args.shards}] {len(wins)} windows | todo {len(todo)}", flush=True)
    if not todo:
        return
    dev = torch.device("cuda")
    model, processor = load_qwen(args.model, dev)
    name = "captions.jsonl" if args.shards == 1 else f"captions.shard{args.shard}.jsonl"
    t0, n_ok = time.time(), 0
    with (out / name).open("a") as fh:
        for n, w in enumerate(todo, 1):
            frames = [w["start"] + o for o in offsets]
            videos = clip_info(str(Path(args.raw) / w["clip_dir"]))[0]
            images = [Image.fromarray(f).resize(TILE, Image.BICUBIC)
                      for r in ROLES for f in resize_crop(decode_frames(videos[r], frames), H, W)]
            row = caption_window(model, processor, images, random.Random(args.seed * 1_000_003 + w["index"] * 7), dev,
                                 args.retries)
            n_ok += row["ok"]
            fh.write(json.dumps({"index": w["index"], "clip_dir": w["clip_dir"], "start": w["start"], "frames": frames,
                                 "model": Path(args.model).name, **row}, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 20 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"[caption {args.shard}] {n}/{len(todo)} | ok {n_ok} | {el / n:.2f} s/window | "
                      f"eta {(len(todo) - n) * el / n / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
