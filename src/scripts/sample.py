#!/usr/bin/env python3
"""Autoregressive rollout of a trained checkpoint on evaluation clips (src/anchor_attention/rollout.py), with PSNR /
SSIM / LPIPS per chunk.

    python src/scripts/sample.py --config src/configs/eval.yaml
    (every key of the config's `eval` block can be overridden: --ckpt, --dataset-root, --captions, --out, --indices,
     --chunks, --steps, --guide, --seed)
    multi-GPU: torchrun --standalone --nproc_per_node=N src/scripts/sample.py ...   (clips split across ranks)

Clips: every clip under eval.dataset_root with at least 1 + 48 x chunks frames; the model gets frame 0 of each agent,
the cameras and the clip's caption (eval.captions, written by src/scripts/caption.py --eval; none = empty prompt).
Per clip: <out>/<clip>.mp4 (rows = agents, columns = GT | rollout), <out>/<clip>.pt (latents, history picks, metrics);
<out>/summary.json: the mean per chunk over all clips.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchor_attention import wan  # noqa: E402
from anchor_attention.captions import load_captions  # noqa: E402
from anchor_attention.data import pad_text  # noqa: E402
from anchor_attention.depth import MapAnythingDepth  # noqa: E402
from anchor_attention.anchor_attention import AnchorAttentionConfig  # noqa: E402
from anchor_attention.model import load_checkpoint, load_model  # noqa: E402
from anchor_attention.raw import list_eval_windows  # noqa: E402
from anchor_attention.rollout import CHUNK, load_window, rollout_window  # noqa: E402
from anchor_attention.video_io import write_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--dataset-root", default=None, help="root of the evaluation clips")
    ap.add_argument("--captions", default=None, help="captions jsonl, or a directory of captions*.jsonl")
    ap.add_argument("--indices", default=None, help="comma-separated clip indices in path order (default: all)")
    ap.add_argument("--chunks", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--guide", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = OmegaConf.load(args.config)
    ec = OmegaConf.to_container(cfg.eval, resolve=True)                         # command line > config
    ec.update({k: v for k, v in vars(args).items() if k != "config" and v is not None})
    if isinstance(ec.get("indices"), str):
        ec["indices"] = [int(i) for i in ec["indices"].split(",")]
    missing = [k for k in ("ckpt", "dataset_root", "out") if not ec.get(k)]
    if missing:
        ap.error(f"set eval.{missing[0]} in the config or pass --{missing[0]}")
    chunks, steps, guide, seed = int(ec["chunks"]), int(ec["steps"]), float(ec["guide"]), int(ec.get("seed", 0))

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        import torch.distributed as dist
        dist.init_process_group("nccl")
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local); dev = torch.device("cuda", local)
    if not wan.has_flash_attn():
        wan.use_sdpa()

    root, out = ec["dataset_root"], Path(ec["out"])
    wins = list_eval_windows(root, chunks=chunks)
    if ec.get("indices"):
        want = {int(i) for i in ec["indices"]}
        wins = [w for w in wins if w["index"] in want]
    name = lambda w: w["clip_dir"].replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] [r{rank}] {m}", flush=True)
    mine = wins[rank::world]

    # captions -> umt5-xxl contexts (the text encoder is released before the DiT is loaded)
    caps = load_captions(ec["captions"]) if ec.get("captions") else {}
    ctx = {}
    if any((w["clip_dir"], 0) in caps for w in mine):
        t5 = wan.load_text_encoder(cfg.paths.wan_ckpt, dev)
        with torch.no_grad():
            for w in mine:
                if (w["clip_dir"], 0) in caps:
                    e = t5(list(caps[(w["clip_dir"], 0)]), dev)
                    ctx[w["index"]] = torch.stack([pad_text(x.float().cpu()) for x in e])
        del t5
        torch.cuda.empty_cache()

    dit = load_model(cfg.paths.wan_ckpt, device=str(dev),
                     anchor_cfg=AnchorAttentionConfig(**OmegaConf.to_container(cfg.model.anchor_attention, resolve=True)))
    step = load_checkpoint(dit, ec["ckpt"])
    dit.eval().requires_grad_(False)
    vae = wan.load_vae(Path(cfg.paths.wan_ckpt) / "Wan2.2_VAE.pth", dev)
    depth = MapAnythingDepth(dev)
    empty_ctx = pad_text(torch.load(cfg.paths.empty_text, map_location="cpu", weights_only=False)["context"])
    sampling_cfg = OmegaConf.to_container(cfg.model.anchor_sampling, resolve=True)

    log(f"step {step}: {len(wins)} clips ({len(ctx)}/{len(mine)} of this rank with a caption) x {chunks} chunks, "
        f"{steps} Euler steps, CFG {guide} -> {out}")
    for w in mine:
        gt, pix, lats, picks, metrics = rollout_window(
            dit, vae, depth, load_window(root, w["clip_dir"], w["index"], chunks), ctx.get(w["index"]), empty_ctx, dev,
            chunks=chunks, steps=steps, shift=float(cfg.diffusion.shift), guide=guide, seed=seed,
            sampling_cfg=sampling_cfg, cam_scale=float(cfg.data.cam_scale),
            temporal_offset=int(cfg.rope.temporal_offset), log=log)
        write_video(out / f"{name(w)}.mp4", gt, pix, CHUNK)
        torch.save({"index": w["index"], "clip": w["clip_dir"], "lat": lats, "hist": picks, "metrics": metrics,
                    "step": step}, out / f"{name(w)}.pt")
    if world > 1:
        dist.barrier()
    if rank == 0:
        rows = [torch.load(out / f"{name(w)}.pt", weights_only=False)["metrics"] for w in wins]
        summ = {"step": step, "clips": len(rows), "per_chunk": [
            {key: float(np.mean([m[k][a][key] for m in rows for a in range(2)])) for key in ("psnr", "ssim", "lpips")}
            for k in range(chunks)]}
        json.dump(summ, open(out / "summary.json", "w"), indent=1)
        for k, m in enumerate(summ["per_chunk"]):
            log(f"chunk {k}: PSNR {m['psnr']:.2f}  SSIM {m['ssim']:.3f}  LPIPS {m['lpips']:.3f}")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
