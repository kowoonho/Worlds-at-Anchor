#!/usr/bin/env python3
"""Train the two-agent world model with 3D Anchor Attention (data parallel, replicated AdamW).

    torchrun --standalone --nproc_per_node=8 src/scripts/train.py --config src/configs/train.yaml

Loss: L_flow (w(sigma)-weighted flow-matching MSE on both agents' target latents 1..12) + depth_loss_weight x L_depth
(log-depth L1 of the unobserved anchors at every refinement stage).
Checkpoints in output_dir: step<N>.pt every save_every steps and last.pt / last_opt.pt every last_every steps (trainable
tensors only, {"trainable", "step", "config"}); a run resumes from last.pt automatically.
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchor_attention.data import SampleBuilder, build_dataset, collate, finish, keep  # noqa: E402
from anchor_attention.diffusion import NoiseLevelSampler, depth_loss, flow_loss, noisy_inputs  # noqa: E402
from anchor_attention.anchor_attention import AnchorAttentionConfig, refinement_blocks  # noqa: E402
from anchor_attention.model import TRAINABLE_GROUPS, batch_anchors, forward, load_model, setup_trainable, token_freqs  # noqa: E402
from anchor_attention.optim import DDPAdamW  # noqa: E402


def log(msg, rank):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def text_context(batch, empty, p, rng, dev):
    """Text dropout per sample: w.p. p both captions become the empty prompt (a missing caption is always empty)."""
    ctx = batch["context"].clone()
    for i in range(ctx.shape[0]):
        drop = rng.random() < p
        for a in range(ctx.shape[1]):
            if drop or not batch["has_text"][i, a]:
                ctx[i, a] = empty
    return ctx.to(dev)


def model_inputs(batch, sigma, dev, cond_noise, noise=None, cond_eps=None):
    target, hist, first, x0, eps = noisy_inputs(batch, sigma, dev, cond_noise, noise, cond_eps)
    return {"target": target, "hist": hist, "first": first, "timestep": sigma.float() * 1000,
            "cam": batch["cam"].to(dev), "hist_agent": batch["hist_agent"].to(dev),
            "hist_rank": batch["hist_rank"].to(dev), "anchors": batch_anchors(batch["geo"], dev), "x0": x0, "eps": eps}


def run_model(dit, inp, ctx, cfg, grad_ckpt, ckpt_blocks=None, depth_preds=None):
    freqs = token_freqs(dit, inp["hist_agent"], inp["hist_rank"], int(cfg.rope.temporal_offset))
    pred = forward(dit, inp["target"], inp["hist"], inp["first"], inp["timestep"], ctx, inp["cam"], inp["hist_agent"],
                   freqs, inp["anchors"], grad_ckpt=grad_ckpt, ckpt_blocks=ckpt_blocks, depth_preds=depth_preds)
    return flow_loss(pred, inp["x0"], inp["eps"])                              # B 2


@torch.no_grad()
def validate(dit, val_set, fin, empty, dev, cfg, rank, world):
    """Flow loss per agent over this rank's share of the windows (fixed noise per window and sigma, clean conditions)
    + the log-depth error of the unobserved anchors as sampled and after every refinement stage."""
    dit.eval()
    n_st = len(refinement_blocks(dit.anchor_encoder.cfg, len(dit.blocks)))
    tot, ptot = torch.zeros(3, device=dev), torch.zeros(n_st + 2, device=dev)
    for j in range(rank, len(val_set), world):
        b = collate([fin(val_set[j])])
        ctx = text_context(b, empty, 0.0, random.Random(0), dev)
        for s in cfg.val.sigmas:
            g = torch.Generator(device=dev).manual_seed(1234 + j)
            noise = torch.randn(b["target"].shape, generator=g, device=dev)
            ce = (torch.randn(noise[:, :, :, :1].shape, generator=g, device=dev),
                  torch.randn(b["hist"].shape, generator=g, device=dev))
            inp = model_inputs(b, torch.full((1,), float(s), device=dev), dev, 0.0, noise=noise, cond_eps=ce)
            depth_preds = [] if "log_depth_gt" in inp["anchors"] else None
            tot[:2] += run_model(dit, inp, ctx, cfg, False, depth_preds=depth_preds).mean(0); tot[2] += 1
            if depth_preds:
                e = inp["anchors"]
                ptot[0] += (e["log_depth0"] - e["log_depth_gt"]).abs().mean()
                ptot[1:-1] += depth_loss(depth_preds, e["log_depth_gt"])[1]
                ptot[-1] += 1
    dist.all_reduce(tot); dist.all_reduce(ptot)
    dit.train()
    a1, a2 = (tot[:2] / tot[2].clamp(min=1)).tolist()
    out = {"joint": (a1 + a2) / 2, "agent1": a1, "agent2": a2}
    if ptot[-1] > 0:
        pe = (ptot[:-1] / ptot[-1]).tolist()
        out.update({"depth_err0": pe[0], "depth_err": sum(pe[1:]) / n_st, "depth_err_last": pe[-1]})
    return out


def drop_cache(*paths):
    """Keep freshly written checkpoints out of the page cache."""
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def init_wandb(cfg, report):
    w = cfg.get("wandb") or {}
    if not w.get("enabled", False):
        return None
    import wandb
    return wandb.init(project=w.get("project"), entity=w.get("entity"), name=w.get("name"),
                      config={**OmegaConf.to_container(cfg, resolve=True), "report": report})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = OmegaConf.load(ap.parse_args().config)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local); dev = torch.device("cuda", local)
    torch.manual_seed(cfg.seed + rank); random.seed(cfg.seed + rank); rng = random.Random(cfg.seed + rank)
    out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        OmegaConf.save(cfg, out / "config.yaml")

    gcfg = AnchorAttentionConfig(**OmegaConf.to_container(cfg.model.anchor_attention, resolve=True))
    dit = load_model(cfg.paths.wan_ckpt, device=str(dev), anchor_cfg=gcfg, cam_dropout=float(cfg.model.cam_dropout))
    named, hit = setup_trainable(dit)
    params = [p for _, p in named]
    step, last = 0, out / "last.pt"
    src = last if last.exists() else (Path(cfg.train.init_from) if cfg.train.get("init_from") else None)
    if src is not None:
        ck = torch.load(src, map_location="cpu", weights_only=False)
        own = dict(named)
        for k, v in ck["trainable"].items():
            own[k].data.copy_(v.to(own[k].dtype))
        step = int(ck["step"]) if src == last else 0
        log(f"{'resumed from' if src == last else 'initialised from'} {src} (step {ck.get('step')})", rank)
        del ck
    group_lr = dict(cfg.train.get("group_lr") or {})                            # absolute lr per trainable group
    lr_mult = [next((float(group_lr[g]) / cfg.train.lr for g in group_lr if TRAINABLE_GROUPS[g](n)), 1.0)
               for n, _ in named]
    opt = DDPAdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay, lr_mult=lr_mult)
    if src == last:
        sd = torch.load(out / "last_opt.pt", map_location="cpu", weights_only=False, mmap=True)
        assert sd.get("step") == step, f"optimizer state is from step {sd.get('step')}, last.pt from step {step}"
        opt.load_state_dict(sd)
    n_tr = sum(p.numel() for p in params)
    log(f"trainable {n_tr / 1e9:.3f}B of {sum(p.numel() for p in dit.parameters()) / 1e9:.3f}B ("
        + ", ".join(f"{g} {k / 1e6:.1f}M" for g, k in hit.items()) + f"); world {world}", rank)
    dit.train()

    accum = max(1, int(cfg.train.accum_steps))
    run = init_wandb(cfg, {"trainable": n_tr, "world": world,
                           "effective_batch": int(cfg.train.batch_per_gpu) * accum * world}) if rank == 0 else None
    empty_raw = torch.load(cfg.paths.empty_text, map_location="cpu", weights_only=False)["context"]
    builder = SampleBuilder(empty_raw, OmegaConf.to_container(cfg.model.anchor_sampling, resolve=True), float(cfg.data.cam_scale))
    empty = builder.empty
    sources = OmegaConf.to_container(cfg.data.sources, resolve=True)
    vsrc = cfg.data.get("val_sources") if cfg.val.every > 0 else None
    vsrc = OmegaConf.to_container(vsrc, resolve=True) if vsrc else []
    encoder = None
    if not all(x.get("precomputed") for x in sources + vsrc):                   # raw clips are encoded on this GPU
        from anchor_attention.raw import RawEncoder
        encoder = RawEncoder(cfg.paths.wan_ckpt, dev)

    def fin(item):
        return finish(item, builder, encoder)

    ds, parts = build_dataset(sources, builder, swap_p=cfg.data.swap_p, first_chunk_p=cfg.data.first_chunk_p)
    log("train: " + ", ".join(f"{k} {len(v)} windows ({'precomputed' if x.get('precomputed') else 'raw'})"
                              for (k, v), x in zip(parts.items(), sources)), rank)
    gen = torch.Generator().manual_seed(cfg.seed + rank)
    loader = DataLoader(ds, batch_size=cfg.train.batch_per_gpu, shuffle=True, num_workers=cfg.data.workers,
                        collate_fn=keep, drop_last=True, persistent_workers=cfg.data.workers > 0,
                        prefetch_factor=4 if cfg.data.workers > 0 else None, generator=gen)

    val_sets = {}
    if vsrc:
        _, vparts = build_dataset(vsrc, builder, fixed_order="alternate")
        for x in vsrc:
            dv = vparts[x["name"]]
            n = min(len(dv), int(x.get("windows") or len(dv)))
            val_sets[x["name"]] = Subset(dv, [round(i * len(dv) / n) for i in range(n)])

    def run_val(at):
        tv = time.time()
        vl = {}
        for k, vs in val_sets.items():
            vl.update({f"{m}_{k}": v for m, v in validate(dit, vs, fin, empty, dev, cfg, rank, world).items()})
        log(f"val step={at} " + " ".join(f"{k}={v:.5f}" for k, v in vl.items()) + f" ({time.time() - tv:.0f}s)", rank)
        if run is not None:
            run.log({f"val/{k}": v for k, v in vl.items()}, step=at)
        return time.time() - tv

    sampler = NoiseLevelSampler(cfg.diffusion.shift, dev)
    depth_loss_weight = float(cfg.train.depth_loss_weight)
    it = iter(loader)
    t0, data_t, psum, psn = time.time(), 0.0, 0.0, 0
    while step < cfg.train.steps:
        loss_sum = torch.zeros((), device=dev)
        for _ in range(accum):
            td = time.time()
            try:
                items = next(it)
            except StopIteration:
                it = iter(loader); items = next(it)
            batch = collate([fin(x) for x in items])
            data_t += time.time() - td
            sig, w = sampler.sample(batch["target"].shape[0])
            inp = model_inputs(batch, sig, dev, cfg.data.cond_noise)
            ctx = text_context(batch, empty, cfg.text.drop_prob, rng, dev)
            depth_preds = []
            err = run_model(dit, inp, ctx, cfg, True, cfg.train.get("grad_ckpt_blocks"), depth_preds)
            l_ = (err.mean(1) * w).mean()
            loss_sum += l_.detach() / accum
            lp, perr = depth_loss(depth_preds, inp["anchors"]["log_depth_gt"])
            l_ = l_ + depth_loss_weight * lp
            psum = psum + perr / accum
            (l_ / accum).backward()
        lr = cfg.train.lr * min(1.0, (step + 1) / max(1, cfg.train.warmup))
        gn = opt.step(lr=lr, max_norm=cfg.train.grad_clip)
        step += 1
        dist.all_reduce(loss_sum, op=dist.ReduceOp.AVG)
        psn += 1
        if step % cfg.train.log_every == 0:
            el = (time.time() - t0) / cfg.train.log_every; t0 = time.time()
            pe = psum / psn                                                      # per-stage log-depth error since the last log
            dist.all_reduce(pe, op=dist.ReduceOp.AVG)
            pe = pe.tolist(); psum, psn = 0.0, 0
            log(f"step={step} loss={float(loss_sum):.5f} depth={sum(pe) / len(pe):.3f} grad_norm={float(gn):.3f} "
                f"lr={lr:.2e} {el:.2f}s/step data={data_t / cfg.train.log_every:.2f}s", rank)
            if run is not None:
                run.log({"train/loss": float(loss_sum), "train/depth_loss": sum(pe) / len(pe), "train/grad_norm": float(gn),
                         "train/lr": lr, "perf/step_time_s": el}, step=step)
            data_t = 0.0
        if val_sets and step % cfg.val.every == 0:
            t0 += run_val(step)
        final = step == cfg.train.steps
        save_step, save_last = step % cfg.train.save_every == 0 or final, step % cfg.train.last_every == 0 or final
        if save_step or save_last:
            if rank == 0:
                sd = {n: p.detach().cpu() for n, p in named}
                meta = {"step": step, "config": OmegaConf.to_container(cfg, resolve=True)}
                if save_step:
                    torch.save({"trainable": sd, **meta}, out / f"step{step:06d}.pt")
                    drop_cache(out / f"step{step:06d}.pt")
                if save_last:
                    torch.save({**opt.state_dict(), "step": step}, out / "last_opt.pt.tmp")
                    os.replace(out / "last_opt.pt.tmp", out / "last_opt.pt")
                    torch.save({"trainable": sd, **meta}, str(last) + ".tmp")
                    os.replace(str(last) + ".tmp", last)
                    drop_cache(out / "last_opt.pt", last)
            dist.barrier()
    if run is not None:
        run.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
