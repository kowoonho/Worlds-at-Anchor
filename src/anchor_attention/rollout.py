"""Honest autoregressive rollout: the only ground truth the model sees is each agent's pixel frame 0, the camera
trajectories and the captions.

Chunk k covers frames s0 .. s0 + 48 (s0 = 48 k); consecutive chunks share their boundary frame.
  chunk 0    first-chunk case: I_0 of agent a = VAE(its given frame 0), hist = (agent1 I_0 x 2, agent2 I_0 x 2), first_a = I_0.
  chunk k>0  target latent 0 = VAE(the previous chunk's last generated frame); hist = 4 frames of the rollout so far (both
             agents, GT frame 0 + generated) picked by the training rule (greedy coverage of the union of this chunk's
             26 target frustums); first_a = VAE(GT frame 0). Every frame is encoded alone.
Anchors: per chunk, MapAnything depth of the two initial frames (GT for chunk 0, generated afterwards) -> observed +
unobserved anchors in the chunk world (agent1's initial-frame camera). Sampler: Euler on the shifted flow-matching sigmas,
both agents denoised together at the same t, condition frames re-imposed after every step, text CFG with the empty
prompt as the unconditional branch.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .constants import CHUNK_FRAMES, H, HW, LF, NA, NH, W
from .data import ROLES, camera12
from .diffusion import sample_sigmas
from .anchor_sampling import chunk_anchors
from .model import batch_anchors, forward, token_freqs
from .video_io import decode_frames, resize_crop

CHUNK = CHUNK_FRAMES - 1                        # 48 new frames per chunk
LAT_PIX = list(range(0, CHUNK + 1, 4))          # latent-aligned frame offsets in a chunk (0, 4, .., 48)

# history-frame rule (as the training caches): union of the target frustums sampled on the 20 x 36 grid x 8 log depths
# in [1, 50] m, frustums truncated at 50 m; 4 greedy picks of the candidate covering the most uncovered samples
HIST_NEAR, HIST_FAR, HIST_DEPTHS, HIST_GRID = 1.0, 50.0, 8, (H // 16, W // 16)


def _frustum_samples(c2w, K):
    gh, gw = HIST_GRID
    v, u = np.meshgrid((np.arange(gh) + 0.5) * H / gh, (np.arange(gw) + 0.5) * W / gw, indexing="ij")
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    pc = (rays[:, None] * np.geomspace(HIST_NEAR, HIST_FAR, HIST_DEPTHS)[None, :, None]).reshape(-1, 3)
    return np.concatenate([pc @ c[:3, :3].T + c[:3, 3] for c in c2w])


def _in_frustum(pts, c2w, K, chunk=16):
    pts, K = torch.as_tensor(pts, dtype=torch.float64), torch.as_tensor(K, dtype=torch.float64)
    out = []
    for c in torch.as_tensor(np.asarray(c2w), dtype=torch.float64).split(chunk):
        xc = torch.einsum("cji,cnj->cni", c[:, :3, :3], pts[None] - c[:, None, :3, 3])
        z = xc[..., 2]
        u = K[0, 0] * xc[..., 0] / z.clamp(min=1e-6) + K[0, 2]
        v = K[1, 1] * xc[..., 1] / z.clamp(min=1e-6) + K[1, 2]
        out.append((z > 0.05) & (z <= HIST_FAR) & (u >= 0) & (u < W) & (v >= 0) & (v < H))
    return torch.cat(out)


def pick_history(tgt_c2w, cand_c2w, K, n=NH):
    """-> [(candidate index, gain, coverage)] x n."""
    cov = _in_frustum(_frustum_samples(tgt_c2w, K), cand_c2w, K)
    covered = torch.zeros(cov.shape[1], dtype=torch.bool)
    picks = []
    for _ in range(n):
        gain = (cov & ~covered).sum(1)
        if picks:
            gain[[p[0] for p in picks]] = -1
        j = int(gain.argmax())
        covered |= cov[j]
        picks.append((j, float(gain[j]) / cov.shape[1], float(covered.float().mean())))
    return picks


# ---------------------------------------------------------------- VAE
@torch.no_grad()
def encode_single(vae, pix, dev):
    """[N, H, W, 3] uint8 -> [N, 48, 1, 20, 36] bf16, one frame per encode."""
    x = torch.from_numpy(pix).float().div_(127.5).sub_(1.0).permute(0, 3, 1, 2)
    return torch.stack(vae.encode([f[:, None].to(dev) for f in x])).to(torch.bfloat16)


@torch.no_grad()
def decode_chunk(vae, lat):
    """[48, 13, 20, 36] -> [49, H, W, 3] uint8."""
    v = vae.decode([lat.float()])[0]
    return ((v.permute(1, 2, 3, 0) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()


# ---------------------------------------------------------------- sampler
@torch.no_grad()
def sample_chunk(dit, init, hist, first, cam, hist_agent, hist_rank, anchors, ctx, empty_ctx, steps, shift, guide, gen,
                 temporal_offset=31):
    """init [2, 48, 1, 20, 36]; hist [4, ...]; first [2, ...]; cam [5760, 12]; ctx [2, 512, 4096] -> latents
    [2, 48, 13, 20, 36] (latent 0 = init)."""
    dev = init.device
    x = torch.randn((1, NA, init.shape[1], LF, *init.shape[-2:]), generator=gen, device=dev, dtype=torch.float32)
    x[:, :, :, :1] = init[None].float()
    ha, hr = hist_agent[None].to(dev), hist_rank[None].to(dev)
    kw = dict(hist=hist[None], first=first[None], cam=cam[None].to(dev), hist_agent=ha,
              freqs=token_freqs(dit, ha, hr, temporal_offset), anchors=anchors, grad_ckpt=False)
    sg = sample_sigmas(steps, shift).tolist()
    for i in range(steps):
        t = torch.full((1,), sg[i] * 1000, device=dev)
        xin = x.to(torch.bfloat16)
        v = forward(dit, xin, timestep=t, context=ctx[None].to(dev), **kw)
        if guide > 1:
            vu = forward(dit, xin, timestep=t, context=empty_ctx.expand(NA, -1, -1)[None].to(dev), **kw)
            v = vu + guide * (v - vu)
        x = x + (sg[i + 1] - sg[i]) * v                                          # Euler, v = eps - x0
        x[:, :, :, :1] = init[None].float()
    return x[0]


# ---------------------------------------------------------------- metrics
_LPIPS = None


def _gauss(dev, size=11, sigma=1.5):
    g = torch.exp(-((torch.arange(size, device=dev) - size // 2) ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None]).expand(3, 1, size, size).contiguous()


@torch.no_grad()
def frame_metrics(pred, gt, dev):
    """[N, H, W, 3] uint8 each -> mean PSNR, SSIM (gaussian 11 x 11), LPIPS (AlexNet) over the N frames."""
    global _LPIPS
    if _LPIPS is None:
        import lpips
        _LPIPS = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    p = torch.from_numpy(pred).to(dev).permute(0, 3, 1, 2).float() / 255
    g = torch.from_numpy(gt).to(dev).permute(0, 3, 1, 2).float() / 255
    psnr = (10 * torch.log10(1 / ((p - g) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10))).mean()
    k, c1, c2 = _gauss(dev), 0.01 ** 2, 0.03 ** 2
    mu_p, mu_g = F.conv2d(p, k, groups=3), F.conv2d(g, k, groups=3)
    s_pp = F.conv2d(p * p, k, groups=3) - mu_p ** 2
    s_gg = F.conv2d(g * g, k, groups=3) - mu_g ** 2
    s_pg = F.conv2d(p * g, k, groups=3) - mu_p * mu_g
    ssim = ((2 * mu_p * mu_g + c1) * (2 * s_pg + c2) / ((mu_p ** 2 + mu_g ** 2 + c1) * (s_pp + s_gg + c2))).mean()
    lp = torch.cat([_LPIPS(p[i:i + 8] * 2 - 1, g[i:i + 8] * 2 - 1).flatten() for i in range(0, len(p), 8)])
    return {"psnr": float(psnr), "ssim": float(ssim), "lpips": float(lp.mean())}


# ---------------------------------------------------------------- one window
def chunk_inputs(c2w, K, s0, hist_c2w, first_c2w, init_depth_fn, sampling_cfg, cam_scale):
    """Camera inputs and anchors of chunk s0. c2w [2, n, 4, 4] (any world) -> (cam [5760, 12], anchors, stats)."""
    ref = torch.linalg.inv(c2w[0, s0])                                           # chunk world = agent1 initial frame
    cw = (ref.double()[None, None] @ c2w.double()).numpy()
    tgt = np.stack([cw[a, [s0 + o for o in LAT_PIX]] for a in range(NA)]).reshape(-1, 4, 4)
    geo, st = chunk_anchors(tgt, K, cw[:, s0], init_depth_fn(cw[:, s0]), sampling_cfg)
    tgt_t = torch.stack([c2w[a, [s0 + o for o in LAT_PIX]] for a in range(NA)]).reshape(-1, 4, 4)
    cams = ref @ torch.cat([tgt_t, hist_c2w, first_c2w])
    cams[:, :3, 3] /= cam_scale
    return camera12(cams).float().repeat_interleave(HW, dim=0), geo, st


def load_window(root, clip_dir, index, chunks=3):
    """One evaluation clip -> the rollout window: the first 1 + 48 chunks frames (25 fps, every frame) with both
    agents' cameras: {index, clip_dir, start, cam2world [2, n, 4, 4] (owner, partner), K [3, 3], videos {role: path}}."""
    from .raw import clip_info, load_tracks
    clip = str(Path(root) / clip_dir)
    videos, K, _ = clip_info(clip)
    tracks = load_tracks(clip)
    n = 1 + CHUNK * chunks
    return {"index": int(index), "clip_dir": clip_dir, "start": 0, "K": torch.from_numpy(K).float(),
            "cam2world": torch.from_numpy(np.stack([tracks[r][:n] for r in ROLES])).float(), "videos": videos}


def rollout_window(dit, vae, depth_model, window, ctx, empty_ctx, dev, chunks=3, steps=50, shift=5.0,
                   guide=5.0, seed=0, sampling_cfg=None, cam_scale=20.0, temporal_offset=31, log=print):
    """window: load_window(...); ctx: umt5 caption contexts [2, 512, 4096] (owner, partner) or None (empty prompt)
    -> (GT frames [2, n, H, W, 3], rollout frames, per-chunk latents, history picks, metrics [chunk][agent])."""
    s = window
    n_frames = 1 + CHUNK * chunks
    assert s["cam2world"].shape[1] >= n_frames, f"{s['clip_dir']}: {s['cam2world'].shape[1]} cameras < {n_frames} frames"
    c2w = s["cam2world"].double()[:, :n_frames]                                  # (owner, partner)
    idx = list(range(int(s["start"]), int(s["start"]) + n_frames))
    gt = np.stack([resize_crop(decode_frames(s["videos"][r], idx), H, W) for r in ROLES])
    K = s["K"].double().numpy()
    if ctx is None:
        log(f"{s['clip_dir']}: no caption, empty prompt")
        ctx = torch.stack([empty_ctx] * NA)

    first = encode_single(vae, gt[:, 0], dev)                                    # GT frame 0
    first_c2w = c2w[:, 0]
    gen = torch.Generator(device=dev).manual_seed(seed + int(s["index"]))
    pix = np.zeros_like(gt)
    pix[:, 0] = gt[:, 0]
    lats, picks, metrics = [], [], []
    for k in range(chunks):
        s0 = CHUNK * k
        if k == 0:
            init = first
            ha, hr = torch.tensor([0, 0, 1, 1]), torch.arange(NH)
            hist, hist_c2w = first[ha], first_c2w[ha]
            pk = [{"agent": int(a), "frame": 0} for a in ha]
        else:
            init = encode_single(vae, pix[:, s0], dev)                             # the previous chunk's last frame
            tgt = torch.stack([c2w[a, [s0 + o for o in LAT_PIX]] for a in range(NA)]).reshape(-1, 4, 4)
            cand = [(a, f) for a in range(NA) for f in range(s0)]
            sel = pick_history(tgt.numpy(), torch.cat([c2w[a, :s0] for a in range(NA)]).numpy(), K)
            hsel = [cand[j] for j, _, _ in sel]
            ha = torch.tensor([a for a, _ in hsel])
            order = sorted(range(NH), key=lambda i: (hsel[i][1], hsel[i][0]))    # capture frame, owner first
            hr = torch.empty(NH, dtype=torch.long)
            hr[torch.tensor(order)] = torch.arange(NH)
            hist = encode_single(vae, np.stack([pix[a, f] for a, f in hsel]), dev)
            hist_c2w = torch.stack([c2w[a, f] for a, f in hsel])
            pk = [{"agent": a, "frame": f, "gain": round(g, 4), "coverage": round(c, 4)}
                  for (a, f), (_, g, c) in zip(hsel, sel)]

        def init_depth(init_c2w):                                                    # MapAnything on both initial frames
            return depth_model(np.stack([pix[a, s0] for a in range(NA)]), init_c2w, K[None].repeat(NA, 0)).cpu().numpy()

        cam, geo, _ = chunk_inputs(c2w, K, s0, hist_c2w, first_c2w, init_depth, sampling_cfg, cam_scale)
        lat = sample_chunk(dit, init, hist, first, cam, ha, hr, batch_anchors([geo], dev), ctx, empty_ctx, steps, shift,
                           guide, gen, temporal_offset)
        for a in range(NA):
            pix[a, s0 + 1:s0 + CHUNK + 1] = decode_chunk(vae, lat[a])[1:]
        m = [frame_metrics(pix[a, s0 + 1:s0 + CHUNK + 1], gt[a, s0 + 1:s0 + CHUNK + 1], dev) for a in range(NA)]
        lats.append(lat.to(torch.float16).cpu()); picks.append(pk); metrics.append(m)
        log(f"{window.stem} chunk {k} (frames {s0}..{s0 + CHUNK}): "
            + " | ".join(f"agent{a + 1} PSNR {m[a]['psnr']:.2f} SSIM {m[a]['ssim']:.3f} LPIPS {m[a]['lpips']:.3f}"
                         for a in range(NA)))
    return gt, pix, lats, picks, metrics
