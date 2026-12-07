import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from .anchor_attention import SIGMA_MOD_N, AnchorAttentionBlock, AnchorAttentionConfig, AnchorEncoder, refinement_blocks
from .anchor_refinement import RefinementHead, refine_anchors
from .constants import CAM12, HW, L_TOT, LF, LH, LW, N_TGT, NA, NH, TH, TW
from .wan import WanModel, sinusoidal_embedding_1d

TRAINABLE_GROUPS = {
    "self_attn": lambda n: ".self_attn." in n and any(f".self_attn.{m}." in n for m in ("q", "k", "v", "o")),
    "cross_attn": lambda n: ".cross_attn." in n and any(f".cross_attn.{m}." in n for m in ("q", "k", "v", "o")),
    "camera_adapters": lambda n: ".self_attn.cam_adapter_q." in n or ".self_attn.cam_adapter_k." in n,
    "agent_embedding": lambda n: n.startswith("agent_embed."),
    "anchor_attention": lambda n: n.startswith(("anchor_encoder.", "refinement_head.")) or ".anchor_attn." in n,
}


# ---------------------------------------------------------------- model construction / checkpoints
def load_model(wan_ckpt, device="cuda", dtype=torch.bfloat16, anchor_cfg=None, cam_dropout=0.1):
    """Wan2.2-TI2V-5B (pretrained, from the official checkpoint directory) + the new modules (zero-init where stated)."""
    cfg = anchor_cfg or AnchorAttentionConfig()
    dit = WanModel.from_pretrained(str(wan_ckpt), torch_dtype=dtype)
    # learned agent embedding (as Solaris: flax nnx.Embed default init, truncated normal, std 1 / sqrt(dim))
    dit.agent_embed = nn.Embedding(NA, dit.dim)
    std = dit.dim ** -0.5 / 0.87962566103423978
    nn.init.trunc_normal_(dit.agent_embed.weight, std=std, a=-2 * std, b=2 * std)
    for block in dit.blocks:                                     # camera adapters on Q / K: bias-free, zero-init
        block.self_attn.cam_adapter_q = nn.Linear(CAM12, dit.dim, bias=False)
        block.self_attn.cam_adapter_k = nn.Linear(CAM12, dit.dim, bias=False)
        nn.init.zeros_(block.self_attn.cam_adapter_q.weight); nn.init.zeros_(block.self_attn.cam_adapter_k.weight)
        block.self_attn.cam_dropout = float(cam_dropout)
    dit.freqs = dit.freqs.to(device)
    dit.to(device=device, dtype=dtype)
    # 3D Anchor Attention: shared anchor encoder + one module per block; refinement head with R stage MLPs
    dit.anchor_encoder = AnchorEncoder(cfg).to(device=device, dtype=dtype)
    dit.anchor_encoder.sigma_proj = nn.Linear(dit.dim, SIGMA_MOD_N * cfg.dim + dit.dim).to(device=device, dtype=dtype)
    nn.init.zeros_(dit.anchor_encoder.sigma_proj.weight); nn.init.zeros_(dit.anchor_encoder.sigma_proj.bias)
    for block in dit.blocks:
        block.anchor_attn = AnchorAttentionBlock(dit.dim, cfg).to(device=device, dtype=dtype)
    n_stages = len(refinement_blocks(cfg, len(dit.blocks)))
    dit.refinement_head = RefinementHead(dit.dim, cfg, n_stages).to(device=device, dtype=dtype)
    return dit


def setup_trainable(dit, groups=tuple(TRAINABLE_GROUPS)):
    """Freeze everything except the given groups -> ([(name, param)], {group: numel})."""
    dit.requires_grad_(False)
    out, hit = [], {g: 0 for g in groups}
    for n, p in dit.named_parameters():
        for g in groups:
            if TRAINABLE_GROUPS[g](n):
                p.requires_grad_(True); out.append((n, p)); hit[g] += p.numel()
                break
    missing = [g for g, k in hit.items() if k == 0]
    if missing:
        raise RuntimeError(f"trainable groups matched no parameters: {missing}")
    return out, hit


def trainable_names(dit):
    return [n for n, _ in dit.named_parameters() if any(f(n) for f in TRAINABLE_GROUPS.values())]


def load_checkpoint(dit, path):
    """Checkpoints hold the trainable tensors only ({"trainable": {name: tensor}, "step", "config"}); everything else
    comes from the Wan2.2 weights. -> step."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    own = dict(dit.named_parameters())
    want = set(trainable_names(dit))
    got = set(ck["trainable"])
    if got != want:
        raise KeyError(f"{path}: missing {sorted(want - got)[:5]}, unexpected {sorted(got - want)[:5]}")
    for k, v in ck["trainable"].items():
        own[k].data.copy_(v.to(own[k].dtype))
    return int(ck["step"])


# ---------------------------------------------------------------- sequence layout
# AdaLN segments (start, end, 0 = denoised target frames -> t / 1 = conditions -> t = 0): target latent 0, hist, first
SEGMENTS = tuple(sg for a in range(NA) for sg in ((a * N_TGT, a * N_TGT + HW, 1), (a * N_TGT + HW, (a + 1) * N_TGT, 0))) \
    + ((NA * N_TGT, L_TOT, 1),)


def _ada(x, scale, shift=None):
    """Per-segment AdaLN: x [B, L, C], scale / shift [B, 2, C] (rows [t, 0]) -> x (1 + scale) + shift, or x * scale."""
    return torch.cat([x[:, a:b] * (1 + scale[:, t:t + 1]) + shift[:, t:t + 1] if shift is not None
                      else x[:, a:b] * scale[:, t:t + 1] for a, b, t in SEGMENTS], 1)


def stream_slices():
    s = {"target": [(a * N_TGT, (a + 1) * N_TGT) for a in range(NA)]}
    o = NA * N_TGT
    s["hist"] = [(o + k * HW, o + (k + 1) * HW) for k in range(NH)]
    o += NH * HW
    s["first"] = [(o + a * HW, o + (a + 1) * HW) for a in range(NA)]
    return s


def token_agent(hist_agent):
    """hist_agent [B, 4] -> [B, L] agent of every token (a history frame belongs to the agent that captured it)."""
    B, dev = hist_agent.shape[0], hist_agent.device
    a = torch.arange(NA, device=dev)
    return torch.cat([a.repeat_interleave(N_TGT)[None].expand(B, -1), hist_agent.repeat_interleave(HW, dim=1),
                      a.repeat_interleave(HW)[None].expand(B, -1)], dim=1)


def token_freqs(dit, hist_agent, hist_rank, temporal_offset=31):
    """Complex Wan 3D RoPE factors [B, L, 1, head_dim / 2]. Temporal position: the latent frame 0..12 (targets), o (first
    frames), 2 o + rank (history frames, rank = order of capture time), with the temporal position offset
    o = temporal_offset; spatial (h, w) shared by both agents."""
    first_t, hist_t = int(temporal_offset), 2 * int(temporal_offset)
    dev = hist_agent.device
    half = dit.dim // dit.num_heads // 2
    ft, fy, fx = dit.freqs.to(dev).split([half - 2 * (half // 3), half // 3, half // 3], dim=1)
    hh, ww = torch.arange(TH, device=dev), torch.arange(TW, device=dev)

    def grid(t):
        F = t.shape[0]
        return torch.cat([ft[t].view(F, 1, 1, -1).expand(F, TH, TW, -1),
                          fy[hh].view(1, TH, 1, -1).expand(F, TH, TW, -1),
                          fx[ww].view(1, 1, TW, -1).expand(F, TH, TW, -1)], dim=-1).reshape(-1, half)

    lf = torch.arange(LF, device=dev)
    out = []
    for b in range(hist_agent.shape[0]):
        parts = [grid(lf) for _ in range(NA)]
        parts += [grid(hist_t + hist_rank[b, k:k + 1]) for k in range(NH)]
        parts += [grid(torch.full((1,), first_t, device=dev, dtype=torch.long)) for _ in range(NA)]
        out.append(torch.cat(parts))
    return torch.stack(out)[:, :, None]


def group_index(hist_agent):
    """Text cross-attention groups -> idx [B, 2, Lg] token indices of agent a's group (padded by repeating its last
    index) and valid [B, 2, Lg]."""
    sl = stream_slices()
    B, dev = hist_agent.shape[0], hist_agent.device
    rows, lens = [], []
    for b in range(B):
        for a in range(NA):
            r = [torch.arange(*sl["target"][a]), torch.arange(*sl["first"][a])]
            r += [torch.arange(*sl["hist"][k]) for k in range(NH) if int(hist_agent[b, k]) == a]
            rows.append(torch.cat(r)); lens.append(rows[-1].numel())
    Lg = max(lens)
    idx = torch.stack([torch.cat([r, r[-1:].expand(Lg - r.numel())]) for r in rows]).view(B, NA, Lg).to(dev)
    valid = (torch.arange(Lg)[None] < torch.tensor(lens)[:, None]).view(B, NA, Lg).to(dev)
    return idx, valid


def batch_anchors(geo, dev):
    """List of per-sample anchor dicts (anchor_sampling.chunk_anchors) -> flat batch tensors: pos, anchor_type,
    anchor_sample [K] (sample of each anchor), the connections conn_* [E] (anchor indices offset per sample, token
    indices = (sample * 2 + agent) * 2340 + local token) and, for the unobserved anchors [M]: unobs_idx (anchor index),
    src_stream / src_token (target stream (sample * 2 + agent) and token of the source ray), ray_o, ray_d, log_depth0,
    log_depth_gt; pos64, c2w, K (float64) for the connectivity rebuild."""
    keys = ("pos", "anchor_type", "anchor_sample", "conn_anchor", "conn_token", "conn_depth", "conn_dir", "conn_offset",
            "conn_agent", "conn_frame", "unobs_idx", "src_stream", "src_token", "ray_o", "ray_d", "log_depth0",
            "log_depth_gt", "pos64", "c2w", "K")
    out = {k: [] for k in keys}
    n0 = 0
    for b, g in enumerate(geo):
        m = np.nonzero(g["src_cam"] >= 0)[0]                                     # unobserved anchors
        cam, tok = g["src_cam"][m], g["src_tok"][m]
        out["unobs_idx"].append(m + n0); out["src_stream"].append(b * NA + cam // LF)
        out["src_token"].append((cam % LF) * HW + tok)
        for k in ("ray_o", "ray_d", "log_depth0") + (("log_depth_gt",) if "log_depth_gt" in g else ()):
            out[k].append(g[k][m])
        out["pos64"].append(g["pos64"]); out["c2w"].append(g["c2w"][None]); out["K"].append(g["K"][None])
        out["anchor_sample"].append(np.full(g["pos"].shape[0], b))
        out["conn_anchor"].append(g["conn_anchor"] + n0); out["conn_token"].append(g["conn_token"] + b * NA * N_TGT)
        for k in ("pos", "anchor_type", "conn_depth", "conn_dir", "conn_offset", "conn_agent", "conn_frame"):
            out[k].append(g[k])
        n0 += g["pos"].shape[0]
    assert len(out["log_depth_gt"]) in (0, len(geo)), "log_depth_gt in some samples only"
    f32 = ("pos", "conn_depth", "conn_dir", "conn_offset", "log_depth0", "log_depth_gt")
    f64 = ("ray_o", "ray_d", "pos64", "c2w", "K")
    dtype = lambda k: torch.float32 if k in f32 else torch.float64 if k in f64 else torch.long
    return {k: torch.cat([torch.as_tensor(x) for x in v]).to(dev, dtype(k)) for k, v in out.items() if v}


# ---------------------------------------------------------------- forward
def _rope(x, freqs):
    """x [B, L, n, d], freqs [B, L, 1, d / 2] complex -> [B, L, n, d] float32 (Wan rope_apply with per-token factors)."""
    b, L, n, d = x.shape
    xc = torch.view_as_complex(x.to(torch.float64).reshape(b, L, n, -1, 2))
    return torch.view_as_real(xc * freqs).flatten(3).float()


def block_forward(block, x, H, mod, freqs, ctx, cam, aemb, conn, conn_anchor, conn_token, gidx, gvalid, amask, arope,
                  sigma_mod):
    """One DiT block. x [B, L, C]; H [K, d_a] anchor features; mod [B, 2, 6, C] (AdaLN of the noise levels [sigma, 0]);
    freqs [B, L, 1, d / 2]; ctx [(B a), 512, C]; cam [B, L, 12]; aemb [B, L, C] agent embedding; conn / conn_anchor /
    conn_token: the anchor-token connections; gidx / gvalid [B, 2, Lg] text groups; amask / arope / sigma_mod: anchor
    attention mask, anchor 3D RoPE, noise-level modulation."""
    attn, n, d = block.self_attn, block.self_attn.num_heads, block.self_attn.head_dim
    x = x + aemb
    with torch.amp.autocast("cuda", dtype=torch.float32):
        e = [c.squeeze(2) for c in (block.modulation.unsqueeze(0) + mod).chunk(6, dim=2)]           # 6 x [B, 2, C]
    h = _ada(block.norm1(x).float(), e[1], e[0])
    # joint self-attention with camera adapters (same dropout mask for Q and K)
    B, L = x.shape[:2]
    qx, kx = attn.q(h), attn.k(h)
    c = torch.nn.functional.dropout(cam.to(qx.dtype), p=attn.cam_dropout, training=attn.training)
    qx, kx = qx + attn.cam_adapter_q(c), kx + attn.cam_adapter_k(c)
    q = _rope(attn.norm_q(qx).view(B, L, n, d), freqs)
    k = _rope(attn.norm_k(kx).view(B, L, n, d), freqs)
    v = attn.v(h).view(B, L, n, d)
    q, k = q.to(v.dtype), k.to(v.dtype)
    o = torch.nn.functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    y = attn.o(o.transpose(1, 2).flatten(2))
    with torch.amp.autocast("cuda", dtype=torch.float32):
        x = x + _ada(y, e[2])
    # 3D Anchor Attention on the target tokens of both agents: write -> anchor processing -> read
    NT = NA * N_TGT
    r, H = block.anchor_attn(x[:, :NT].reshape(B * NT, -1), H, conn, conn_anchor, conn_token, amask, arope, sigma_mod)
    x = torch.cat([x[:, :NT] + r.view(B, NT, -1).to(x.dtype), x[:, NT:]], 1)
    # text cross-attention per agent group
    xn = block.norm3(x)
    C, Lg = xn.shape[-1], gidx.shape[-1]
    xa = torch.gather(xn, 1, gidx.view(B, -1, 1).expand(-1, -1, C)).view(B * NA, Lg, C)
    ca = block.cross_attn(xa, ctx, None).view(B, NA * Lg, C) * gvalid.view(B, -1, 1)
    flat = (gidx + torch.arange(B, device=x.device).view(B, 1, 1) * L).view(-1)
    x = x.reshape(B * L, C).index_add(0, flat, ca.reshape(-1, C).to(x.dtype)).view(B, L, C)
    y = block.ffn(_ada(block.norm2(x).float(), e[4], e[3]))
    with torch.amp.autocast("cuda", dtype=torch.float32):
        x = x + _ada(y, e[5])
    return x, H


def forward(dit, target, hist, first, timestep, context, cam, hist_agent, freqs, anchors, grad_ckpt=True,
            ckpt_blocks=None, depth_preds=None):
    """target [B, 2, 48, 13, 20, 36] (latent 0 = condition); hist [B, 4, 48, 1, 20, 36]; first [B, 2, 48, 1, 20, 36];
    timestep [B] = 1000 x noise level sigma; context [B, 2, 512, 4096] (umt5 caption per agent); cam [B, 5760, 12]
    (12-D relative camera pose per token,
    sequence order); hist_agent [B, 4]; freqs = token_freqs(...); anchors = batch_anchors(...) (the sampled anchors).
    grad_ckpt / ckpt_blocks: activation checkpointing of the first ckpt_blocks blocks (None = all).
    depth_preds: list that receives the log-depth prediction u^(r) [M] of the unobserved anchors of every refinement
    stage r = 1..R (unclamped; depth loss).
    -> velocity prediction [B, 2, 48, 13, 20, 36] (fp32)."""
    B, dev = target.shape[0], target.device
    enc, cfg = dit.anchor_encoder, dit.anchor_encoder.cfg
    with torch.autocast("cuda", dtype=torch.bfloat16):
        flat = lambda z: rearrange(z, "b c f h w -> b (f h w) c")
        x = torch.cat([flat(dit.patch_embedding(target[:, a])) for a in range(NA)]
                      + [flat(dit.patch_embedding(hist[:, k])) for k in range(NH)]
                      + [flat(dit.patch_embedding(first[:, a])) for a in range(NA)], dim=1)   # B L C
        with torch.amp.autocast("cuda", dtype=torch.float32):
            tv = torch.stack([timestep, torch.zeros_like(timestep)], 1).flatten().float()     # [sigma, 0] per sample
            emb = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, tv).float()).view(B, 2, -1)
            mod = dit.time_projection(emb).unflatten(2, (6, dit.dim))                         # B 2 6 C
            sel = torch.zeros(N_TGT, dtype=torch.long, device=dev)
            sel[:HW] = 1                                                                      # initial frame: noise level 0
            e_head = emb.repeat_interleave(NA, 0)[:, sel]                                     # (B a) 2340 C
            e_sigma = torch.nn.functional.silu(emb[:, 0]).float()                             # noise-level embedding
            sigma_m = enc.sigma_proj(torch.nn.functional.silu(emb[:, 0])).float()             # B 11 d_a + C
        ctx = dit.text_embedding(context.flatten(0, 1))                                       # (B a) 512 C
        cam = cam.to(x.dtype)
        aemb = dit.agent_embed(token_agent(hist_agent)).to(x.dtype)
        gidx, gvalid = group_index(hist_agent)
        # anchors: initial features h^0, projection-based connectivity and 3D RoPE at the sampled positions
        H = enc.init_features(anchors["pos"], anchors["anchor_type"])
        conn = enc.connection_features(anchors["conn_depth"], anchors["conn_dir"], anchors["conn_offset"],
                                       anchors["conn_agent"], anchors["conn_frame"])
        conn_anchor, conn_token, anchor_sample = anchors["conn_anchor"], anchors["conn_token"], anchors["anchor_sample"]
        amask = None if bool((anchor_sample == anchor_sample[0]).all()) \
            else (anchor_sample[:, None] == anchor_sample[None, :])
        arope = enc.anchor_rope(anchors["pos"], cfg.dim // cfg.heads)
        sigma_mod = (sigma_m, anchor_sample, torch.arange(B * NA * N_TGT, device=dev) // (NA * N_TGT))
        stages = {b: s for s, b in enumerate(refinement_blocks(cfg, len(dit.blocks)))}
        log_depth = anchors["log_depth0"].float()                                             # u^0: restarts every pass
        n_ckpt = len(dit.blocks) if ckpt_blocks is None else int(ckpt_blocks)
        tgt_view = lambda z: z[:, :NA * N_TGT].reshape(B * NA, N_TGT, -1)
        for i, block in enumerate(dit.blocks):
            args = (block, x, H, mod, freqs, ctx, cam, aemb, conn, conn_anchor, conn_token, gidx, gvalid, amask, arope,
                    sigma_mod)
            if grad_ckpt and i < n_ckpt and torch.is_grad_enabled():
                x, H = torch.utils.checkpoint.checkpoint(block_forward, *args, use_reentrant=False)
            else:
                x, H = block_forward(*args)
            if i in stages:                                                                   # anchor refinement stage
                log_depth, pred, conn, conn_anchor, conn_token, arope = refine_anchors(
                    dit, stages[i], tgt_view(x), H, log_depth, anchors, e_sigma)
                if depth_preds is not None:
                    depth_preds.append(pred)
        x = dit.head(tgt_view(x), e_head)                                                     # (B a) 2340 .
    u = x.view(B, NA, LF, TH, TW, 1, 2, 2, dit.out_dim)
    return torch.einsum("bafhwpqrc->bacfphqwr", u).reshape(B, NA, dit.out_dim, LF, LH, LW).float()
