import math

import torch
import torch.nn as nn

from .anchor_attention import fourier
from .connectivity import connect_anchors_torch


class RefinementHead(nn.Module):
    """Input projections shared by the refinement stages + one two-layer MLP per stage (last layer zero-init, so the
    predicted offset starts at zero)."""

    def __init__(self, dim, cfg, n_stages):
        super().__init__()
        D = cfg.dim
        self.depth_oct = cfg.depth_octaves
        self.norm_anchor, self.norm_token = nn.LayerNorm(D), nn.LayerNorm(dim)
        self.proj_token, self.proj_sigma = nn.Linear(dim, D), nn.Linear(dim, D)
        self.proj_depth = nn.Linear(1 + 2 * self.depth_oct, D)
        self.stage_mlp = nn.ModuleList(
            nn.Sequential(nn.Linear(D, cfg.refine_hidden), nn.GELU(), nn.Linear(cfg.refine_hidden, 1))
            for _ in range(n_stages))
        for m in self.stage_mlp:
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)

    def forward(self, stage, h, s, u, e_sigma):
        """h [M, d_a] anchor features, s [M, dim] source-token features, u [M] current log-depth normalised to [0, 1]
        over the sampling range, e_sigma [M, dim] noise-level embedding -> MLP_r output [M] fp32 (the log-depth offset is
        alpha tanh of it)."""
        z = torch.cat([u[:, None].float(), fourier(u[:, None], self.depth_oct)], -1)
        f = self.norm_anchor(h) + self.proj_token(self.norm_token(s)) + self.proj_depth(z) + self.proj_sigma(e_sigma.float())
        return self.stage_mlp[stage](f).squeeze(-1).float()


def refine_anchors(dit, stage, x, H, log_depth, anchors, e_sigma):
    """Refinement stage `stage` (outside the block checkpoints): x [(B a), 2340, C] target tokens after the DiT block,
    H [K, d_a] anchor features, log_depth [M] u^(r-1) of the unobserved anchors -> (u^(r) clamped to the sampling range
    and detached, for the following blocks; the unclamped prediction, for the depth loss; connection features,
    conn_anchor, conn_token of the rebuilt connections; the 3D RoPE at the refined positions)."""
    enc, c = dit.anchor_encoder, dit.anchor_encoder.cfg
    lo, hi = math.log(c.depth_min), math.log(c.depth_max)
    M = anchors["unobs_idx"]
    s = x[anchors["src_stream"], anchors["src_token"]]                                        # source-token features
    with torch.amp.autocast("cuda", dtype=torch.float32):
        raw = dit.refinement_head(stage, H[M], s, (log_depth - lo) / (hi - lo), e_sigma[anchors["anchor_sample"][M]])
    pred = log_depth + float(c.refine_alpha) * torch.tanh(raw)                                # Eq. 8
    log_depth = pred.detach().clamp(lo, hi)
    pos64 = anchors["pos64"].index_put((M,), anchors["ray_o"] + anchors["ray_d"] * log_depth.double().exp()[:, None])
    e = connect_anchors_torch(pos64, anchors["anchor_sample"], anchors["c2w"], anchors["K"])
    conn = enc.connection_features(e["conn_depth"].float(), e["conn_dir"].float(), e["conn_offset"].float(),
                                   e["conn_agent"], e["conn_frame"])
    return log_depth, pred, conn, e["conn_anchor"], e["conn_token"], enc.anchor_rope(pos64.float(), c.dim // c.heads)
