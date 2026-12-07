import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from .constants import LF, NA


@dataclass
class AnchorAttentionConfig:
    dim: int = 1024                     # anchor feature dimension d_a
    heads: int = 8                      # 8 x 128 (= Wan head dim)
    ffn_mult: int = 3                   # anchor FFN hidden = 3072
    connection_hidden: int = 128        # hidden width of the connection-geometry MLP
    anchor_types: int = 2               # e_k: observed / unobserved
    rope_wavelength: tuple = (0.625, 320.0)   # 3D RoPE wavelengths in metres, log-spaced per axis
    pos_scale: float = 160.0            # PE(p): metres / 160, 10 octaves
    pos_octaves: int = 10
    depth_octaves: int = 8              # fourier octaves of the connection depth / the refinement log-depth
    dir_octaves: int = 4
    offset_octaves: int = 4
    depth_min: float = 2.0              # sampling depth range [rho_min, rho_max] in metres
    depth_max: float = 160.0
    refine_start: int = 2               # refinement stages after blocks start, start + every, ... (< last block)
    refine_every: int = 3
    refine_alpha: float = 4.4           # log-depth offset = alpha tanh(.), alpha ~ log(rho_max / rho_min)
    refine_hidden: int = 1024           # hidden width of the stage MLPs

    def to_dict(self):
        return asdict(self)


# noise-level modulation of the anchor side: (shift, scale, gate) for write / self-attention / FFN + (shift, scale) for read
SIGMA_MOD_N = 11


def fourier(x, n):
    """x [..., c] -> [..., c * 2n]: sin / cos of 2^i pi x, i < n."""
    f = (2.0 ** torch.arange(n, device=x.device, dtype=torch.float32)) * math.pi
    a = x.float()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def refinement_blocks(cfg, n_blocks):
    """DiT blocks l_r followed by a refinement stage (2, 5, ..., 26 for 30 blocks: R = 9 stages)."""
    return list(range(cfg.refine_start, n_blocks - 1, cfg.refine_every))


def _mod(ln, shift, scale):
    """AdaLN on an anchor LN output (fp32 math, ln's dtype out)."""
    return (ln.float() * (1 + scale) + shift).to(ln.dtype)


def _gate(g, u):
    return ((1 + g) * u.float()).to(u.dtype)


def rope_pairs(x, cos, sin):
    """x [1, h, N, d] -> pairs (x_2i, x_2i+1) rotated by cos / sin [N, d / 2] (fp32 math, x's dtype out)."""
    xf = x.float().unflatten(-1, (-1, 2))
    x0, x1 = xf[..., 0], xf[..., 1]
    c, s = cos[None, None], sin[None, None]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).flatten(-2).to(x.dtype)


def seg_attn(q, k, v, seg, n_seg):
    """Cross-attention over a flat list of anchor-token connections: q / k / v [E, h, d] (q gathered per connection),
    seg [E] = the query of each connection -> [n_seg, h, d]. fp32 softmax per query; a query without connections gets 0."""
    logit = (q.float() * k.float()).sum(-1) / math.sqrt(q.shape[-1])                       # E h
    mx = torch.full((n_seg, logit.shape[1]), -1e30, device=logit.device).scatter_reduce(
        0, seg[:, None].expand_as(logit), logit.detach(), "amax", include_self=True)
    p = torch.exp(logit - mx[seg])
    den = torch.zeros(n_seg, logit.shape[1], device=logit.device).index_add(0, seg, p)
    p = p / den[seg].clamp(min=1e-30)
    return torch.zeros(n_seg, *v.shape[1:], device=v.device).index_add(0, seg, p[..., None] * v.float())


class AnchorEncoder(nn.Module):
    """Shared by all blocks: the initial anchor features h^0, the connection-geometry features and the 3D RoPE of the
    anchor positions. The noise-level projection (sigma_proj) is attached by anchor_attention.model.load_model."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        D = cfg.dim
        self.query_embed = nn.Parameter(torch.randn(D) * 0.02)
        self.pos_embed = nn.Linear(3 + 6 * cfg.pos_octaves, D)
        n_geo = 2 * cfg.depth_octaves + 6 * cfg.dir_octaves + 4 * cfg.offset_octaves
        self.connection_mlp = nn.Sequential(nn.Linear(n_geo, cfg.connection_hidden), nn.GELU(),
                                            nn.Linear(cfg.connection_hidden, D))
        self.agent_embed = nn.Embedding(NA, D)
        self.frame_embed = nn.Embedding(LF, D)
        for e in (self.agent_embed, self.frame_embed):
            nn.init.normal_(e.weight, std=0.02)
        self.type_embed = nn.Embedding(cfg.anchor_types, D)
        nn.init.zeros_(self.type_embed.weight)

    def init_features(self, p, anchor_type):
        """h^0_k = q + PE(p_k) + e_k: p [K, 3] world metres, anchor_type [K] (0 observed / 1 unobserved) -> [K, d_a]."""
        x = p.float() / self.cfg.pos_scale
        pe = torch.cat([x, fourier(x, self.cfg.pos_octaves)], -1).to(self.query_embed.dtype)
        H = self.query_embed + self.pos_embed(pe)
        return H + self.type_embed(anchor_type).to(H.dtype)

    def connection_features(self, z, d, off, agent, frame):
        """Geometry feature [E, d_a] of every anchor-token connection, from the anchor's camera-axis depth in the token's
        camera z [E], the camera-frame view direction d [E, 3], the projection offset from the token centre off [E, 2]
        (token units) and the token's agent / latent frame."""
        c = self.cfg
        s = (torch.log(z.float().clamp(min=1e-3) / c.depth_min) / math.log(c.depth_max / c.depth_min)).clamp(-0.5, 1.5)
        f = torch.cat([fourier(s[:, None], c.depth_octaves), fourier(d, c.dir_octaves),
                       fourier(off / 1.5, c.offset_octaves)], -1)
        return self.connection_mlp(f.to(self.pos_embed.weight.dtype)) + self.agent_embed(agent) + self.frame_embed(frame)

    def anchor_rope(self, p, head_dim):
        """Anchor positions p [K, 3] metres -> (cos, sin) [K, head_dim / 2] of the axial 3D RoPE (x / y / z = 21 / 21 / 22
        pairs)."""
        half = head_dim // 2
        n = [half // 3, half // 3, half - 2 * (half // 3)]
        lo, hi = (float(v) for v in self.cfg.rope_wavelength)
        ang = []
        for a, k in enumerate(n):
            lam = torch.logspace(math.log10(hi), math.log10(lo), k, device=p.device, dtype=torch.float32)
            ang.append(p[:, a:a + 1].float() * (2 * math.pi / lam))
        ang = torch.cat(ang, 1)
        return ang.cos(), ang.sin()


class AnchorAttentionBlock(nn.Module):
    """3D Anchor Attention of one DiT block: video-to-anchor (write) -> anchor processing (self-attention + FFN) ->
    anchor-to-video (read)."""

    def __init__(self, dim, cfg):
        super().__init__()
        D, self.h = cfg.dim, cfg.heads
        # video-to-anchor (write): anchor queries, video keys / values (+ connection geometry)
        self.write_norm_anchor, self.write_norm_video = nn.LayerNorm(D), nn.LayerNorm(dim)
        self.write_q, self.write_k, self.write_v = nn.Linear(D, D), nn.Linear(dim, D), nn.Linear(dim, D)
        self.write_o = nn.Linear(D, D)
        self.write_k_conn, self.write_v_conn = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        # anchor processing: self-attention (output projection zero-init) and FFN
        self.self_norm, self.self_qkv, self.self_o = nn.LayerNorm(D), nn.Linear(D, 3 * D), nn.Linear(D, D)
        nn.init.zeros_(self.self_o.weight); nn.init.zeros_(self.self_o.bias)
        self.ffn_norm = nn.LayerNorm(D)
        self.ffn = nn.Sequential(nn.Linear(D, cfg.ffn_mult * D), nn.GELU(), nn.Linear(cfg.ffn_mult * D, D))
        # anchor-to-video (read): video queries, anchor keys (content only) / values (+ connection geometry)
        self.read_norm_video, self.read_norm_anchor = nn.LayerNorm(dim), nn.LayerNorm(D)
        self.read_q, self.read_k, self.read_v = nn.Linear(dim, D), nn.Linear(D, D), nn.Linear(D, D)
        self.read_o = nn.Linear(D, dim, bias=False)             # no bias: a token without connections gets exactly 0
        self.read_v_conn = nn.Linear(D, D, bias=False)
        for m in (self.write_k_conn, self.write_v_conn, self.read_v_conn, self.read_o):
            nn.init.zeros_(m.weight)
        self.sigma_bias = nn.Parameter(torch.zeros(SIGMA_MOD_N * D + dim))  # per-block bias of the noise-level modulation

    def _heads(self, z):
        return z.view(z.shape[0], self.h, z.shape[-1] // self.h)

    def video_to_anchor(self, x, H, conn, conn_anchor, conn_token, shift, scale, gate):
        """Write (Eq. 3): every anchor gathers from its connected video tokens N(k)."""
        q = self._heads(self.write_q(_mod(self.write_norm_anchor(H), shift, scale)))
        xn = self.write_norm_video(x)
        k = self._heads(self.write_k(xn)[conn_token] + self.write_k_conn(conn))
        v = self._heads(self.write_v(xn)[conn_token] + self.write_v_conn(conn))
        m = seg_attn(q[conn_anchor], k, v, conn_anchor, H.shape[0]).flatten(1).to(H.dtype)
        return H + _gate(gate, self.write_o(m))

    def anchor_processing(self, H, amask, arope, mods):
        """Eq. 4: self-attention over the anchors with the 3D RoPE of the current anchor positions, then the FFN."""
        sh_a, sc_a, g_a, sh_f, sc_f, g_f = mods
        h, D = self.h, H.shape[-1]
        q, k, v = (z.transpose(0, 1)[None]
                   for z in self.self_qkv(_mod(self.self_norm(H), sh_a, sc_a)).view(H.shape[0], 3, h, D // h).unbind(1))
        q, k = rope_pairs(q, *arope), rope_pairs(k, *arope)
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=amask)           # 1 h K d
        H = H + _gate(g_a, self.self_o(o[0].transpose(0, 1).flatten(1)))
        return H + _gate(g_f, self.ffn(_mod(self.ffn_norm(H), sh_f, sc_f)))

    def anchor_to_video(self, x, H, conn, conn_anchor, conn_token, shift, scale, gate):
        """Read (Eq. 5): every target video token retrieves from its connected anchors M(j) -> the update of x."""
        q = self._heads(self.read_q(self.read_norm_video(x)))
        hn = _mod(self.read_norm_anchor(H), shift, scale)
        k = self._heads(self.read_k(hn)[conn_anchor])
        v = self._heads(self.read_v(hn)[conn_anchor] + self.read_v_conn(conn))
        r = seg_attn(q[conn_token], k, v, conn_token, x.shape[0]).flatten(1).to(x.dtype)
        return _gate(gate, self.read_o(r))

    def forward(self, x, H, conn, conn_anchor, conn_token, amask, arope, sigma_mod):
        """x [T, dim] target video tokens of the batch (flat), H [K, d_a] anchor features, conn [E, d_a] connection
        geometry features, conn_anchor / conn_token [E] anchor / token index of each connection, amask [K, K] bool
        (True = same sample) or None (one sample), arope (cos, sin) [K, d_a / heads / 2], sigma_mod =
        (sigma_proj(SiLU(e_sigma)) [B, 11 d_a + dim] fp32, sample of each anchor [K], sample of each token [T])
        -> (update of x [T, dim], H [K, d_a])."""
        D = H.shape[-1]
        mm = sigma_mod[0] + self.sigma_bias.float()
        A = mm[:, :SIGMA_MOD_N * D].view(-1, SIGMA_MOD_N, D)[sigma_mod[1]]                    # K 11 d_a
        sh_w, sc_w, g_w, sh_a, sc_a, g_a, sh_f, sc_f, g_f, sh_r, sc_r = A.unbind(1)
        g_r = mm[:, SIGMA_MOD_N * D:][sigma_mod[2]]                                           # T dim
        H = self.video_to_anchor(x, H, conn, conn_anchor, conn_token, sh_w, sc_w, g_w)
        H = self.anchor_processing(H, amask, arope, (sh_a, sc_a, g_a, sh_f, sc_f, g_f))
        return self.anchor_to_video(x, H, conn, conn_anchor, conn_token, sh_r, sc_r, g_r), H
