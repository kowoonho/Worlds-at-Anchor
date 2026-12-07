import numpy as np
import torch

from .constants import H, HW, LF, NA, N_TGT, PX, TW, W


def token_rays(K):
    """Token-centre rays [HW, 3] in camera coordinates (unit z-component)."""
    v, u = np.meshgrid(np.arange(H // PX) * PX + PX / 2, np.arange(TW) * PX + PX / 2, indexing="ij")
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)


def project(P, c2w, K):
    """P [n, 3] world -> z, u, v [C, n] (pixels), ok [C, n] (in front and inside the image) for cameras c2w [C, 4, 4]."""
    R, o = c2w[:, :3, :3], c2w[:, :3, 3]
    xc = np.einsum("cji,cnj->cni", R, P[None] - o[:, None])                     # R^T (p - o)
    z = xc[..., 2]
    zc = np.maximum(z, 1e-6)
    u = K[0, 0] * xc[..., 0] / zc + K[0, 2]
    v = K[1, 1] * xc[..., 1] / zc + K[1, 2]
    ok = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return z, u, v, ok


def neighbour_tokens(z, u, v, ok):
    """-> point, camera, token row, token col, z of every (point, camera, one of the 2 x 2 surrounding tokens)."""
    ci, ni = np.nonzero(ok)
    tr, tc = np.floor(v[ci, ni] / PX - 0.5).astype(np.int64), np.floor(u[ci, ni] / PX - 0.5).astype(np.int64)
    zz = z[ci, ni]
    out = []
    for dr in range(2):
        for dc in range(2):
            r, c = tr + dr, tc + dc
            m = (r >= 0) & (r < H // PX) & (c >= 0) & (c < TW)
            out.append((ni[m], ci[m], r[m], c[m], zz[m]))
    return [np.concatenate(x) for x in zip(*out)]


def connect_anchors(P, c2w, K):
    """Anchors P [n, 3] -> anchor-token connections sorted by (anchor, camera, token): conn_anchor, conn_token (target-
    token id), conn_agent, conn_frame, conn_depth (anchor depth in that camera), conn_dir (unit camera -> anchor, camera
    frame), conn_offset (projection minus token centre, token units, in [-1, 1])."""
    z, u, v, ok = project(P, c2w, K)
    pi, ci, r, c, zz = neighbour_tokens(z, u, v, ok)
    uu, vv = u[ci, pi], v[ci, pi]
    off = np.stack([uu / PX - (c + 0.5), vv / PX - (r + 0.5)], -1)
    d = P[pi] - c2w[ci, :3, 3]
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    dc = np.einsum("eji,ej->ei", c2w[ci, :3, :3], d)                             # R^T d
    agent, frame = ci // LF, ci % LF
    order = np.lexsort((r * TW + c, ci, pi))
    tok = agent * N_TGT + frame * HW + r * TW + c
    f = lambda x: x[order]
    return {"conn_anchor": f(pi), "conn_token": f(tok), "conn_agent": f(agent), "conn_frame": f(frame),
            "conn_depth": f(zz), "conn_dir": f(dc), "conn_offset": f(off)}


def connect_anchors_torch(P, anchor_sample, c2w, K):
    """P [N, 3] anchors of the batch (each in its sample's world), anchor_sample [N] sample of each anchor,
    c2w [B, 26, 4, 4], K [B, 3, 3] -> the fields of connect_anchors for the batch (conn_anchor: batch anchor index,
    conn_token: (sample * 2 + agent) * 2340 + local token)."""
    R, o = c2w[anchor_sample, :, :3, :3], c2w[anchor_sample, :, :3, 3]          # N C 3 3, N C 3
    xc = torch.einsum("ncji,ncj->nci", R, P[:, None] - o)                       # R^T (p - o)
    Ka = K[anchor_sample]
    z = xc[..., 2]
    zc = z.clamp_min(1e-6)
    u = Ka[:, None, 0, 0] * xc[..., 0] / zc + Ka[:, None, 0, 2]
    v = Ka[:, None, 1, 1] * xc[..., 1] / zc + Ka[:, None, 1, 2]
    ok = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    pi, ci = torch.nonzero(ok, as_tuple=True)                                    # sorted by (anchor, camera)
    uu, vv, zz = u[pi, ci], v[pi, ci], z[pi, ci]
    tr, tc = torch.floor(vv / PX - 0.5).long(), torch.floor(uu / PX - 0.5).long()
    dd = torch.tensor([(a, b) for a in range(2) for b in range(2)], device=P.device)
    r, c = tr[:, None] + dd[:, 0], tc[:, None] + dd[:, 1]                        # projections x 4
    m = (r >= 0) & (r < H // PX) & (c >= 0) & (c < TW)
    li, _ = torch.nonzero(m, as_tuple=True)
    r, c = r[m], c[m]
    tl = r * TW + c
    o2 = torch.argsort(li * HW + tl)                                             # within a projection: by token id
    li, r, c, tl = li[o2], r[o2], c[o2], tl[o2]
    pe, ce = pi[li], ci[li]
    off = torch.stack([uu[li] / PX - (c + 0.5), vv[li] / PX - (r + 0.5)], -1)
    d = P[pe] - o[pe, ce]
    d = d / d.norm(dim=-1, keepdim=True)
    dc = torch.einsum("eji,ej->ei", R[pe, ce], d)
    agent, frame = ce // LF, ce % LF
    tok = (anchor_sample[pe] * NA + agent) * N_TGT + frame * HW + tl
    return {"conn_anchor": pe, "conn_token": tok, "conn_depth": zz[li], "conn_dir": dc, "conn_offset": off,
            "conn_agent": agent, "conn_frame": frame}
