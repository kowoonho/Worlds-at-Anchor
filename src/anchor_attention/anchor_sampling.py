import heapq

import numpy as np
from scipy.spatial import cKDTree

from .connectivity import connect_anchors, neighbour_tokens, project, token_rays
from .constants import DEPTH_CELL, H, HW, LF, N_TGT, NCAM, PX, TW, W

OBSERVED, UNOBSERVED = 0, 1


def default_sampling_config():
    return {"k_obs": 512, "k_total": 1536, "close_ratio": 0.1, "free_space_margin": 0.1,
            "depth_min": 2.0, "depth_max": 160.0, "n_candidate_depths": 16, "n_depth_bins": 6}


def unproject(depth, c2w, K):
    """depth [V, h, w] (camera-axis, m), c2w [V, 4, 4] -> points [V, h w, 3], z [V, h w] (cell centres)."""
    h, w = depth.shape[-2:]
    v, u = np.meshgrid((np.arange(h) + 0.5) * H / h, (np.arange(w) + 0.5) * W / w, indexing="ij")
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    z = depth.reshape(len(depth), -1).astype(np.float64)
    return np.einsum("vij,vnj->vni", c2w[:, :3, :3], ray[None] * z[..., None]) + c2w[:, None, :3, 3], z


# ---------------------------------------------------------------- observed anchors
def farthest_point_sampling(P, zeta, n):
    """Farthest point sampling of P [N, 3] with the depth-normalised distance ||p - p'|| / zeta(p) (Eq. 13)
    -> indices (start: the nearest point)."""
    if len(P) <= n or n <= 0:
        return np.arange(min(len(P), max(n, 0)))
    out = np.empty(n, np.int64)
    out[0] = int(np.argmin(zeta))
    mind = np.full(len(P), np.inf)
    inv = 1.0 / zeta
    for i in range(1, n):
        mind = np.minimum(mind, np.sqrt(((P - P[out[i - 1]]) ** 2).sum(-1)) * inv)
        out[i] = int(np.argmax(mind))
    return out


def sample_observed_anchors(tgt_c2w, K, init_c2w, init_depth, cfg):
    """Back-projected initial-frame depths -> A_obs [<= K_obs, 3], stats."""
    P, z = unproject(init_depth, init_c2w, K)
    P, z = P.reshape(-1, 3), z.reshape(-1)
    valid = (z > 1e-3) & np.isfinite(z)
    P = P[valid]
    zt, _, _, ok = project(P, tgt_c2w, K)
    ok = ok & (zt >= cfg["depth_min"]) & (zt <= cfg["depth_max"])
    inside, zeta = ok.any(0), np.where(ok, zt, np.inf).min(0)
    P, zeta = P[inside], zeta[inside]
    A = P[farthest_point_sampling(P, zeta, int(cfg["k_obs"]))]
    return A, {"n_valid_depth": int(valid.sum()), "n_obs_candidates": len(P), "k_obs": len(A)}


# ---------------------------------------------------------------- unobserved anchors
def in_free_space(C, init_c2w, init_depth, K, margin):
    """Candidates C [N, 3] -> bool [N]: between an initial-frame camera and its estimated surface."""
    z, u, v, ok = project(C, init_c2w, K)
    gh, gw = init_depth.shape[-2:]
    r = np.clip((v * gh / H).astype(np.int64), 0, gh - 1)
    c = np.clip((u * gw / W).astype(np.int64), 0, gw - 1)
    d = init_depth[np.arange(len(init_c2w))[:, None], r, c]
    return (ok & (d > 1e-3) & (z < (1 - margin) * d)).any(0)


def coverage_regions(P, c2w, K, cfg):
    """Coverage regions G(p) of points P [n, 3] in the target cameras: CSR (ptr [n + 1], region [M])."""
    pi, ci, r, c, zz = neighbour_tokens(*project(P, c2w, K))
    nb = cfg["n_depth_bins"]
    zb = np.geomspace(cfg["depth_min"], cfg["depth_max"], nb + 1)[1:-1]
    region = ((ci * HW + r * TW + c) * nb + np.digitize(zz, zb)).astype(np.int64)
    key = np.unique(pi.astype(np.int64) * (NCAM * HW * nb) + region)
    pi, region = key // (NCAM * HW * nb), key % (NCAM * HW * nb)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(pi, minlength=len(P)))])
    return ptr, region


def greedy_sample(ptr, region, n_pick, n_regions, ray):
    """GreedySample (Eq. 6, Alg. 1): repeatedly take the candidate with the highest score S(p) = sum_g 1 / (1 + m_g)
    (Eq. 14) and drop the other candidates on its source ray. Lazy evaluation (exact for this diminishing-returns
    score; ties -> lower index)."""
    m = np.zeros(n_regions)
    score = lambda k: float((1.0 / (1.0 + m[region[ptr[k]:ptr[k + 1]]])).sum())
    heap = [(-score(k), k) for k in range(len(ptr) - 1)]
    heapq.heapify(heap)
    out, used = [], set()
    while len(out) < n_pick and heap:
        _, k = heapq.heappop(heap)
        if ray[k] in used:
            continue
        s = score(k)
        if heap and s < -heap[0][0] - 1e-12:                                      # stale upper bound -> re-insert
            heapq.heappush(heap, (-s, k))
            continue
        out.append(k)
        used.add(ray[k])
        m[region[ptr[k]:ptr[k + 1]]] += 1
    return out


def sample_unobserved_anchors(A_obs, k_unobs, tgt_c2w, K, init_c2w, init_depth, cfg):
    """-> A_unobs [<= k_unobs, 3], (camera, token, depth) of every source ray, stats."""
    # candidate k = camera * (n_candidate_depths * HW) + depth * HW + token
    dep = np.geomspace(cfg["depth_min"], cfg["depth_max"], cfg["n_candidate_depths"])
    ray = token_rays(K)
    C = np.concatenate([((ray[None] * dep[:, None, None]) @ tgt_c2w[c, :3, :3].T + tgt_c2w[c, :3, 3]).reshape(-1, 3)
                        for c in range(NCAM)])
    rho = np.tile(np.repeat(dep, HW), NCAM)
    free = in_free_space(C, init_c2w, init_depth, K, float(cfg["free_space_margin"]))
    close = cKDTree(A_obs).query(C, k=1)[0] < float(cfg["close_ratio"]) * rho if len(A_obs) else np.zeros(len(C), bool)
    cam_k = np.arange(len(C)) // (len(dep) * HW)
    tok_k = np.arange(len(C)) % HW
    valid = np.nonzero(~free & ~close & (cam_k % LF != 0))[0]                     # C_valid; I_0 rays: observed anchors
    ki = np.zeros(0, np.int64)
    if k_unobs > 0 and len(valid):
        ptr, region = coverage_regions(C[valid], tgt_c2w, K, cfg)
        pick = greedy_sample(ptr, region, k_unobs, NCAM * HW * cfg["n_depth_bins"], cam_k[valid] * HW + tok_k[valid])
        ki = valid[np.array(pick, np.int64)]
    st = {"k_unobs": len(ki), "n_candidates": len(C), "n_free_space": int(free.sum()),
          "n_close": int((close & ~free).sum()), "n_valid": len(valid)}
    return C[ki], (cam_k[ki], tok_k[ki], rho[ki]), st


def sample_anchors(tgt_c2w, K, init_c2w, init_depth, cfg):
    """-> anchors [K, 3] (observed first), |A_obs|, stats, (camera, token, depth) of every unobserved source ray."""
    A, st = sample_observed_anchors(tgt_c2w, K, init_c2w, init_depth, cfg)
    U, src, st_u = sample_unobserved_anchors(A, int(cfg["k_total"]) - len(A), tgt_c2w, K, init_c2w, init_depth, cfg)
    return np.concatenate([A, U]), len(A), {**st, **st_u}, src


def source_token_depth(target_depth, cam, tok, dmin, dmax):
    """target_depth [26, 20, 36] (m, 0 = sky / invalid) -> depth-loss target of every source ray: the median of the
    source token's 2 x 2 valid depth cells; none valid -> dmax; clamped to [dmin, dmax]."""
    k = PX // DEPTH_CELL
    r, c = tok // TW, tok % TW
    cells = np.stack([target_depth[cam, k * r + i, k * c + j] for i in range(k) for j in range(k)], -1).astype(np.float64)
    cells = np.where(cells > 1e-3, cells, np.nan)
    has = np.isfinite(cells).any(-1)
    med = np.nanmedian(np.where(has[:, None], cells, 0.0), -1)
    return np.clip(np.where(has, med, dmax), dmin, dmax)


def chunk_anchors(tgt_c2w, K, init_c2w, init_depth, cfg=None, target_depth=None):
    """The anchors of one chunk, their connections and source rays.

    tgt_c2w [26, 4, 4] target cameras, K [3, 3], init_c2w [2, 4, 4] / init_depth [2, 20, 36] both agents' initial-frame
    cameras and MapAnything depth, target_depth [26, 20, 36] (training only) -> (dict of numpy arrays, stats):
      pos [K, 3] f32, anchor_type [K] (0 observed / 1 unobserved);
      connections (connectivity.connect_anchors): conn_anchor / conn_token / conn_agent / conn_frame [E] int64,
      conn_depth [E], conn_dir [E, 3], conn_offset [E, 2];
      unobserved source rays (observed rows -1 / 0): src_cam, src_tok [K], ray_o, ray_d [K, 3] f64 (p = o + rho d at
      camera-axis depth rho), log_depth0 [K] (u^0 = log rho^0);
      pos64 [K, 3], c2w [26, 4, 4], K (float64, for the connectivity rebuild after refinement);
      log_depth_gt [K] (with target_depth).
    """
    cfg = {**default_sampling_config(), **(cfg or {})}
    P, k_obs, st, (cam, tok, rho0) = sample_anchors(tgt_c2w, K, init_c2w, init_depth, cfg)
    e = connect_anchors(P, tgt_c2w, K)
    n, nu = len(P), len(cam)
    pad = lambda x, v: np.concatenate([np.full((k_obs,) + x.shape[1:], v, x.dtype), x])
    ray = token_rays(K)[tok]
    geo = {"pos": P.astype(np.float32), "conn_anchor": e["conn_anchor"].astype(np.int64),
           "conn_token": e["conn_token"].astype(np.int64), "conn_agent": e["conn_agent"].astype(np.int64),
           "conn_frame": e["conn_frame"].astype(np.int64), "conn_depth": e["conn_depth"].astype(np.float32),
           "conn_dir": e["conn_dir"].astype(np.float32), "conn_offset": e["conn_offset"].astype(np.float32),
           "anchor_type": np.where(np.arange(n) < k_obs, OBSERVED, UNOBSERVED).astype(np.int64),
           "src_cam": pad(cam.astype(np.int64), -1), "src_tok": pad(tok.astype(np.int64), -1),
           "ray_o": pad(tgt_c2w[cam, :3, 3].astype(np.float64), 0.0),
           "ray_d": pad(np.einsum("nij,nj->ni", tgt_c2w[cam, :3, :3], ray).astype(np.float64), 0.0),
           "log_depth0": pad(np.log(rho0).astype(np.float32), 0.0), "pos64": P.astype(np.float64),
           "c2w": np.asarray(tgt_c2w, np.float64), "K": np.asarray(K, np.float64)}
    assert nu == n - k_obs
    if target_depth is not None:
        rg = source_token_depth(target_depth, cam, tok, cfg["depth_min"], cfg["depth_max"]) if nu else np.zeros(0)
        geo["log_depth_gt"] = pad(np.log(rg).astype(np.float32), 0.0)
        st["log_depth_err0"] = float(np.abs(np.log(rho0) - np.log(rg)).mean()) if nu else 0.0
    st["token_coverage"] = len(np.unique(e["conn_token"])) / (2 * N_TGT)
    st["n_connections"] = len(e["conn_anchor"])
    return geo, st
