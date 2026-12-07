"""Raw two-agent clips -> the window records that the caches hold (anchor_attention/data.py).

A raw source is used either directly in training (`raw: true` in the config: every window is decoded by the dataloader
workers and encoded on the training GPU) or once by scripts/precompute.py, which writes the same records to disk.

Clip directory (Unreal navcam capture):
    owner_*.mp4, partner_*.mp4    the two agents' views (25 fps)
    camera_poses.jsonl            one row per frame: sample_index, owner / partner {camera_position_cm,
                                  camera_quaternion_xyzw}; Unreal frame (cm, +X forward, +Y right, +Z up, left-handed)
    metadata.json                 frame_count, width, height, camera_intrinsics {fx, fy, cx, cy}_pixels
Cameras are converted to OpenCV (+x right, +y down, +z forward) in a right-handed world in metres (world Y negated).

Windows. A window is 97 samples = every `step`-th raw frame (default 1: every frame) of 96 step + 1 raw frames; windows
start every 48 step raw frames, so consecutive windows overlap by one chunk. Samples 0..47 are the history, 48..96 the target chunk.
  target   the 49 target frames of each agent encoded as one clip (causal VAE: latent 0 = sample 48 alone)
  ref      6 reference frames, each encoded alone:
           history  4 of the 96 history frames of both agents, greedy coverage of the union of the 26 target
                    frustums (rollout.pick_history)
           first    frame f uniform over the samples 0..m (m = the earliest picked history sample), fixed per
                    window by (seed, index), the same f for both agents
  depth    MapAnything metric depth on the 20 x 36 grid: both initial frames (one call) and all 26 latent-aligned
           target views (one call)
  text     umt5-xxl of "<scene> <view_a>" per agent, from a captions file (optional; no caption = empty prompt)

Captions: jsonl rows {"clip_dir", "start", "scene", "view1", "view2"} (view1 = owner, view2 = partner), written by
src/scripts/caption.py (anchor_attention/captions.py).
"""
import functools
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .captions import load_captions
from .constants import INIT_ROW, H, LATENT_CH, LF, LH, LW, NA, NH, TARGET_FRAMES, W, WINDOW
from .video_io import decode_frames, resize_crop

ROLES = ("owner", "partner")
HIST_SAMPLES = INIT_ROW                                # history candidates: samples 0 .. 47 of each agent
TARGET_SAMPLES = list(range(INIT_ROW, WINDOW))         # the 49 target frames

# Unreal camera axes (x forward, y right, z up) -> OpenCV camera axes, and the world-Y flip that makes the left-handed
# Unreal world right-handed (so the camera rotations stay proper rotations)
UE_TO_CV = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
WORLD_FLIP = np.diag([1.0, -1.0, 1.0])


# ---------------------------------------------------------------- clips
def _quat_to_matrix(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = np.empty(q.shape[:-1] + (3, 3))
    out[..., 0, 0] = 1 - 2 * (y * y + z * z); out[..., 0, 1] = 2 * (x * y - z * w); out[..., 0, 2] = 2 * (x * z + y * w)
    out[..., 1, 0] = 2 * (x * y + z * w); out[..., 1, 1] = 1 - 2 * (x * x + z * z); out[..., 1, 2] = 2 * (y * z - x * w)
    out[..., 2, 0] = 2 * (x * z - y * w); out[..., 2, 1] = 2 * (y * z + x * w); out[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return out


@functools.lru_cache(maxsize=64)
def load_tracks(clip):
    """camera_poses.jsonl -> {role: cam2world [F, 4, 4] float64} (OpenCV cameras, right-handed world, metres)."""
    rows = [json.loads(line) for line in (Path(clip) / "camera_poses.jsonl").read_text().splitlines() if line.strip()]
    rows.sort(key=lambda r: int(r["sample_index"]))
    out = {}
    for role in ROLES:
        pos = np.array([r[role]["camera_position_cm"] for r in rows], dtype=np.float64) * 0.01 @ WORLD_FLIP.T
        quat = np.array([r[role]["camera_quaternion_xyzw"] for r in rows], dtype=np.float64)
        c2w = np.tile(np.eye(4), (len(rows), 1, 1))
        c2w[:, :3, :3] = WORLD_FLIP @ _quat_to_matrix(quat) @ UE_TO_CV
        c2w[:, :3, 3] = pos
        out[role] = c2w
    return out


def adjust_intrinsics(K, src_hw, dst_hw):
    """A pinhole K through video_io.resize_crop (short-side resize, centre crop)."""
    scale = max(dst_hw[0] / src_hw[0], dst_hw[1] / src_hw[1])
    new_h, new_w = int(round(src_hw[0] * scale)), int(round(src_hw[1] * scale))
    out = np.array(K, dtype=np.float64)
    out[0, 0] *= scale
    out[1, 1] *= scale
    out[0, 2] = out[0, 2] * scale - (new_w - dst_hw[1]) // 2
    out[1, 2] = out[1, 2] * scale - (new_h - dst_hw[0]) // 2
    return out


@functools.lru_cache(maxsize=64)
def clip_info(clip):
    """-> ({role: video path}, K [3, 3] at 576 x 320, metadata)."""
    clip = Path(clip)
    meta = json.loads((clip / "metadata.json").read_text())
    videos = {}
    for role in ROLES:
        found = sorted(clip.glob(f"{role}_*.mp4"))
        if not found:
            raise FileNotFoundError(f"no {role}_*.mp4 in {clip}")
        videos[role] = str(found[0])
    k = meta["camera_intrinsics"]
    K = np.array([[k["fx_pixels"], 0, k["cx_pixels"]], [0, k["fy_pixels"], k["cy_pixels"]], [0, 0, 1]], np.float64)
    return videos, adjust_intrinsics(K, (int(meta["height"]), int(meta["width"])), (H, W)), meta


def list_raw_windows(root, step=1, split=None):
    """[{index, clip_dir, start}]: every clip in path order, start = 0, 48 step, .. while the window fits. Clips: the
    `<split>_clips` list of <root>/split.json when split is given, else every directory with a metadata.json."""
    root, clips = Path(root), _clips(root, split)
    span = (WINDOW - 1) * step + 1
    out = []
    for clip_dir in clips:
        n = int(json.loads((root / clip_dir / "metadata.json").read_text())["frame_count"])
        for start in range(0, n - span + 1, HIST_SAMPLES * step):
            out.append({"index": len(out), "clip_dir": clip_dir, "start": start})
    return out


def _clips(root, split):
    root = Path(root)
    if split:
        return sorted(json.loads((root / "split.json").read_text())[f"{split}_clips"])
    return sorted(str(p.parent.relative_to(root)) for p in root.rglob("metadata.json"))


def list_eval_windows(root, split=None, chunks=3):
    """Rollout windows [{index, clip_dir, start}]: one per clip with at least 1 + 48 chunks frames, from frame 0, every
    raw frame; index = the clip's position in path order."""
    out = []
    for i, clip_dir in enumerate(_clips(root, split)):
        if int(json.loads((Path(root) / clip_dir / "metadata.json").read_text())["frame_count"]) >= 1 + 48 * chunks:
            out.append({"index": i, "clip_dir": clip_dir, "start": 0})
    return out


# ---------------------------------------------------------------- windows (CPU: dataloader workers)
class RawWindows(Dataset):
    """One raw window -> pixels, cameras, the history / first-frame choice and the caption texts."""

    def __init__(self, root, step=1, split=None, captions=None, seed=0, windows=None):
        self.root, self.step, self.seed = Path(root), int(step), int(seed)
        self.windows = windows if windows is not None else list_raw_windows(root, step, split)
        if not self.windows:
            raise FileNotFoundError(f"no windows of {(WINDOW - 1) * self.step + 1} raw frames under {root}")
        self.captions = load_captions(captions) if captions else {}

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        from .rollout import pick_history
        w = self.windows[i]
        index, clip_dir, start, step = int(w["index"]), w["clip_dir"], int(w["start"]), self.step
        clip = str(self.root / clip_dir)
        videos, K, meta = clip_info(clip)
        tracks = load_tracks(clip)
        raw = [start + s * step for s in range(WINDOW)]                             # clip frame of every sample
        cam = {r: tracks[r][raw] for r in ROLES}                                    # [97, 4, 4] float64
        assert all(len(c) == WINDOW for c in cam.values()), f"{clip_dir}@{start}: short camera track"

        tgt_c2w = np.concatenate([cam[r][TARGET_FRAMES] for r in ROLES])            # 26 target cameras
        cand = [(r, s) for r in ROLES for s in range(HIST_SAMPLES)]
        picks = pick_history(tgt_c2w, np.concatenate([cam[r][:HIST_SAMPLES] for r in ROLES]), K)
        hist = [(*cand[j], g, c) for j, g, c in picks]                              # (role, sample, gain, coverage)
        m = min(s for _, s, _, _ in hist)
        f = int(np.random.default_rng([self.seed, index]).integers(0, m + 1))       # first-frame sample <= m

        tgt_pix, single = [], {}
        for r in ROLES:
            extra = sorted({s for rr, s, _, _ in hist if rr == r} | {f})
            order = extra + TARGET_SAMPLES
            frames = dict(zip(order, resize_crop(decode_frames(videos[r], [raw[s] for s in order]), H, W)))
            tgt_pix.append(np.stack([frames[s] for s in TARGET_SAMPLES]))
            single.update({(r, s): frames[s] for s in extra})
        singles = [(r, s) for r, s, _, _ in hist] + [(r, f) for r in ROLES]         # 4 history, then owner / partner first
        return {
            "index": index, "clip_dir": clip_dir, "start": start, "K": torch.from_numpy(K).float(),
            "cam2world": torch.from_numpy(np.stack([cam[r] for r in ROLES])).float(),          # 2 97 4 4
            "tgt": torch.from_numpy(np.stack(tgt_pix)),                                        # 2 49 H W 3 uint8
            "single": torch.from_numpy(np.stack([single[o] for o in singles])),                # 6 H W 3 uint8
            "history": {"role": [r for r, _, _, _ in hist], "frame": [s * step for _, s, _, _ in hist],
                        "sample": [s for _, s, _, _ in hist], "gain": [g for _, _, g, _ in hist],
                        "coverage": [c for _, _, _, c in hist],
                        "cam2world": torch.from_numpy(np.stack([cam[r][s] for r, s, _, _ in hist])).float()},
            "first": {"frame": f * step, "sample": f, "m": m * step,
                      "cam2world": torch.from_numpy(np.stack([cam[r][f] for r in ROLES])).float()},
            "captions": self.captions.get((clip_dir, start)),
            "source": {"root": str(self.root), "clip_dir": clip_dir, "step": step,
                       "owner_video": Path(videos["owner"]).name, "partner_video": Path(videos["partner"]).name,
                       "frame_count": int(meta["frame_count"])}}


# ---------------------------------------------------------------- encoders (GPU)
class RawEncoder:
    """Wan2.2 VAE + MapAnything depth + umt5-xxl: a RawWindows item -> the cache records of that window."""

    def __init__(self, wan_ckpt, device, text=True):
        from . import wan
        from .depth import MapAnythingDepth
        self.device = torch.device(device)
        self.vae = wan.load_vae(Path(wan_ckpt) / "Wan2.2_VAE.pth", self.device)
        self.depth = MapAnythingDepth(self.device)
        self.text = wan.load_text_encoder(wan_ckpt, self.device) if text else None

    def _vae(self, pix):
        """uint8 [N, T, H, W, 3] -> [N, 48, t, 20, 36] fp16 (fp32 VAE, one clip per call)."""
        x = pix.movedim(-1, 1).float().div_(127.5).sub_(1.0)                        # N 3 T H W
        return torch.stack(self.vae.encode([c.to(self.device) for c in x])).to(torch.float16).cpu()

    @torch.no_grad()
    def __call__(self, it):
        """-> {"win", "ref", "text" (None without a caption), "depth_init", "depth_target"} as the cache files."""
        index, K = it["index"], it["K"]
        lat_tgt = self._vae(it["tgt"])                                              # 2 48 13 20 36
        lat_one = self._vae(it["single"][:, None])                                  # 6 48 1 20 36
        assert tuple(lat_tgt.shape) == (NA, LATENT_CH, LF, LH, LW), lat_tgt.shape
        win = {"index": index, "clip_dir": it["clip_dir"], "start": it["start"], "K": K,
               "cam2world": it["cam2world"], "lat_tgt": lat_tgt, "source": it["source"]}
        h = it["history"]
        ref = {"index": index, "clip_dir": it["clip_dir"], "start": it["start"], "K": K,
               "history": {**h, "lat": lat_one[:NH].contiguous()},
               "first": {**it["first"], "lat": lat_one[NH:].contiguous()}}

        # depth: the cameras of the 26 latent-aligned target frames (agent-major); the initial frame = the first of each agent
        c2w = it["cam2world"].double().numpy()[:, TARGET_FRAMES]                    # 2 13 4 4
        pix = it["tgt"][:, ::4].numpy()                                             # 2 13 H W 3
        Kn = K.double().numpy()
        d_init = self.depth(pix[:, 0], c2w[:, 0], Kn[None].repeat(NA, 0))
        d_tgt = self.depth(pix.reshape(-1, H, W, 3), c2w.reshape(-1, 4, 4), Kn[None].repeat(NA * LF, 0))
        depth_init = {"index": index, "depth": d_init.to(torch.float16).cpu()}
        depth_target = {"index": index, "depth": d_tgt.reshape(NA, LF, LH, LW).to(torch.float16).cpu()}

        text = None
        if it.get("captions") and self.text is not None:
            e = self.text(list(it["captions"]), self.device)
            text = {"index": index, "hist": {"view1": e[0].to("cpu", torch.float16),
                                             "view2": e[1].to("cpu", torch.float16)}}
        return {"win": win, "ref": ref, "text": text, "depth_init": depth_init, "depth_target": depth_target}


# ---------------------------------------------------------------- cache files
def record_paths(root, index):
    """The cache files of window `index` (the layout anchor_attention/data.py reads)."""
    root, shard, name = Path(root), f"{index // 1000:04d}", f"{index:07d}"
    return {"win": root / "win" / shard / f"{name}.pt", "ref": root / "ref_frames" / shard / f"{name}.ref.pt",
            "text": root / "text" / shard / f"{name}.text.pt",
            "depth_init": root / "depth_init" / shard / f"{name}.depth.pt",
            "depth_target": root / "depth_target" / shard / f"{name}.depth.pt"}


def save_record(rec, root):
    for key, path in record_paths(root, rec["win"]["index"]).items():
        if rec[key] is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        torch.save(rec[key], tmp)
        os.replace(tmp, path)
