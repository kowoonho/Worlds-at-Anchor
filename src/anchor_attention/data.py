"""Training / validation samples, from raw clips (anchor_attention/raw.py, the default) or from the precomputed window
caches that hold the same records.

Cache layout (one window = 97 samples of a two-agent clip; the target chunk is samples 48..96, the history 0..47):

    <root>/win/<shard>/<idx>.pt              lat_tgt [2, 48, 13, 20, 36] (owner, partner; each agent's 49 target frames
                                             encoded as one clip), cam2world [2, 97, 4, 4] (OpenCV, metres), K [3, 3]
                                             (pixels at 576 x 320), index, start, source, frames
    <root>/ref_frames/<shard>/<idx>.ref.pt   history: lat [4, 48, 1, 20, 36] (each frame encoded alone), role [4],
                                             frame [4], cam2world [4, 4, 4]; first: lat [2, ...], cam2world [2, 4, 4], frame
    <root>/text/<shard>/<idx>.text.pt        "hist": {"view1": owner caption, "view2": partner caption} (umt5 [n, 4096])
    <root>/depth_init/<shard>/<idx>.depth.pt   depth [2, 20, 36]: MapAnything metric depth of both initial frames
    <root>/depth_target/<shard>/<idx>.depth.pt  depth [2, 13, 20, 36]: the same on all 26 target views (depth-loss targets)

A sample orders the agents (owner, partner), swapped w.p. swap_p (validation: swapped on odd indices). World = agent1's
initial-frame camera; camera inputs are camera12 [R | t / cam_scale] per token. First-chunk case (w.p. first_chunk_p): no
history exists yet, so every reference frame is a copy of an initial frame: hist = (agent1 I_0, agent1 I_0, agent2 I_0,
agent2 I_0) and first_a = agent a's I_0.
"""
import os
import random
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, Dataset

from .constants import INIT_ROW, HW, LF, NA, NH, TARGET_FRAMES, TEXT_DIM, TEXT_LEN
from .anchor_sampling import chunk_anchors

ROLES = ("owner", "partner")
VIEW = {"owner": "view1", "partner": "view2"}


def pad_text(ctx, n=TEXT_LEN):
    out = torch.zeros(n, ctx.shape[-1], dtype=torch.bfloat16)
    k = min(n, ctx.shape[0])
    out[:k] = ctx[:k].to(torch.bfloat16)
    return out


def camera12(c2w):
    """c2w [..., 4, 4] (world-relative, translation already / cam_scale) -> [..., 12] = [R | t] row-major."""
    return c2w[..., :3, :].flatten(-2)


def list_windows(root):
    """[(win file, ref-frame file)] of every window with a ref-frame file, sorted by index. Caches written before the
    rename hold the reference frames in anchors/<shard>/<idx>.anchor.pt."""
    root = Path(root)
    out = []
    refs = sorted((root / "ref_frames").glob("[0-9]*/*.ref.pt")) or sorted((root / "anchors").glob("[0-9]*/*.anchor.pt"))
    for a in refs:
        c = root / "win" / a.parent.name / f"{a.name.split('.')[0]}.pt"
        if c.exists():
            out.append((c, a))
    return out


def _sidecar(cpath, sub, suffix):
    return cpath.parents[2] / sub / cpath.parent.name / f"{cpath.name[:-3]}.{suffix}.pt"


def drop_page_cache(*paths):
    """Each window is read once per epoch from a cache much larger than RAM; dropping it from the page cache keeps
    allocations off direct reclaim."""
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
        except FileNotFoundError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


class SampleBuilder:
    """The records of one window (cache files, or anchor_attention/raw.py RawEncoder) -> a training sample."""

    def __init__(self, empty_text, sampling_cfg=None, cam_scale=20.0):
        """empty_text: umt5("") context [n, 4096], used for missing captions."""
        self.sampling_cfg, self.cam_scale, self.empty = sampling_cfg, float(cam_scale), pad_text(empty_text)

    def __call__(self, win, ref, text, depth_init, depth_target, roles, first_chunk):
        """win / ref / text / depth_init / depth_target: the dicts of the cache files (text, depth_target may be None: empty
        prompt, no depth-loss targets); roles: the sample's agent order; first_chunk: the first-chunk case."""
        s, an = win, ref
        assert int(an["index"]) == int(s["index"]), (an["index"], s["index"])
        ri = [ROLES.index(r) for r in roles]                                        # sample agent -> stored row
        hi = an["history"]

        target = s["lat_tgt"][ri].clone()                                           # 2 48 13 20 36
        c2w = s["cam2world"].double()                                               # 2 97 4 4 (owner, partner)
        tgt_c2w = torch.stack([c2w[j, TARGET_FRAMES] for j in ri])                  # 2 13 4 4
        if first_chunk:                                                             # every reference frame = an initial frame
            init_lat, init_c2w = target[:, :, :1], tgt_c2w[:, 0]
            hist_agent = torch.tensor([0, 0, 1, 1])
            hist, hist_c2w = init_lat[hist_agent].clone(), init_c2w[hist_agent]
            hist_rank = torch.arange(NH)
            first, first_c2w = init_lat.clone(), init_c2w
        else:
            hist = hi["lat"].clone()                                                # 4 48 1 20 36
            first = an["first"]["lat"][ri].clone()                                  # 2 48 1 20 36
            hist_agent = torch.tensor([roles.index(r) for r in hi["role"]])
            key = sorted(range(NH), key=lambda k: (hi["frame"][k], ROLES.index(hi["role"][k])))
            hist_rank = torch.empty(NH, dtype=torch.long)
            hist_rank[torch.tensor(key)] = torch.arange(NH)                         # temporal rank by capture frame
            hist_c2w = hi["cam2world"].double()
            first_c2w = an["first"]["cam2world"].double()[ri]
        ref = torch.linalg.inv(tgt_c2w[0, 0])                                       # world = agent1 initial frame
        cams = torch.cat([tgt_c2w.reshape(-1, 4, 4), hist_c2w, first_c2w])         # 32 cameras, sequence order
        cams = ref @ cams
        cams[:, :3, 3] /= self.cam_scale
        cam = camera12(cams).float().repeat_interleave(HW, dim=0)                   # 5760 12

        ctx, has_text = [self.empty, self.empty], [False, False]
        try:
            for j, r in enumerate(roles):
                ctx[j], has_text[j] = pad_text(text["hist"][VIEW[r]]), True
        except (KeyError, TypeError):
            pass
        item = {"target": target, "hist": hist, "first": first, "hist_agent": hist_agent, "hist_rank": hist_rank,
                "cam": cam, "context": torch.stack(ctx), "has_text": torch.tensor(has_text),
                "meta": {"index": int(s["index"]), "clip": s["source"]["clip_dir"], "start": int(s["start"]),
                         "agents": roles, "first_chunk": first_chunk}}

        # anchor sampling + connections in the chunk world
        tc2w = (ref @ c2w[ri][:, TARGET_FRAMES]).reshape(-1, 4, 4).numpy()          # 26 4 4, agent-major
        K = s["K"].double().numpy()
        assert int(depth_init["index"]) == int(s["index"]), (depth_init["index"], s["index"])
        init_depth = depth_init["depth"].float().numpy()[ri]                            # 2 20 36, sample order
        init_c2w = (ref @ c2w[ri][:, INIT_ROW]).numpy()
        target_depth = None
        if depth_target is not None:
            assert int(depth_target["index"]) == int(s["index"]), (depth_target["index"], s["index"])
            target_depth = depth_target["depth"].float().numpy()[ri]                      # 2 13 20 36
            target_depth = target_depth.reshape(NA * LF, *target_depth.shape[-2:])           # agent-major camera order
        item["geo"], item["meta"]["anchors"] = chunk_anchors(tc2w, K, init_c2w, init_depth, self.sampling_cfg, target_depth)
        return item


class _Windows(Dataset):
    """Per-item draws shared by the cached and the raw datasets: the agent order (swapped w.p. swap_p; validation
    "alternate": on odd indices) and the first-chunk case (w.p. first_chunk_p)."""

    def __init__(self, swap_p=0.5, fixed_order=None, first_chunk_p=0.0):
        self.swap_p, self.fixed_order, self.first_chunk_p = float(swap_p), fixed_order, float(first_chunk_p)

    def _draw(self, i):
        swap = (i % 2 == 1) if self.fixed_order == "alternate" else random.random() < self.swap_p
        roles = ("partner", "owner") if swap else ("owner", "partner")
        return roles, self.first_chunk_p > 0 and random.random() < self.first_chunk_p


class WindowDataset(_Windows):
    """Precomputed caches -> samples."""

    def __init__(self, root, builder, depth_dir="depth_init", target_depth_dir="depth_target", files=None, **draw):
        """target_depth_dir None = no depth-loss targets (no log_depth_gt). Caches written before the rename hold the
        depths in depth_f0/ and depth_tgt/."""
        super().__init__(**draw)
        old = {"depth_init": "depth_f0", "depth_target": "depth_tgt"}
        depth_dir, target_depth_dir = (old[d] if d in old and not (Path(root) / d).exists()
                                       and (Path(root) / old[d]).exists() else d for d in (depth_dir, target_depth_dir))
        self.files = files if files is not None else list_windows(root)
        if not self.files:
            raise FileNotFoundError(f"no (win, ref_frames) pairs under {root}")
        self.builder, self.depth_dir, self.target_depth_dir = builder, depth_dir, target_depth_dir

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        cpath, apath = self.files[i]
        s = torch.load(cpath, map_location="cpu", weights_only=False, mmap=True)
        an = torch.load(apath, map_location="cpu", weights_only=False)
        roles, first_chunk = self._draw(i)
        tpath, dpath = _sidecar(cpath, "text", "text"), _sidecar(cpath, self.depth_dir, "depth")
        try:
            text = torch.load(tpath, map_location="cpu", weights_only=False)
        except FileNotFoundError:
            text = None
        depth_init = torch.load(dpath, map_location="cpu", weights_only=False)
        depth_target, extra = None, [dpath]
        if self.target_depth_dir:
            extra.append(_sidecar(cpath, self.target_depth_dir, "depth"))
            depth_target = torch.load(extra[-1], map_location="cpu", weights_only=False)
        item = self.builder(s, an, text, depth_init, depth_target, roles, first_chunk)
        del s                                                                       # unmap before advising
        drop_page_cache(cpath, apath, tpath, *extra)
        return item


class RawDataset(_Windows):
    """Raw clips -> pending samples: the decoded window (anchor_attention/raw.py) and its draws. `finish` encodes it
    on the GPU in the training process."""

    def __init__(self, root, step=1, split=None, captions=None, **draw):
        from .raw import RawWindows
        super().__init__(**draw)
        self.windows = RawWindows(root, step, split, captions)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        roles, first_chunk = self._draw(i)
        return {"raw": self.windows[i], "roles": roles, "first_chunk": first_chunk}


def finish(item, builder=None, encoder=None):
    """A dataset item -> a sample: cached items are samples already, raw ones are encoded here (RawEncoder)."""
    if "raw" not in item:
        return item
    return builder(**encoder(item["raw"]), roles=item["roles"], first_chunk=item["first_chunk"])


def keep(items):
    """DataLoader collate_fn: the items as a list (raw ones are finished in the training process, then `collate`)."""
    return items


def collate(items):
    out = {k: torch.stack([it[k] for it in items]) for k in ("target", "hist", "first", "hist_agent", "hist_rank",
                                                              "cam", "context", "has_text")}
    out["geo"] = [it["geo"] for it in items]
    out["meta"] = [it["meta"] for it in items]
    return out


def build_dataset(sources, builder, **draw):
    """sources: [{name, root, step, split, captions}] (raw clips, the default) or [{name, root, precomputed: true}]
    (caches written by src/scripts/precompute.py)
    -> (ConcatDataset over the sources, {name: dataset}). Training samples uniformly over all windows
    (= proportional to the source sizes)."""
    parts = {}
    for src in sources:
        if not src.get("precomputed"):
            parts[src["name"]] = RawDataset(src["root"], int(src.get("step", 1)), src.get("split"),
                                            src.get("captions"), **draw)
        else:
            parts[src["name"]] = WindowDataset(src["root"], builder, **draw)
    return ConcatDataset(list(parts.values())), parts


assert (NA * LF + NH + NA) * HW == 5760 and TEXT_DIM == 4096
