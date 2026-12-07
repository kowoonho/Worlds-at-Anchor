"""Metric depth of the initial frames with MapAnything (https://github.com/facebookresearch/map-anything), given the
cameras: one call over all views, metric poses and intrinsics as network inputs, MapAnything's invalid mask on, edge
mask off; depth_z is resampled (nearest) from MapAnything's processed grid onto the 20 x 36 latent grid through the two
pinhole intrinsics (its preprocessing crops; cells whose rays fall outside the processed image come back invalid = 0).
This is how the training caches' depth_init / depth_target were made, and the rollout uses it on the generated frames."""
import numpy as np
import torch
import torch.nn.functional as F

from .constants import DEPTH_CELL, H, W


def _rescale_k(K, src_hw, dst_hw):
    out = K.clone().float()
    sx, sy = dst_hw[1] / src_hw[1], dst_hw[0] / src_hw[0]
    out[..., 0, 0] *= sx; out[..., 0, 2] *= sx
    out[..., 1, 1] *= sy; out[..., 1, 2] *= sy
    return out


def regrid_pinhole(maps, src_K, dst_K, dst_hw):
    """[V, h, w] maps on the src pinhole grid -> [V, H', W'] on the dst grid (nearest), and the inside mask."""
    V, sh, sw = maps.shape
    th, tw = dst_hw
    dev, dt = maps.device, maps.dtype
    src_K, dst_K = src_K.to(dev, dt), dst_K.to(dev, dt)
    v, u = torch.meshgrid(torch.arange(th, device=dev, dtype=dt) + 0.5, torch.arange(tw, device=dev, dtype=dt) + 0.5,
                          indexing="ij")
    k = lambda K, i, j: K[:, i, j].view(V, 1, 1)
    us = (u - k(dst_K, 0, 2)) / k(dst_K, 0, 0) * k(src_K, 0, 0) + k(src_K, 0, 2)
    vs = (v - k(dst_K, 1, 2)) / k(dst_K, 1, 1) * k(src_K, 1, 1) + k(src_K, 1, 2)
    inside = (us >= 0) & (us <= sw) & (vs >= 0) & (vs <= sh)
    grid = torch.stack([us / sw * 2.0 - 1.0, vs / sh * 2.0 - 1.0], dim=-1)
    out = F.grid_sample(maps.unsqueeze(1).float(), grid.float(), mode="nearest", padding_mode="zeros",
                        align_corners=False).squeeze(1)
    return out.to(dt), inside


class MapAnythingDepth:
    def __init__(self, device, model_name="facebook/map-anything", latent_hw=(H // DEPTH_CELL, W // DEPTH_CELL)):
        self.device, self.model_name, self.latent_hw = torch.device(device), model_name, latent_hw
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from mapanything.models import MapAnything
            self._model = MapAnything.from_pretrained(self.model_name).to(self.device).eval()
        return self._model

    def release(self):
        self._model = None

    @torch.no_grad()
    def __call__(self, images, cam2world, K):
        """images [V, H, W, 3] uint8, cam2world [V, 4, 4], K [V, 3, 3] (pixels at the image size) -> depth [V, 20, 36]
        (camera z in metres, 0 = invalid)."""
        from mapanything.utils.image import preprocess_inputs
        images = np.asarray(images)
        ih, iw = images.shape[1:3]
        views = [{"img": np.asarray(im), "intrinsics": np.asarray(K[i], np.float32),
                  "camera_poses": np.asarray(cam2world[i], np.float32), "is_metric_scale": torch.tensor([True])}
                 for i, im in enumerate(images)]
        pred = self.model.infer(preprocess_inputs(views), memory_efficient_inference=True, use_amp=True,
                                amp_dtype="bf16", apply_mask=True, mask_edges=False)
        depth = torch.stack([p["depth_z"][0, :, :, 0].to(self.device, torch.float32) for p in pred])
        src_K = torch.stack([p["intrinsics"][0].to(self.device, torch.float32) for p in pred])
        dst_K = _rescale_k(torch.as_tensor(np.asarray(K), dtype=torch.float32, device=self.device), (ih, iw),
                           self.latent_hw)
        d, inside = regrid_pinhole(depth, src_K, dst_K, self.latent_hw)
        valid = inside & torch.isfinite(d) & (d > 0)
        if pred[0].get("mask") is not None:
            mask = torch.stack([p["mask"][0, :, :, 0].to(self.device, torch.float32) for p in pred])
            valid = valid & (regrid_pinhole(mask, src_K, dst_K, self.latent_hw)[0] > 0.5)
        return d * valid.float()
