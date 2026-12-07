"""Access to the official Wan2.2 code (https://github.com/Wan-Video/Wan2.2), which is not vendored here.

Point WAN22_REPO at a clone of that repository (or put its root on PYTHONPATH). The model uses Wan's WanModel (DiT),
its sinusoidal time embedding and the Wan2.2 VAE unchanged.
"""
import os
import sys

import torch

_repo = os.environ.get("WAN22_REPO")
if _repo and _repo not in sys.path:
    sys.path.insert(0, _repo)

import wan.modules.attention as _wan_attention  # noqa: E402
import wan.modules.model as _wan_model  # noqa: E402
from wan.modules.model import WanModel, sinusoidal_embedding_1d  # noqa: E402,F401


def load_vae(vae_pth, device):
    from wan.modules.vae2_2 import Wan2_2_VAE
    return Wan2_2_VAE(vae_pth=str(vae_pth), device=device)


def load_text_encoder(wan_ckpt, device, dtype=torch.bfloat16):
    """umt5-xxl of the Wan2.2-TI2V-5B directory: encoder(texts, device) -> [n_i, 4096] per text (unpadded)."""
    from wan.modules.t5 import T5EncoderModel
    return T5EncoderModel(text_len=512, dtype=dtype, device=device,
                          checkpoint_path=os.path.join(wan_ckpt, "models_t5_umt5-xxl-enc-bf16.pth"),
                          tokenizer_path=os.path.join(wan_ckpt, "google/umt5-xxl"))


def sdpa_flash_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0., softmax_scale=None, q_scale=None,
                         causal=False, window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16, version=None):
    """Drop-in for wan.modules.attention.flash_attention ([B, L, N, C] in / out) on torch SDPA."""
    out_dtype = q.dtype
    q, k, v = (t.to(dtype).transpose(1, 2) for t in (q, k, v))
    if q_scale is not None:
        q = q * q_scale
    mask = None
    if k_lens is not None:
        mask = (torch.arange(k.shape[2], device=k.device)[None] < k_lens.to(k.device)[:, None])[:, None, None]
    o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=causal,
                                                         scale=softmax_scale)
    if q_lens is not None:
        o = o * (torch.arange(q.shape[2], device=q.device)[None] < q_lens.to(q.device)[:, None])[:, None, :, None]
    return o.transpose(1, 2).to(out_dtype)


def use_sdpa(dtype=None):
    """Route Wan's text cross-attention through torch SDPA instead of flash-attn (GPUs / installs without flash-attn).
    dtype: compute dtype of the attention (default bf16, as flash-attn)."""
    fn = sdpa_flash_attention
    if dtype is not None:
        def fn(*a, **kw):
            kw["dtype"] = dtype
            return sdpa_flash_attention(*a, **kw)
    _wan_attention.flash_attention = fn
    _wan_model.flash_attention = fn


def has_flash_attn():
    return bool(getattr(_wan_attention, "FLASH_ATTN_2_AVAILABLE", False)
                or getattr(_wan_attention, "FLASH_ATTN_3_AVAILABLE", False))
