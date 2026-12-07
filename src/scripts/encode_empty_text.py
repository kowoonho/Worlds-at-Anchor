#!/usr/bin/env python3
"""umt5-xxl context of the empty prompt (text dropout in training, the unconditional branch of CFG) -> paths.empty_text.

    python src/scripts/encode_empty_text.py --config src/configs/train.yaml
"""
import argparse
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchor_attention import wan  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="for paths.wan_ckpt and paths.empty_text")
    cfg = OmegaConf.load(ap.parse_args().config)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        ctx = wan.load_text_encoder(cfg.paths.wan_ckpt, dev)([""], dev)[0]
    out = Path(cfg.paths.empty_text)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prompt": "", "context": ctx.float().cpu()}, out)
    print(f"{tuple(ctx.shape)} -> {out}")


if __name__ == "__main__":
    main()
