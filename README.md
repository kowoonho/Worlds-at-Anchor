<div align="center">

# Worlds at Anchor
### Consistent Multi-Agent World Generation with 3D Anchors

[![Project Page](https://img.shields.io/badge/Project-Page-0F9F8F)](https://kowoonho.github.io/Worlds-at-Anchor/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.09618-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.09618)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-FFD21E)](https://huggingface.co/woonhoko/worlds-at-anchor)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Dataset-FF9D00)](https://huggingface.co/datasets/woonhoko/worlds-at-anchor-dataset)

[Woonho Ko](https://github.com/kowoonho),
[Minjun Kim](https://github.com/greentiramisu),
[Hyun-kyu Ko](https://ko-lani.github.io/),
[Younghyun Kim](https://github.com/yhyun225),
[Woojeong Baek](https://github.com/bwj2800),
[Eunbyung Park](https://silverbottlep.github.io/)

Yonsei University

</div>

<p align="center">
  <img src="assets/teaser.jpg" alt="Worlds at Anchor teaser" width="100%">
</p>

Worlds at Anchor is a multi-agent video world model with *3D Anchor Attention*. Shared 3D anchors, refined onto scene surfaces during generation, connect the video tokens of different agents that see the same scene location. This keeps the generated videos of all agents consistent, even in regions that none of the initial frames show. See the [project page](https://kowoonho.github.io/Worlds-at-Anchor/) for results and the [paper](https://arxiv.org/abs/2612.09618) for details.

## News

- **2026.12** — Paper released on [arXiv](https://arxiv.org/abs/2612.09618).
- **2026.12** — Code, [model weights](https://huggingface.co/woonhoko/worlds-at-anchor) and [dataset](https://huggingface.co/datasets/woonhoko/worlds-at-anchor-dataset) released.

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/kowoonho/Worlds-at-Anchor.git
cd Worlds-at-Anchor

# 2. Create the environment
conda create -n worlds-at-anchor python=3.10 -y
conda activate worlds-at-anchor

# 3. Install the requirements
pip install -r requirements.txt

# 4. Install Wan2.2 and MapAnything
git clone https://github.com/Wan-Video/Wan2.2 && export WAN22_REPO=$PWD/Wan2.2
git clone https://github.com/facebookresearch/map-anything && pip install -e map-anything
```

## Checkpoints

| File | Content | Used by |
|---|---|---|
| `Wan2.2-TI2V-5B/` | Wan2.2 DiT, VAE, umt5-xxl | training, inference |
| `ours_step100000.pt` | [our trained weights](https://huggingface.co/woonhoko/worlds-at-anchor) (100k steps) | inference |
| `Qwen3-VL-8B-Instruct/` | captioning model | captioning |

```bash
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir checkpoints/Wan2.2-TI2V-5B
huggingface-cli download woonhoko/worlds-at-anchor ours_step100000.pt --local-dir checkpoints
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct --local-dir checkpoints/Qwen3-VL-8B-Instruct
```

All files go under `checkpoints/`.

## Datasets

| Split | Content | Used for |
|---|---|---|
| `training_samples/` | 59 scenes, 33,582 clips | training |
| `eval_samples/seen/` | 126 clips in training scenes | evaluation |
| `eval_samples/unseen/` | 134 clips in held-out scenes | evaluation |

The [dataset](https://huggingface.co/datasets/woonhoko/worlds-at-anchor-dataset) is stored as tar files: one per training scene and one per evaluation split.

```bash
# 1. Download (add --include "eval_samples/*" for the evaluation splits only)
huggingface-cli download woonhoko/worlds-at-anchor-dataset --repo-type dataset --local-dir data/mw_dataset

# 2. Extract
cd data/mw_dataset
for f in training_samples/*.tar eval_samples/*.tar; do tar -xf "$f" && rm "$f"; done
cd ../..
```

```
data/mw_dataset/
├── training_samples/
│   └── <scene>/<clip>/
│       ├── owner_agent*.mp4      # first agent's view (576x320, 25 fps)
│       ├── partner_agent*.mp4    # second agent's view
│       ├── camera_poses.jsonl    # per-frame camera poses of both agents
│       └── metadata.json         # frame count, camera intrinsics
└── eval_samples/
    ├── seen/<clip>/              # same files as above
    └── unseen/<clip>/
```

**Captions.** Generate the captions with Qwen3-VL before training or evaluation:

```bash
python src/scripts/caption.py --raw data/mw_dataset/training_samples --out data/captions/train
python src/scripts/caption.py --raw data/mw_dataset/eval_samples/seen --eval --out data/captions/eval_seen
python src/scripts/caption.py --raw data/mw_dataset/eval_samples/unseen --eval --out data/captions/eval_unseen
```

Use `--shards <num_gpus> --shard <k>` to run one process per GPU.

## Evaluation

```bash
python src/scripts/sample.py --config src/configs/eval.yaml
```

Given each agent's initial frame, the camera trajectories and captions, the model rolls out the videos chunk by chunk.
The generated videos are written to the output directory.

| Option | Description |
|---|---|
| `--ckpt` | checkpoint to evaluate |
| `--dataset-root` | evaluation clips (`eval_samples/seen` or `eval_samples/unseen`) |
| `--captions` | captions of those clips |
| `--out` | output directory |
| `--chunks` | number of 49-frame chunks to roll out (default 3) |
| `--steps`, `--guide` | sampling steps (default 50) and text guidance scale (default 5.0) |

Defaults are set in the `eval` block of `src/configs/eval.yaml`.

## Training

**Training.** The model is trained from the Wan2.2-TI2V-5B weights on raw clips.

```bash
torchrun --standalone --nproc_per_node <num_gpus> src/scripts/train.py --config src/configs/train.yaml
```

**Precomputing (optional).** Latents, depths and text embeddings can be written once and reused. Set
`precomputed: true` on the data source in `src/configs/train.yaml` to train from them.

```bash
torchrun --standalone --nproc_per_node <num_gpus> src/scripts/precompute.py --config src/configs/train.yaml \
    --raw data/mw_dataset/training_samples --captions data/captions/train \
    --out data/mw_dataset_precomputed
```

## Acknowledgements

We thank the authors of [Wan2.2](https://github.com/Wan-Video/Wan2.2),
[MapAnything](https://github.com/facebookresearch/map-anything) and [Solaris](https://solaris-wm.github.io/).

## Citation

```bibtex
@article{ko2026worlds,
  title={Worlds at Anchor: Consistent Multi-Agent World Generation with 3D Anchors},
  author={Ko, Woonho and Kim, Minjun and Ko, Hyun-kyu and Kim, Younghyun and Baek, Woojeong and Park, Eunbyung},
  journal={arXiv preprint arXiv:2612.09618},
  year={2026}
}
```
