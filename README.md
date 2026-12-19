<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/logo-inverse.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/logo.svg" />
    <img src="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/logo.svg" width="104" height="104" alt="CleanJepa logo" />
  </picture>
</p>

<h1 align="center">CleanJepa</h1>

<p align="center">
  <strong>Readable, modular PyTorch framework for general representation JEPAs and latent world models.</strong>
</p>

<p align="center">
  <a href="https://github.com/HappyFox001/CleanJepa/actions/workflows/ci.yml"><img src="https://github.com/HappyFox001/CleanJepa/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://pypi.org/project/cleanjepa/"><img src="https://img.shields.io/pypi/v/cleanjepa" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/pytorch-2.1%2B-ee4c2c" alt="PyTorch 2.1+" />
  <a href="https://github.com/HappyFox001/CleanJepa/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#methods">Methods</a> ·
  <a href="#use-it-as-a-library">Library</a> ·
  <a href="https://github.com/HappyFox001/CleanJepa/blob/main/ROADMAP.md">Roadmap</a> ·
  <a href="https://github.com/HappyFox001/CleanJepa/blob/main/CONTRIBUTING.md">Contributing</a>
</p>

---

CleanJepa builds **image, video, and multimodal JEPAs** alongside **action-conditioned latent world models**:

- **Clean PyTorch core.** Readable models, maskers, optimizers (`Muon`, WSD), regularizers, planners, probes, and retrieval — zero black-box wrappers.
- **Orthogonal & composable.** Mix encoders, maskers, predictors, objectives, and optimizers via registries and flat YAML presets (`configs/`).
- **Explicit loops.** Every recipe in `recipes/` reads top to bottom — no hidden `Trainer` classes.
- **Official weights & scale.** One-line `from_pretrained` (including Meta I-JEPA, V-JEPA, V-JEPA 2, and V-JEPA 2-AC), `torch.compile`, BF16/FP8, activation checkpointing, DDP/FSDP2, and optional Triton kernels (`SIGReg`, `RDMReg`, 3D RoPE).

## Quick start

<p align="center">
  <img src="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/demo.avif" width="100%" alt="Microduck kicking a ball on ice, PushT, and OGBench Cube" />
</p>

Train the Microduck ice sidecar (needs [uv](https://docs.astral.sh/uv/) and one CUDA GPU):

```bash
# 1. Get CleanJepa
git clone https://github.com/HappyFox001/CleanJepa.git && cd CleanJepa

# 2. Install the Microduck simulator (MuJoCo Warp) and CleanJepa into its environment
git clone https://github.com/pollen-robotics/microduck_rl.git ../microduck_rl && uv sync --project ../microduck_rl \
    && uv pip install --python ../microduck_rl/.venv/bin/python -e . --no-deps

# 3. Train the JEPA sidecar on flat ground, then the ice-soccer adapter on ice
../microduck_rl/.venv/bin/python examples/microduck_ice/microduck_ice_jepa.py train-jepa --microduck-rl ../microduck_rl \
    && ../microduck_rl/.venv/bin/python examples/microduck_ice/microduck_ice_soccer.py train-soccer --microduck-rl ../microduck_rl
```

## Methods

Everything composes from the same orthogonal registries (`encoders`, `masking`, `predictors`, `objectives`, `planners`) across four compact families:

**Representation JEPAs & Evaluation**

| Track | Methods | Entrypoint & Presets |
|---|---|---|
| **Image** | [I-JEPA](https://arxiv.org/abs/2301.08243) · [LeJEPA](https://arxiv.org/abs/2511.08544) (`SIGReg`) · [Rectified LpJEPA](https://arxiv.org/abs/2602.01456) (`RDMReg`) · [VICReg](https://arxiv.org/abs/2105.04906) · [VISReg](https://arxiv.org/abs/2606.02572) · [SVReg](https://arxiv.org/abs/2611.35007) | `pretrain_image.py` (`ijepa_vit_b`, `lejepa_muon_wsd`, `rdmreg_vit_s`, `visreg_vit_s`, `svreg_vit_s`) |
| **Video** | [V-JEPA](https://arxiv.org/abs/2404.08471) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) (3D RoPE) | `pretrain_video.py` (`vjepa_vit_l`, `vjepa_vit_s_wsd`) |
| **Multimodal** | VL-JEPA (Image-Text & Video-Text) · [X-JEPA](https://aclanthology.org/2026.aacl-long.232/) alignment | `pretrain_multimodal.py` (`vljepa_base`, `vljepa_video`) |
| **Evaluation** | Linear, kNN, Attentive, Dense probes · Retrieval / Zero-shot · Latent Health | `eval_probe.py` · `eval_retrieval.py` · `eval_health.py` |

**Action-Conditioned World Models & Planning**

| Track | Methods | Entrypoint & Presets |
|---|---|---|
| **Latent Dynamics** | [LeWM](https://arxiv.org/abs/2603.19312) · [LpWM](https://arxiv.org/abs/2608.22764) · VICReg WM · [DINO-WM](https://arxiv.org/abs/2411.04983) · [Frozen Eyes](https://arxiv.org/abs/2612.06637) · Token WM · [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) | `train_wm.py` (`wm_lewm`, `wm_lpwm`, `wm_dinowm`, `wm_frozen_eyes`) · `train_vjepa2_ac.py` |
| **Hierarchical & Policy** | [SAGE](https://arxiv.org/abs/2607.17973) · [H-JEPA](https://arxiv.org/abs/2610.06805) · [LeWAM](https://arxiv.org/abs/2610.12818) · [PlayWM](https://github.com/halcdev/playwm) · [INTACT](https://arxiv.org/abs/2607.26056) | `train_sage.py` · `train_hjepa.py` (`hjepa_l2`) · `train_lewam.py` · `train_wm.py --preset playwm\|intact` |
| **Disentanglement & Bridges** | [SADL](https://arxiv.org/abs/2611.21596) · [DSReg](https://arxiv.org/abs/2610.09457) · [SplitJEPA](https://arxiv.org/abs/2610.12349) | `train_wm.py` (`--sadl-weight`, `--dsreg`, `wm_splitjepa`) · `eval_latents.py` |
| **Planners & Benchmarks** | CEM · SAGE (Grid9) · MPPI · Gradient · Direct · LeWAM · PlayWM · Hierarchical (Toy, Grid9, `swm`) | `eval_plan.py` · `bench_speed.py` |

## Use it as a library

```bash
pip install cleanjepa
```

```python
import torch
from cleanjepa import (
    EMAEncoder,
    MaskedPredictor,
    MultiBlock2DMasker,
    ViTEncoder,
    apply_activation_checkpointing,
    build_optimizer,
)

enc = ViTEncoder(
    img_size=64, patch_size=8, embed_dim=192, depth=6, heads=3,
    use_cls_token=False, pos_embed_type="sincos", norm_eps=1e-6,
)
apply_activation_checkpointing(enc)
ema = EMAEncoder(enc)
pred = MaskedPredictor(
    enc.num_patches, enc_dim=192, pred_dim=192, depth=2, heads=3,
    pos_embed_type="sincos", independent_targets=True,
)
masker = MultiBlock2DMasker(grid_size=enc.grid_size, num_targets=4)
opt = build_optimizer([enc, pred], {"optimizer": "muon", "lr": 1e-3})

images = torch.randn(4, 3, 64, 64)
ctx_idx, tgt_blocks = masker(images.size(0), return_blocks=True)
preds = pred(enc(images, mask_indices=ctx_idx, return_tokens="patches"), ctx_idx, tgt_blocks)
with torch.no_grad():
    targets = ema(images, return_tokens="patches")
loss = sum(
    (p - targets.gather(1, b.unsqueeze(-1).expand(-1, -1, 192))).abs().mean()
    for p, b in zip(preds, tgt_blocks)
)
loss.backward()
opt.step()

# Load exported CleanJepa bundles or official Meta I-JEPA / V-JEPA / V-JEPA 2 weights:
# from cleanjepa import from_pretrained
# enc = from_pretrained("vjepa2-vitl16")  # or "ijepa-vith14-in1k", "vjepa-vitl16"
```

## Layout

```text
cleanjepa/   models, masking, optim, regularizers, systems, planners, data, hub, probes, retrieval
configs/     YAML presets for Image, Video, Multimodal, and World-Model JEPA
recipes/     Explicit training, probing, retrieval, world-model, planning, and benchmark scripts
examples/    One folder per showcase built with CleanJepa (e.g. microduck_ice/: Microduck slippery-ice JEPA)
tests/       Fast CPU tests, one file per area
```

## Learn more

- [ROADMAP.md](https://github.com/HappyFox001/CleanJepa/blob/main/ROADMAP.md) · [CONTRIBUTING.md](https://github.com/HappyFox001/CleanJepa/blob/main/CONTRIBUTING.md) · [MIT License](https://github.com/HappyFox001/CleanJepa/blob/main/LICENSE)

```bibtex
@software{cleanjepa,
  title  = {CleanJepa: Readable JEPAs and Latent World Models in PyTorch},
  author = {{CleanJepa contributors}},
  url    = {https://github.com/HappyFox001/CleanJepa},
  year   = {2026}
}
```

## Friendly Links

- [LINUX DO](https://linux.do/)
