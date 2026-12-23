# Harmonic Reasoning for Reactive VLA Policies

An open-source PyTorch implementation of **GEN-0–inspired Harmonic Reasoning** built on top of Physical Intelligence's [openpi](https://github.com/Physical-Intelligence/openpi) ($\pi_0$ / $\pi_{0.5}$). It trains flow-based Vision-Language-Action (VLA) policies to **think and act simultaneously** across asynchronous, continuous-time streams of sensing and acting tokens—achieving reactive closed-loop control while preserving long-horizon coherence on a single unified model.

> **Disclaimer:** This is an independent open-source implementation inspired by the *Harmonic Reasoning* concept described in Generalist AI's [GEN-0 blog post](https://generalistai.com/blog/gen-0) (November 2025), realized on top of [openpi](https://github.com/Physical-Intelligence/openpi) ($\pi_0$ / $\pi_{0.5}$). It is not affiliated with, endorsed by, or an official release from Generalist AI or Physical Intelligence.

## Why Harmonic Reasoning? ("Physics Doesn't Stop")

As highlighted in [Generalist AI's GEN-0 announcement](https://generalistai.com/blog/gen-0):

> *"Although for language chatbots it is straightforward to spend more time thinking before responding, the same is not as simple for physical systems acting in the real world – physics doesn't stop. To address this problem, Harmonic Reasoning involves a fundamentally new approach to training models, and creates a 'harmonic' interplay between asynchronous, continuous-time streams of sensing and acting tokens. This allows us to scale to very large model sizes without depending on System1-System2 architectures or inference-time guidance."*

Standard action-chunking VLAs face a core dilemma: executing a long open-loop chunk ignores new sensory observations, while replanning frequently breaks the trajectory into independently sampled chunks that can oscillate between modes. Existing workarounds either split intelligence across separate fast/slow models (System 1–System 2) or rely on inference-time guidance solvers to stitch chunks together.

| Paradigm | How Sensing & Acting Interact | Model Architecture | Key Trade-off |
| --- | --- | --- | --- |
| **Standard Action Chunking** ($\pi_0$, $\pi_{0.5}$) | Stop → encode observation → run full multi-step denoising → execute chunk open-loop | Single unified VLA | Blind to disturbances during execution, or mode-switching jitter under frequent replanning |
| **System 1 – System 2** (e.g., Helix) | Decoupled slow semantic planner feeding a separate fast visuomotor policy | Two distinct models | Requires designing, training, and scaling two separate architectures |
| **Inference-Time Guidance** (e.g., RTC) | Standard uniform noise training + inference-time inpainting/guidance across chunk boundaries | Single VLA + guidance solver | Adds inference-time guidance overhead and train/test mismatch |
| **Harmonic Reasoning (This Repo)** | **Training-time staircase schedule + rolling single-step denoising + asynchronous sensing/VLM/DiT/execution streams** | **Single unified VLA (architecture & weights unchanged)** | Requires staircase flow fine-tuning/training (supported out of the box) |

## Architecture Overview

![Harmonic Reasoning Architecture](docs/images/harmonic_reasoning_architecture.svg)

This repository realizes Harmonic Reasoning on flow-matching VLAs without changing the underlying $\pi_0$ / $\pi_{0.5}$ network architecture:

1. **Training-Time Harmonic Schedule (Staircase Flow Matching).** The $H$-step action horizon is partitioned into $K$ blocks of $S$ actions ($H = K \cdot S$). Rather than noising the entire chunk to a single scalar flow time $\tau$, block $k$ is noised to the deterministic staircase time $\tau_k = (k + 1) / K$. Near-future tokens are nearly clean while far-future tokens start as pure noise, so every training pass supervises all $K$ denoising stages simultaneously (`PI0Pytorch.harmonic_time`, per-token adaRMS conditioning in `modeling_gemma.py`, plus an optional `harmonic_block_causal_mask`).
2. **Continuous Rolling Denoising (Think and Act Simultaneously).** At inference, the policy maintains a rolling action buffer $x = [B_0, \dots, B_{K-1}]$. Each update conditions on the latest observation and applies a **single** Euler step $x \leftarrow x - v(x, \tau, o)/K$ across the whole horizon: $B_0$ arrives at $\tau = 0$ and is immediately emitted for execution, the remaining blocks shift left by one stage, and fresh Gaussian noise enters at the tail. Every executed block is progressively refined across $K$ consecutive observations, keeping near-term actions crisp and far-term plans continuously adaptable.
3. **Asynchronous Continuous-Time Streams (No System 1–2 Split, No Guidance).** `openpi.harmonic.streaming.HarmonicStreamRunner` decouples sensing, parallel VLM reasoning ($M$ worker processes streaming prefix KV caches via CUDA IPC into a capture-time-monotone *latest-ready* cache), single-step DiT rolling updates, and continuous motor execution into four concurrent streams on the **same unified model checkpoint**—colocatable on a single GPU (`release_dit_vlm=True`).

## Installation

Harmonic Reasoning runs on PyTorch with an NVIDIA GPU (multi-worker asynchronous streaming can share a single RTX 4090 / A100 / H100 GPU or span multiple GPUs).

```bash
git clone --recurse-submodules https://github.com/houlong-xiong/Harmonic-Reasoning.git
cd Harmonic-Reasoning
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .

# PyTorch support: apply the transformers patch (required for per-token adaRMS conditioning).
cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
```

See the [original openpi README](docs/openpi.md) for system requirements, Docker setup, and notes on patching `transformers`.

## Quick Start

Harmonic Reasoning is enabled in `Pi0Config` via `harmonic_enabled=True` and `harmonic_num_blocks` ($K$). Full technical details live in **[docs/harmonic_reasoning.md](docs/harmonic_reasoning.md)**.

### 1. Train with Staircase Flow Matching

Ready-made $\pi_{0.5}$ training configs use $H = 50$, $K = 5$, $S = 10$:

| Config | Robot / Dataset Format |
| --- | --- |
| `pi05_harmonic_aloha` | RoboTwin 2.0 / ALOHA-format LeRobot datasets |
| `pi05_harmonic_acone` | Acone / ARX X5 bimanual robot (`acone_policy.py`) |
| `pi05_harmonic_franka` | Dual-arm Franka Research 3, end-effector actions (`franka_policy.py`) |
| `debug_pi05_harmonic` | Tiny dummy config for local smoke tests |

```bash
# Convert the pi0.5 base checkpoint to PyTorch, then set `pytorch_weight_path` in the config.
uv run examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir /path/to/pi05_base --config_name pi05_harmonic_aloha --output_path /path/to/pi05_base_pytorch
uv run scripts/compute_norm_stats.py --config-name pi05_harmonic_aloha
uv run torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py pi05_harmonic_aloha --exp_name my_harmonic_run
```

### 2. Serve Synchronous Rolling Inference

Checkpoints trained with `harmonic_enabled=True` are automatically wrapped in `HarmonicPolicy` by `scripts/serve_policy.py`: each request runs one VLM pass and one Euler update, returning the next clean block of $S$ actions.

```bash
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_harmonic_aloha \
    --policy.dir=/path/to/checkpoint
```

### 3. Run Asynchronous Continuous-Time Streaming

`openpi.harmonic.streaming.HarmonicStreamRunner` drives any `openpi_client` environment with $M$ concurrent VLM workers and a dedicated rolling DiT stream. See [`examples/harmonic_acone_ros2/`](examples/harmonic_acone_ros2/) for a complete real-robot ROS2 deployment on the ARX X5:

```bash
python -m examples.harmonic_acone_ros2.main \
    --checkpoint-dir /path/to/checkpoint \
    --prompt "stack bowls" \
    --mode stream \
    --vlm-devices cuda:0 cuda:0 \
    --dit-device cuda:0
```

### 4. Run CPU Unit Tests

```bash
pytest src/openpi/harmonic
```

Runs the full Harmonic Reasoning test suite on CPU with a tiny deterministic model (verifying staircase times, per-token adaRMS parity, staircase training, single-step Euler updates, optional block-causal masks, `HarmonicBuffer`, `HarmonicPolicy`, and multi-worker `HarmonicStreamRunner`).

## Changes Relative to Upstream openpi

This repository is based on [openpi](https://github.com/Physical-Intelligence/openpi) (Apache-2.0) at commit `215abfb`. Non-harmonic training and inference paths produce bit-identical outputs to upstream `openpi`.

### Modified Files

| File | Change |
| --- | --- |
| `src/openpi/models/pi0_config.py` | `harmonic_enabled`, `harmonic_num_blocks`, `harmonic_block_causal_mask`, `harmonic_block_size`; JAX backend explicitly rejects harmonic configs |
| `src/openpi/models_pytorch/pi0_pytorch.py` | `PrefixCache`, `harmonic_time`, per-position time embeddings, optional block-causal action attention mask, `embed_observation`, `harmonic_denoise_step` |
| `src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py` | Per-token adaRMS conditioning support (`[batch, seq, cond_dim]`) |
| `src/openpi/policies/policy.py` | `harmonic_*` helpers on `Policy`; `PolicyRecorder.reset` forwards resets |
| `src/openpi/serving/websocket_policy_server.py` | Resets stateful policies on each new client connection |
| `src/openpi/training/config.py` | Acone and Franka data configs, `pi05_harmonic_*` and `debug_pi05_harmonic` training configs |
| `scripts/serve_policy.py` | Auto-wraps Harmonic Reasoning checkpoints in `HarmonicPolicy` (`--harmonic-warmup`, `--harmonic-hold`) |
| `README.md` | Project documentation; original upstream README preserved in [docs/openpi.md](docs/openpi.md) |

### Added Files

- `src/openpi/harmonic/` — `HarmonicBuffer`, `HarmonicPolicy` (`rolling.py`), `HarmonicStreamRunner` (`streaming.py`), and CPU tests (`harmonic_test.py`)
- `src/openpi/policies/acone_policy.py`, `src/openpi/policies/franka_policy.py` — bimanual robot transforms and reset-pose warm-up helpers
- `examples/harmonic_acone_ros2/` — real-robot ROS2 deployment supporting both asynchronous streaming (`--mode stream`) and synchronous rolling (`--mode sync`)
- `docs/harmonic_reasoning.md`, `docs/images/harmonic_reasoning_architecture.svg`, `docs/openpi.md` — full technical documentation and architecture diagram

## Acknowledgements & References

- **Concept Inspiration — GEN-0 Harmonic Reasoning:** Inspired by [Generalist AI's GEN-0 blog post](https://generalistai.com/blog/gen-0) (*GEN-0 / Embodied Foundation Models That Scale with Physical Interaction*, November 2025).
- **Base Framework & Models — openpi ($\pi_0$ / $\pi_{0.5}$):** Built on [openpi](https://github.com/Physical-Intelligence/openpi) by [Physical Intelligence](https://www.physicalintelligence.company/).

```bibtex
@misc{generalist2025gen0,
  title        = {{GEN-0}: Embodied Foundation Models That Scale with Physical Interaction},
  author       = {{Generalist Team}},
  howpublished = {\url{https://generalistai.com/blog/gen-0}},
  month        = nov,
  year         = {2025}
}

@article{intelligence2025pi05,
  title   = {{$\pi_{0.5}$}: a Vision-Language-Action Model with Open-World Generalization},
  author  = {Intelligence, Physical and Black, Kevin and Brown, Noah and Darpinian, James and Dhabalia, Karan and
             Driess, Danny and Esmail, Adnan and Equi, Michael and Finn, Chelsea and Fusai, Niccolo and others},
  journal = {arXiv preprint arXiv:2504.16054},
  year    = {2025}
}
```

## License

Apache License 2.0, the same as `openpi`; see [LICENSE](LICENSE). Gemma model components remain subject to the terms in [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt).
