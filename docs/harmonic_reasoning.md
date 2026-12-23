# Harmonic Reasoning: Method, Training, and Asynchronous Streaming

This repository implements **GEN-0–inspired Harmonic Reasoning** on top of the PyTorch $\pi_0$ / $\pi_{0.5}$ flow-matching VLA models in [openpi](https://github.com/Physical-Intelligence/openpi). Rather than splitting control into separate System 1–System 2 models or relying on inference-time guidance, Harmonic Reasoning modifies the training timestep layout and inference schedule so a single unified VLA model continuously senses, reasons, and acts in parallel. The model architecture and parameter count remain unchanged.

![Harmonic Reasoning Architecture](images/harmonic_reasoning_architecture.svg)

## Method in Brief

Given an $H$-step action horizon partitioned into $K$ blocks of $S$ actions ($H = K \cdot S$), block $k \in \{0, \dots, K-1\}$ is assigned the staircase flow time:

$$\tau_k = \frac{k + 1}{K}$$

Block $0$ (closest to execution) sits near the clean data manifold ($\tau_0 = 1/K$), while block $K - 1$ (furthest in the future) is pure Gaussian noise ($\tau_{K-1} = 1$).

- **Staircase Flow Training (`harmonic_time`).** Every training action chunk is noised with this per-block staircase schedule instead of a single uniform scalar $\tau$. Each forward pass simultaneously supervises all $K$ denoising stages used during rolling deployment, matching training and inference distributions exactly.
- **Rolling Denoising (`HarmonicBuffer`, `HarmonicPolicy`).** At inference, the policy maintains a rolling action buffer $x = [B_0, \dots, B_{K-1}]$. Each update embeds the latest observation $o_t$ and runs a **single** Euler step of size $1/K$:
  $$\tilde{x} = x - \frac{1}{K}\, v(x, \tau, o_t), \qquad x \leftarrow [\tilde{B}_1, \dots, \tilde{B}_{K-1}, \varepsilon]$$
  The clean front block $\tilde{B}_0$ ($\tau = 0$) is emitted immediately for execution, the remaining blocks shift left by one stage, and fresh noise $\varepsilon \sim \mathcal{N}(0, I)$ enters at the tail. Every executed action block is progressively refined across $K$ consecutive observations.
- **Reset-Pose Warm-Up.** At episode start, block $k$ is seeded around the current reset pose $s_0$ at its exact staircase noise level, $B_k = (1 - \tau_k)\,s_0 + \tau_k\,\varepsilon$, followed by $K - 1$ warm-up updates on the first observation before the first clean block is emitted (pure-noise warm-up is also supported via `warmup="noise"`).
- **Asynchronous Continuous-Time Streaming (`HarmonicStreamRunner`).** Sensing, parallel VLM encoding ($M$ worker processes), single-step DiT rolling updates, and motor execution run as four decoupled streams on one unified checkpoint:
  - A sensing thread samples one observation every $S$ camera frames (`camera_fps / S`).
  - A pool of $M$ VLM worker processes encodes observations concurrently and transfers prefix KV caches via CUDA IPC into a **latest-ready cache** that only moves forward in capture time (late completions never regress conditioning).
  - The DiT rolling stream consumes the freshest available KV cache, performs one Euler update, and pushes the clean $S$-step block to an action queue whenever at most `lead_steps` actions remain.
  - A motor execution thread applies actions smoothly at `control_hz` without pausing for VLM encoding.

## Installation

Install `openpi` with PyTorch support as described in the [main README](../README.md). Harmonic Reasoning updates `src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py` so adaRMS conditioning accepts per-token `[batch, seq, cond_dim]` inputs. Make sure the patched files are copied into your environment's `transformers` package:

```bash
cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
```

Harmonic Reasoning is implemented for the PyTorch backend only; the JAX backend explicitly rejects `harmonic_enabled=True`.

## Training

Harmonic Reasoning is configured via three fields on `Pi0Config`:

| Field | Meaning |
| --- | --- |
| `harmonic_enabled` | Enable staircase flow training and Harmonic rolling inference. |
| `harmonic_num_blocks` | Number of blocks $K$ ($\ge 2$). `action_horizon` must be divisible by $K$; $S = \text{action\_horizon} / K$. |
| `harmonic_block_causal_mask` | Optional (default `False`). Restricts action self-attention so block $k$ attends only to blocks $0 \dots k$. |

Ready-made $\pi_{0.5}$ configs in `src/openpi/training/config.py` (all using $H = 50$, $K = 5$, $S = 10$):

| Config | Data Format | Default Batch Size |
| --- | --- | --- |
| `pi05_harmonic_aloha` | RoboTwin 2.0 / ALOHA-format LeRobot dataset | 32 (30k steps) |
| `pi05_harmonic_acone` | Acone / ARX X5 bimanual robot (`acone_policy.py`) | 128 |
| `pi05_harmonic_franka` | Dual-arm Franka Research 3, end-effector actions (`franka_policy.py`) | 256 |
| `debug_pi05_harmonic` | Dummy tiny model + fake data for quick CPU/GPU smoke checks | 2 (10 steps) |

Adjust `num_train_steps` and the cosine learning-rate schedule to match your dataset size (e.g., ~20 epochs for real-robot datasets).

```bash
# 1. Convert the pi0.5 base checkpoint to PyTorch and point `pytorch_weight_path` to it.
uv run examples/convert_jax_model_to_pytorch.py \
    --checkpoint_dir /path/to/pi05_base --config_name pi05_harmonic_aloha --output_path /path/to/pi05_base_pytorch

# 2. Compute dataset normalization statistics.
uv run scripts/compute_norm_stats.py --config-name pi05_harmonic_aloha

# 3. Train (single node, multi-GPU).
uv run torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py pi05_harmonic_aloha --exp_name my_harmonic_run
```

## Synchronous Rolling Inference

`openpi.harmonic.rolling.HarmonicPolicy` wraps a trained `Policy` and manages the rolling buffer. Each `infer` call returns the next clean block of **$S$** actions. `scripts/serve_policy.py` detects `harmonic_enabled=True` automatically:

```bash
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_harmonic_aloha \
    --policy.dir=/path/to/checkpoint
```

Clients execute all $S$ returned actions before requesting the next block (e.g., using `ActionChunkBroker(policy, action_horizon=S)`). The server advertises $K$ and $S$ under `metadata["harmonic"]`. Each new WebSocket connection automatically resets the rolling buffer; to start a new episode on an existing connection, pass `"harmonic_reset": True` in the observation dict.

For reset-pose warm-up, `--harmonic-hold state` (default) tiles `obs["state"]` (suitable for ALOHA / RoboTwin). Use `--harmonic-hold acone` or `--harmonic-hold franka` for those robots, or `--harmonic-warmup noise` to seed from pure noise.

## Asynchronous Continuous-Time Streaming

`openpi.harmonic.streaming.HarmonicStreamRunner` drives an `openpi_client.runtime.environment.Environment` directly:

```python
from openpi.harmonic import streaming
from openpi.policies import acone_policy

spec = streaming.PolicySpec("pi05_harmonic_acone", "/path/to/checkpoint", default_prompt="stack bowls")
config = streaming.HarmonicStreamConfig(
    vlm_devices=("cuda:0", "cuda:0"),  # M = 2 VLM workers colocated with the DiT
    dit_device="cuda:0",
    camera_fps=30.0,
    control_hz=30.0,
)

if __name__ == "__main__":  # VLM workers use the "spawn" start method
    with streaming.HarmonicStreamRunner(spec, config, hold_actions_fn=acone_policy.harmonic_hold_actions) as runner:
        stats = runner.run_episode(env, max_steps=1000)
```

Key operational notes:

- **Single- or Multi-GPU Workers:** Each VLM worker runs in a spawned process with its own policy instance. Workers may share the DiT's GPU or live on separate GPUs; prefix KV caches are transferred via CUDA IPC.
- **Memory Optimization:** Setting `release_dit_vlm=True` (default) moves the DiT process's unused VLM weights onto the `meta` device so colocated VLM workers fit comfortably in VRAM.
- **Lead-Time Scheduling:** The next rolling update fires once at most `lead_steps` actions remain in the execution queue, hiding DiT latency behind continuous motor execution.
- **Telemetry:** `run_episode` returns scheduler metrics including `embedding_age_ms`, `dit_ms`, `vlm_ms` (mean / p95 / max), `reused_embeddings`, `out_of_order`, `dropped_observations`, and `holds`.
- **Thread Safety:** `env.get_observation()` and `env.apply_action()` are invoked from separate threads (`harmonic-sense` and `harmonic-execute`).

## Real-Robot Example

[`examples/harmonic_acone_ros2/`](../examples/harmonic_acone_ros2/) deploys both modes on the Acone / ARX X5 bimanual robot over ROS2:

```bash
python -m examples.harmonic_acone_ros2.main \
    --checkpoint-dir /path/to/checkpoint \
    --prompt "stack bowls" \
    --mode stream
```

## Code Map

| Path | Responsibility |
| --- | --- |
| `src/openpi/models/pi0_config.py` | `harmonic_*` config fields, block size property, and validation |
| `src/openpi/models_pytorch/pi0_pytorch.py` | `PrefixCache`, `harmonic_time`, staircase training in `forward`, per-position time embeddings, block-causal mask, `embed_observation`, `harmonic_denoise_step` |
| `src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py` | Per-token adaRMS modulation for per-position flow times |
| `src/openpi/policies/policy.py` | `harmonic_layout`, `harmonic_embed`, `harmonic_denoise`, `harmonic_decode`, `harmonic_encode_actions` |
| `src/openpi/harmonic/rolling.py` | `HarmonicBuffer`, `HarmonicPolicy`, reset-pose warm-up |
| `src/openpi/harmonic/streaming.py` | `PolicySpec`, `HarmonicStreamConfig`, `HarmonicStreamRunner` |
| `src/openpi/policies/{acone,franka}_policy.py` | Bimanual robot input/output transforms and `harmonic_hold_actions` |
| `src/openpi/harmonic/harmonic_test.py` | CPU unit tests (`pytest src/openpi/harmonic`) |
