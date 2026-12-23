"""Run a Harmonic Reasoning policy on the Acone / ARX X5 robot over ROS2.

Two modes:
- `sync`: synchronous rolling inference. Every S control steps the policy runs one VLM pass and one Harmonic Euler
  update in this process, then executes the S returned actions.
- `stream`: asynchronous continuous-time streaming. Sensing, parallel VLM reasoning workers, DiT rolling denoising,
  and motor execution run concurrently on a single unified model checkpoint.

Example:
    python -m examples.harmonic_acone_ros2.main --config pi05_harmonic_acone --checkpoint-dir /path/to/ckpt \
        --prompt "stack bowls" --mode stream --vlm-devices cuda:0 cuda:0
"""

import dataclasses
import logging
from typing import Literal

from openpi_client import action_chunk_broker
from openpi_client.runtime import runtime as _runtime
from openpi_client.runtime.agents import policy_agent as _policy_agent
import tyro

from examples.harmonic_acone_ros2 import env as _env
from openpi.harmonic import rolling
from openpi.harmonic import streaming
from openpi.policies import acone_policy


@dataclasses.dataclass
class Args:
    # Training config name and checkpoint directory.
    config: str = "pi05_harmonic_acone"
    checkpoint_dir: str = ""
    prompt: str = "stack bowls"

    mode: Literal["sync", "stream"] = "stream"
    # Initial rolling buffer: current pose ("hold") or pure noise ("noise").
    warmup: Literal["hold", "noise"] = "hold"

    control_hz: float = 30.0
    camera_fps: float = 30.0
    # Rate at which the latest joint target is re-published to the ARX driver.
    send_hz: float = 150.0

    # Asynchronous streaming: devices for VLM reasoning workers (one entry per worker) and the DiT.
    vlm_devices: tuple[str, ...] = ("cuda:0", "cuda:0")
    dit_device: str = "cuda:0"

    num_episodes: int = 1
    max_episode_steps: int = 1000

    topics: _env.Topics = dataclasses.field(default_factory=_env.Topics)


def run_sync(args: Args, environment: _env.AconeRos2Environment) -> None:
    spec = streaming.PolicySpec(args.config, args.checkpoint_dir, default_prompt=args.prompt)
    policy = rolling.HarmonicPolicy(
        spec.create(args.dit_device), warmup=args.warmup, hold_actions_fn=acone_policy.harmonic_hold_actions
    )
    runtime = _runtime.Runtime(
        environment=environment,
        agent=_policy_agent.PolicyAgent(
            action_chunk_broker.ActionChunkBroker(policy, action_horizon=policy.block_size)
        ),
        subscribers=[],
        max_hz=args.control_hz,
        num_episodes=args.num_episodes,
        max_episode_steps=args.max_episode_steps,
    )
    runtime.run()


def run_stream(args: Args, environment: _env.AconeRos2Environment) -> None:
    spec = streaming.PolicySpec(args.config, args.checkpoint_dir, default_prompt=args.prompt)
    config = streaming.HarmonicStreamConfig(
        vlm_devices=args.vlm_devices,
        dit_device=args.dit_device,
        camera_fps=args.camera_fps,
        control_hz=args.control_hz,
        warmup=args.warmup,
    )
    with streaming.HarmonicStreamRunner(spec, config, hold_actions_fn=acone_policy.harmonic_hold_actions) as runner:
        for episode in range(args.num_episodes):
            input(f"Episode {episode + 1}/{args.num_episodes}: reset the robot and press Enter to start.")
            stats = runner.run_episode(environment, max_steps=args.max_episode_steps)
            logging.info("Episode %d: %s", episode + 1, stats)


def main(args: Args) -> None:
    environment = _env.AconeRos2Environment(args.prompt, topics=args.topics, send_hz=args.send_hz)
    try:
        if args.mode == "sync":
            run_sync(args, environment)
        else:
            run_stream(args, environment)
    finally:
        environment.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
