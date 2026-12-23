# Harmonic Reasoning on the Acone / ARX X5 Robot (ROS2)

Runs a Harmonic Reasoning policy on the Acone / ARX X5 bimanual robot (two 6-DoF arms with grippers, one top and two wrist cameras) directly over ROS2. Model inference runs locally in this process, so the robot workstation needs a GPU.

- `env.py`: an `openpi_client` environment subscribing to camera and follower-arm topics and publishing joint targets on leader-arm command topics (`arx5_arm_msg/RobotStatus`).
- `main.py`: runs either synchronous rolling inference (`--mode sync`) or full asynchronous continuous-time streaming (`--mode stream`).

## Setup

1. Train a policy with the `pi05_harmonic_acone` config (see [docs/harmonic_reasoning.md](../../docs/harmonic_reasoning.md)). The dataset uses the keys described in `src/openpi/policies/acone_policy.py`.
2. Source ROS2 and the ARX X5 workspace providing `arx5_arm_msg`:

   ```bash
   source /opt/ros/humble/setup.bash
   source /path/to/ARX_X5/ROS2/X5_ws/install/setup.bash
   ```

3. Check the topic names in `env.Topics` (override them with e.g. `--topics.camera-top /my/topic`).

## Run

From the repository root:

```bash
# Asynchronous Harmonic Reasoning: two VLM reasoning workers colocated with the DiT on one GPU.
python -m examples.harmonic_acone_ros2.main --checkpoint-dir /path/to/checkpoint --prompt "stack bowls" \
    --mode stream --vlm-devices cuda:0 cuda:0 --dit-device cuda:0

# Synchronous rolling inference.
python -m examples.harmonic_acone_ros2.main --checkpoint-dir /path/to/checkpoint --prompt "stack bowls" --mode sync
```

At the start of every episode the policy warms up its rolling buffer from the current pose and holds that pose until the first clean block is ready. In `stream` mode the script waits for Enter before each episode and logs streaming scheduler statistics (embedding age, DiT/VLM latency, holds) at the end.
