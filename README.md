# Unitree Go2 Locomotion with MuJoCo MJX

Teaching a simulated Unitree Go2 quadruped to walk with reinforcement learning (PPO), so that it can be driven from a keyboard. The trained policy tracks reference velocities (forward, sideways, turning) and a reference body height set by the user, while staying balanced and avoiding falls.

Physics runs on [MuJoCo MJX](https://mujoco.readthedocs.io/en/stable/mjx.html), MuJoCo's JAX backend, so thousands of robots can be simulated in parallel on a single GPU. The environment follows [Brax](https://github.com/google/brax)'s environment interface, and its design is adapted from the Genesis Go2 locomotion example.

## Status

| Component | State |
|---|---|
| Model inspection (`inspect_go2.py`) | Done |
| Environment (`go2_env.py`) | Done |
| Reward functions (`rewards.py`) | First version |
| Configuration (`config.yaml`) | Done |
| PPO training (`train.py`) | Planned |
| Keyboard teleop (`teleop.py`) | Planned |

## How it works

During training, nobody presses keys. Each simulated robot receives randomly sampled velocity and height commands that change every few seconds, and it is rewarded for following them. Because it practices on thousands of random commands, the policy learns a general skill: move at whatever velocity it is given, without falling. At deployment, the keyboard simply replaces the random command sampler.

### Actions

The policy outputs 12 values, one per motor (3 per leg). Each is a residual added to the default standing pose, and the result is sent to MuJoCo's position actuators, which run the PD control loop:

```
target = q_homing + action_scale * action
```

Targets are clipped to the actuators' control ranges. A one-step action delay is simulated by default to mimic the real robot's latency.

### Observations (48)

| Component | Size | Notes |
|---|---|---|
| Base linear velocity | 3 | Body frame |
| Base angular velocity | 3 | Body frame |
| Roll, pitch | 2 | From the base quaternion |
| Joint positions | 12 | Relative to the homing pose |
| Joint velocities | 12 | Scaled |
| Previous action | 12 | Raw network output |
| Commands | 4 | `vx`, `vy`, `wz`, `z_ref` |

### Commands

| Command | Range |
|---|---|
| `vx` (forward) | -0.6 to 1.0 m/s |
| `vy` (sideways) | -0.5 to 0.5 m/s |
| `wz` (turning) | -1.0 to 1.0 rad/s |
| `z_ref` (height) | 0.24 to 0.30 m |

About 10% of sampled commands are "stand still," so the robot also learns to stop when no keys are pressed.

### Rewards

Each reward term is a function in `rewards.py`, weighted in `config.yaml` and multiplied by the control timestep.

| Term | Weight | Purpose |
|---|---|---|
| `tracking_lin_vel` | 1.0 | Follow the commanded `vx`, `vy` |
| `tracking_ang_vel` | 0.2 | Follow the commanded `wz` |
| `lin_vel_z` | -1.0 | Discourage bouncing |
| `base_height` | -50.0 | Hold the commanded height |
| `action_rate` | -0.005 | Smooth actions |
| `similar_to_default` | -0.1 | Stay near the default pose |

### Termination

An episode ends early if roll or pitch exceeds 0.8 rad, or if the base drops below 0.15 m. Otherwise it runs for 20 seconds (1,000 policy steps).

### Timing

Physics runs at 500 Hz (0.002 s) and the policy at 50 Hz, so each policy step covers 10 physics substeps.

## Project structure

```
.
├── unitree_go2/      # Go2 MJCF model from MuJoCo Menagerie (scene_mjx.xml is used)
├── go2_env.py        # Brax/MJX environment: commands, reset, step, observations
├── rewards.py        # Reward functions
├── config.yaml       # All environment, observation, reward, and command settings
├── inspect_go2.py    # Prints joints, actuators, keyframes, collisions; checks MJX support
└── requirements.txt  # Python dependencies
```

## Requirements

- Ubuntu with an NVIDIA GPU (developed on an RTX 3060 Laptop, 6 GB)
- NVIDIA driver 525 or newer
- Python 3.10+

Clone the repository and install the dependencies:

```bash
git clone https://github.com/Varun-Ponugoti/unitree_go2.git
cd unitree_go2
pip install -r requirements.txt
```

`requirements.txt` installs JAX with CUDA 12 support, so no separate CUDA toolkit is needed.

Check that JAX sees the GPU:

```bash
python -c "import jax; print(jax.devices())"   # expect [CudaDevice(id=0)]
```

## Usage

Inspect the robot model:

```bash
python inspect_go2.py unitree_go2
```

Check that the environment builds and steps:

```python
import jax
import jax.numpy as jp
from go2_env import Go2Env

env = Go2Env()  # loads config.yaml
state = jax.jit(env.reset)(jax.random.PRNGKey(0))
state = jax.jit(env.step)(state, jp.zeros(12))
print(state.obs.shape)  # (48,)
```

To use a different configuration file, pass its path: `Go2Env("my_config.yaml")`.

### Notes

- `Failed to import warp` messages at startup are harmless. Warp is an optional MJX backend that this project doesn't use.
- Brax prints a warning that its physics pipelines aren't actively maintained. Only Brax's environment interface and PPO trainer are used here; the physics runs on MJX.
- In `config.yaml`, write small numbers as `0.001` or `1.0e-3`. PyYAML reads `1e-3` as a string, not a number.

## Adding a reward term

1. Add a function `reward_<name>(env, s)` to `rewards.py`. `s` holds the robot state for the current step (`base_lin_vel`, `dof_pos`, `commands`, and so on); `env` gives access to config values such as `env.reward_cfg`.
2. Add `<name>: <weight>` under `reward_scales` in `config.yaml`. Positive weights reward, negative weights penalize.

Each term is logged separately in the training metrics.

## Acknowledgements

- Robot model: [Unitree Go2 from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2), derived from Unitree Robotics' URDF. Its license is in `unitree_go2/LICENSE`.
- Environment design adapted from the [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) Go2 locomotion example.