# Domain Randomization Training for Sim-to-Real RL

> Train reinforcement learning policies that transfer from simulation to real robots by randomizing physics parameters during training.

## Overview

### What is this?

This workflow trains RL policies that are robust to the gap between simulated and real-world physics. It does this by randomly varying simulation parameters (mass, friction, gravity, sensor noise, etc.) during training so the policy learns to succeed across a wide range of conditions. When deployed on a real robot, the policy treats reality as "just another variation" it has already trained on.

### Why use this?

Simulation never perfectly matches reality. A policy trained in a single simulated environment will typically fail when deployed on a real robot because the real-world friction, masses, sensor noise, and dynamics differ from the simulator defaults. Domain randomization forces the policy to be robust to these differences, dramatically improving sim-to-real transfer success rates.

Without this workflow, you would need to either:
- Carefully calibrate your simulator to match reality (expensive, fragile, never perfect)
- Train directly on real hardware (slow, costly, potentially dangerous)
- Accept poor transfer performance

### When to use this?

Use this workflow when:
- You are training policies in simulation that will be deployed on real robots
- Your task involves contact-rich manipulation where physics parameters are hard to model exactly
- You want to improve the robustness of a simulation-trained policy
- You need automatic curriculum learning for domain randomization (ADR)

**Example use cases:**
- Dexterous in-hand manipulation (Allegro Hand cube reorientation)
- Locomotion policies for legged robots
- Robotic grasping with varied object properties
- Any sim-to-real transfer scenario with uncertain dynamics

---

## Quick Start

### Prerequisites

- Python 3.8+
- NVIDIA GPU with CUDA support
- [Isaac Gym Preview Release](https://developer.nvidia.com/isaac-gym) (installed separately)
- PyTorch 1.13+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-isaac-sim-isaacgymenvs-domain-randomization-training.git
cd workflow-isaac-sim-isaacgymenvs-domain-randomization-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with Manual Domain Randomization (default)
python scripts/train.py --config config/default.yaml

# Train with Automatic Domain Randomization (ADR)
python scripts/train.py --config config/default.yaml --experiment allegro_hand_adr

# Train with Manual DR experiment config
python scripts/train.py --config config/default.yaml --experiment allegro_hand_manual_dr

# Resume training from checkpoint
python scripts/train.py --config config/default.yaml --checkpoint runs/exp/checkpoint_005000.pth
```

---

## Project Structure

```
workflow-isaac-sim-isaacgymenvs-domain-randomization-training/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   ├── default.yaml                          # Default training configuration
│   └── experiments/
│       ├── allegro_hand_adr.yaml             # ADR experiment (DeXtreme-style)
│       └── allegro_hand_manual_dr.yaml       # Manual DR experiment
├── src/
│   ├── __init__.py
│   ├── randomization/                        # Domain randomization core
│   │   ├── __init__.py
│   │   ├── dr_engine.py                      # DR sampling and application engine
│   │   └── adr_manager.py                    # Automatic Domain Randomization manager
│   ├── training/                             # Training infrastructure
│   │   ├── __init__.py
│   │   ├── trainer.py                        # Main DR training orchestrator
│   │   └── callbacks.py                      # Logging and monitoring callbacks
│   ├── tasks/                                # Task definitions
│   │   ├── __init__.py
│   │   └── allegro_hand_dr.py               # Allegro Hand task with DR support
│   └── utils/                                # Shared utilities
│       ├── __init__.py
│       ├── config.py                         # Config loading and merging
│       └── checkpoint.py                     # Checkpoint save/load with ADR state
├── scripts/
│   ├── train.py                              # Main training entry point
│   ├── evaluate.py                           # Policy evaluation script
│   └── inspect_adr.py                        # ADR state inspection tool
└── tests/
    ├── __init__.py
    ├── test_dr_engine.py                     # DR engine unit tests
    ├── test_adr_manager.py                   # ADR manager unit tests
    └── test_config.py                        # Config utility tests
```

**Why this structure?**
This follows standard ML training project conventions with clear separation of concerns: `src/randomization/` isolates the DR/ADR logic from the RL training loop (`src/training/`), while `src/tasks/` defines environment-specific components. The `config/` directory uses a base config with experiment-specific overrides, matching the Hydra-style pattern used in IsaacGymEnvs. Entry points in `scripts/` provide clear CLI interfaces for training, evaluation, and ADR inspection.

---

## Configuration

The configuration system uses YAML files with a base config + experiment override pattern.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `task.num_envs` | Number of parallel simulation environments | `8192` |
| `task.episode_length` | Steps per episode (at control frequency) | `320` |
| `task.randomize` | Enable domain randomization | `true` |
| `randomization.mode` | DR mode: `"manual"` or `"adr"` | `"manual"` |
| `randomization.frequency` | Steps between randomization updates | `720` |
| `adr.use_adr` | Enable Automatic Domain Randomization | `false` |
| `adr.worker_adr_boundary_fraction` | Fraction of envs for boundary eval | `0.4` |
| `adr.adr_queue_threshold_length` | Performance averaging window size | `256` |
| `adr.adr_objective_threshold_low` | Threshold for range contraction | `5` |
| `adr.adr_objective_threshold_high` | Threshold for range expansion | `20` |
| `training.max_epochs` | Maximum training epochs | `10000` |
| `training.ppo.learning_rate` | PPO learning rate | `0.0005` |
| `training.asymmetric_ac` | Use privileged critic observations | `true` |

### Randomization Parameters

Each physics parameter can be randomized with:
- **Distribution**: `uniform`, `loguniform`, or `gaussian`
- **Operation**: `additive` (add noise) or `scaling` (multiply by factor)
- **Schedule**: `linear` (ramp up) or `constant` (onset after N steps)
- **Bucketing**: Quantize into discrete buckets (for PhysX material limits)

### ADR Parameters

Each ADR parameter additionally requires:
- `init_range`: Starting narrow range `[lo, hi]`
- `limits`: Hard bounds that the range cannot exceed
- `delta`: Step size for range expansion/contraction
- `delta_style`: `"additive"` or `"multiplicative"` delta application

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Define Randomization Parameters

Configure which simulation parameters to randomize in the task YAML. Enable randomization with `task.randomize: true`.

```yaml
randomization:
  frequency: 720
  actor_params:
    hand:
      dof_properties:
        damping:
          range: [0.3, 3.0]
          operation: "scaling"
          distribution: "loguniform"
```

For ADR, additionally configure initial ranges, hard limits, and delta step sizes under the `adr.params` section.

#### Step 2: Initialize Randomization State

The trainer calls `apply_randomizations()` once during `create_sim()` for the initial randomization pass. This is required for `setup_only` parameters like mass and scale (GPU pipeline limitation).

#### Step 3: Training with Runtime Randomization

During the training loop, randomizations are applied when environments reset:
- Observation noise is added every frame
- Action noise is added every frame
- Physics parameters are re-randomized at reset if the frequency threshold is met

#### Step 4: ADR Range Adaptation (ADR only)

Boundary workers (40% of environments by default) evaluate policy performance at parameter range edges. Based on thresholds:
- High performance at boundary → expand range by delta
- Low performance at boundary → contract range by delta

#### Step 5: Asymmetric Actor-Critic Training

The policy (actor) receives only real-world-available observations, while the value function (critic) receives privileged simulator information. At inference time, only the actor network is used.

#### Step 6: Checkpoint with ADR State

Checkpoints include ADR parameter ranges and performance queues, enabling training resumption with identical randomization state.

### Advanced Options

```bash
# Override environment count for debugging
python scripts/train.py --config config/default.yaml --num-envs 256

# Use specific GPU
python scripts/train.py --config config/default.yaml --device cuda:1

# Enable W&B logging
python scripts/train.py --config config/default.yaml --wandb

# Inspect ADR state from checkpoint
python scripts/inspect_adr.py --checkpoint runs/allegro_hand_adr/checkpoint_010000.pth

# Compare ADR ranges between two checkpoints
python scripts/inspect_adr.py --checkpoint runs/exp/ckpt_001000.pth --compare runs/exp/ckpt_010000.pth

# Evaluate a trained policy
python scripts/evaluate.py --checkpoint runs/exp/checkpoint_010000.pth --num-envs 256
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The codebase uses type hints on all public function signatures and follows PEP 8 conventions.

---

## References

- [IsaacGymEnvs Repository](https://github.com/isaac-sim/IsaacGymEnvs) - Source implementation
- [DeXtreme: Transfer of Agile In-Hand Manipulation from Simulation to Reality](https://arxiv.org/abs/2210.13702) (ICRA 2023)
- [Solving Rubik's Cube with a Robot Hand](https://arxiv.org/abs/1910.07113) (OpenAI, 2019) - ADR algorithm
- [Isaac Gym](https://developer.nvidia.com/isaac-gym) - GPU-accelerated physics simulation

---

## License

This project is based on IsaacGymEnvs, which is licensed under the BSD 3-Clause License.
