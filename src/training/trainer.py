"""Domain Randomization Trainer.

Orchestrates the full training pipeline: environment creation, DR/ADR
initialization, RL agent setup via rl_games, and the training loop with
runtime randomization and optional ADR range adaptation.

This trainer integrates:
1. Isaac Gym vectorized environments
2. Manual DR or ADR parameter management
3. rl_games PPO agent with asymmetric actor-critic support
4. Checkpoint saving with full ADR state serialization
"""

import copy
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

from src.randomization.adr_manager import ADRManager, RolloutWorkerModes
from src.randomization.dr_engine import (
    apply_random_samples,
    check_buckets,
    generate_random_samples,
    get_default_setter_args,
    get_property_getter_map,
    get_property_setter_map,
)

logger = logging.getLogger(__name__)


class DRTrainer:
    """Trainer for domain-randomized RL policy training.

    Manages the complete training lifecycle including environment creation,
    domain randomization (manual or ADR), RL training via rl_games, and
    checkpoint management with ADR state serialization.

    Args:
        cfg: Full configuration dictionary (loaded from YAML).

    Example:
        >>> cfg = yaml.safe_load(open("config/default.yaml"))
        >>> trainer = DRTrainer(cfg)
        >>> trainer.setup()
        >>> trainer.train()
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.task_cfg = cfg.get("task", {})
        self.dr_cfg = cfg.get("randomization", {})
        self.adr_cfg = cfg.get("adr", {})
        self.train_cfg = cfg.get("training", {})
        self.reward_cfg = cfg.get("reward", {})
        self.log_cfg = cfg.get("logging", {})

        self.num_envs = self.task_cfg.get("num_envs", 8192)
        self.sim_device = self.task_cfg.get("sim_device", "cuda:0")
        self.rl_device = self.task_cfg.get("rl_device", "cuda:0")
        self.headless = self.task_cfg.get("headless", True)
        self.max_epochs = self.train_cfg.get("max_epochs", 10000)
        self.save_freq = self.train_cfg.get("save_frequency", 500)
        self.experiment_name = self.train_cfg.get("experiment_name", "dr_training")
        self.seed = self.train_cfg.get("seed", 42)

        # DR mode
        self.use_adr = self.adr_cfg.get("use_adr", False)
        self.randomize = self.task_cfg.get("randomize", True)

        # State
        self.gym = None
        self.sim = None
        self.envs = []
        self.adr_manager: Optional[ADRManager] = None
        self.runner = None
        self.epoch = 0
        self.gym_step_count = 0

        # Randomization tracking
        self.original_props: Dict[str, Any] = {}
        self.dr_randomizations: Dict[str, Any] = {}
        self.first_randomization = True

        # Output directory
        self.output_dir = Path("runs") / self.experiment_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def setup(self) -> None:
        """Initialize all training components.

        Sets up Isaac Gym, creates environments, initializes DR/ADR,
        and configures the rl_games training agent.
        """
        logger.info("Setting up DR training pipeline...")

        # Set random seeds
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        # Step 1: Initialize Isaac Gym
        self._init_isaac_gym()

        # Step 2: Initialize domain randomization
        self._init_randomization()

        # Step 3: Initialize RL agent
        self._init_rl_agent()

        # Save config
        config_path = self.output_dir / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(self.cfg, f, default_flow_style=False)

        logger.info("Setup complete. Output directory: %s", self.output_dir)

    def _init_isaac_gym(self) -> None:
        """Initialize Isaac Gym simulator and create environments.

        Creates the gym instance, simulation, and all parallel environments
        with actors and sensors.
        """
        try:
            from isaacgym import gymapi, gymtorch

            self.gym = gymapi.acquire_gym()

            # Create sim
            sim_params = gymapi.SimParams()
            sim_params.dt = 1.0 / 60.0
            sim_params.substeps = 2
            sim_params.physx.solver_type = 1
            sim_params.physx.num_position_iterations = 8
            sim_params.physx.num_velocity_iterations = 0
            sim_params.physx.max_gpu_contact_pairs = 8 * 1024 * 1024
            sim_params.use_gpu_pipeline = True

            compute_device = int(self.sim_device.split(":")[-1])
            graphics_device = self.task_cfg.get("graphics_device_id", 0)
            self.sim = self.gym.create_sim(
                compute_device,
                graphics_device,
                gymapi.SIM_PHYSX,
                sim_params,
            )

            logger.info(
                "Isaac Gym initialized: %d envs on %s",
                self.num_envs,
                self.sim_device,
            )
        except ImportError:
            logger.warning(
                "Isaac Gym not available. Running in config-only mode. "
                "Install Isaac Gym to enable full training."
            )
            self.gym = None

    def _init_randomization(self) -> None:
        """Initialize domain randomization (manual or ADR).

        For manual DR: parses the randomization config and applies initial
        randomization for setup_only parameters.

        For ADR: additionally creates the ADRManager with boundary worker
        assignments and performance queues.
        """
        if not self.randomize:
            logger.info("Domain randomization disabled")
            return

        dr_params = self._build_dr_params()

        if self.use_adr:
            self.adr_manager = ADRManager(
                adr_cfg=self.adr_cfg,
                dr_params=dr_params,
                num_envs=self.num_envs,
                device=self.rl_device,
            )
            logger.info("ADR initialized with %d parameters", self.adr_manager.num_params)
        else:
            logger.info("Manual DR initialized")

        # Apply initial randomization (required for setup_only params like mass)
        if self.gym is not None:
            self.apply_randomizations(dr_params)
            self.first_randomization = False

        logger.info("Randomization mode: %s", "ADR" if self.use_adr else "Manual DR")

    def _build_dr_params(self) -> Dict[str, Any]:
        """Build the domain randomization parameter dictionary from config.

        Returns:
            Nested dictionary suitable for apply_randomizations().
        """
        dr_params: Dict[str, Any] = {}

        if "frequency" in self.dr_cfg:
            dr_params["frequency"] = self.dr_cfg["frequency"]

        for key in ["observations", "actions", "sim_params", "actor_params"]:
            if key in self.dr_cfg:
                dr_params[key] = copy.deepcopy(self.dr_cfg[key])

        return dr_params

    def apply_randomizations(self, dr_params: Dict[str, Any]) -> None:
        """Apply domain randomizations to the simulation.

        Handles observation noise, action noise, sim_params (gravity), and
        actor_params (dof_properties, rigid_body_properties, etc.).

        Args:
            dr_params: Domain randomization parameter dictionary.
        """
        if self.gym is None:
            logger.debug("Skipping randomization (no gym instance)")
            return

        # Sync ADR ranges if using ADR
        if self.adr_manager is not None:
            dr_params = self.adr_manager.sync_ranges_to_dr_params()

        # Build observation noise lambdas
        if "observations" in dr_params:
            obs_params = dr_params["observations"]
            if isinstance(obs_params, dict) and "range" in obs_params:
                lo, hi = obs_params["range"]
                noise_lambda = lambda tensor: tensor + torch.rand_like(tensor) * (hi - lo) + lo
                self.dr_randomizations["observations"] = {
                    "noise_lambda": noise_lambda
                }

        # Build action noise lambdas
        if "actions" in dr_params:
            act_params = dr_params["actions"]
            if isinstance(act_params, dict) and "range" in act_params:
                lo, hi = act_params["range"]
                noise_lambda = lambda tensor: tensor + torch.rand_like(tensor) * (hi - lo) + lo
                self.dr_randomizations["actions"] = {
                    "noise_lambda": noise_lambda
                }

        # Apply sim_params randomization
        if "sim_params" in dr_params and self.sim is not None:
            prop_setters = get_property_setter_map(self.gym)
            prop_getters = get_property_getter_map(self.gym)

            sim_params = prop_getters["sim_params"](self.sim)

            if self.first_randomization:
                self.original_props["sim_params"] = {
                    "gravity": copy.deepcopy(sim_params.gravity)
                }

            for attr, attr_params in dr_params["sim_params"].items():
                apply_random_samples(
                    sim_params,
                    self.original_props.get("sim_params", {}),
                    attr,
                    attr_params,
                    self.gym_step_count,
                )

            prop_setters["sim_params"](self.sim, sim_params)

        # Apply actor_params randomization
        if "actor_params" in dr_params:
            prop_setters = get_property_setter_map(self.gym)
            prop_getters = get_property_getter_map(self.gym)
            setter_args = get_default_setter_args(self.gym)

            for actor_name, actor_params in dr_params["actor_params"].items():
                for prop_name, prop_attrs in actor_params.items():
                    if prop_name in ("color",):
                        continue
                    if prop_name not in prop_getters:
                        continue

                    for env in self.envs:
                        actor_count = self.gym.get_actor_count(env)
                        for i in range(actor_count):
                            handle = self.gym.get_actor_handle(env, i)
                            name = self.gym.get_actor_name(env, handle)
                            if name != actor_name:
                                continue

                            prop = prop_getters[prop_name](env, handle)

                            # Cache original properties
                            cache_key = f"{actor_name}.{prop_name}.{i}"
                            if self.first_randomization:
                                self.original_props[cache_key] = copy.deepcopy(prop)

                            for attr, attr_params in prop_attrs.items():
                                if not isinstance(attr_params, dict):
                                    continue
                                if attr_params.get("setup_only", False) and not self.first_randomization:
                                    continue

                                apply_random_samples(
                                    prop,
                                    self.original_props.get(cache_key, prop),
                                    attr,
                                    attr_params,
                                    self.gym_step_count,
                                )

                            prop_setters[prop_name](
                                env, handle, prop, *setter_args.get(prop_name, [])
                            )

        logger.debug("Randomizations applied at step %d", self.gym_step_count)

    def _init_rl_agent(self) -> None:
        """Initialize the rl_games PPO training agent.

        Configures the Runner with registered environment creators,
        network architectures, and observation/action handlers.
        """
        try:
            from rl_games.torch_runner import Runner

            rl_config = self._build_rl_config()
            self.runner = Runner()
            self.runner.load(rl_config)
            logger.info("rl_games Runner initialized")
        except ImportError:
            logger.warning(
                "rl_games not available. Install with: pip install rl-games==1.6.1"
            )
            self.runner = None

    def _build_rl_config(self) -> Dict[str, Any]:
        """Build rl_games configuration from our training config.

        Returns:
            Configuration dictionary for rl_games Runner.
        """
        ppo_cfg = self.train_cfg.get("ppo", {})
        net_cfg = self.train_cfg.get("network", {})

        return {
            "params": {
                "seed": self.seed,
                "algo": {
                    "name": "a2c_continuous",
                },
                "model": {
                    "name": "continuous_a2c_logstd",
                },
                "network": {
                    "name": "actor_critic",
                    "separate": self.train_cfg.get("asymmetric_ac", True),
                    "space": {"continuous": {"mu_activation": "None"}},
                    "mlp": {
                        "units": net_cfg.get("actor", {}).get(
                            "units", [512, 256, 128]
                        ),
                        "activation": net_cfg.get("actor", {}).get(
                            "activation", "elu"
                        ),
                    },
                },
                "config": {
                    "name": self.experiment_name,
                    "env_name": self.task_cfg.get("name", "AllegroHandDextreme"),
                    "num_actors": self.num_envs,
                    "horizon_length": ppo_cfg.get("horizon_length", 16),
                    "minibatch_size": ppo_cfg.get("minibatch_size", 32768),
                    "mini_epochs": ppo_cfg.get("mini_epochs", 5),
                    "learning_rate": ppo_cfg.get("learning_rate", 5e-4),
                    "lr_schedule": ppo_cfg.get("lr_schedule", "adaptive"),
                    "gamma": ppo_cfg.get("gamma", 0.998),
                    "tau": ppo_cfg.get("tau", 0.95),
                    "e_clip": ppo_cfg.get("e_clip", 0.2),
                    "entropy_coef": ppo_cfg.get("entropy_coef", 0.0),
                    "critic_coef": ppo_cfg.get("value_loss_coef", 2.0),
                    "max_epochs": self.max_epochs,
                    "normalize_advantage": ppo_cfg.get("normalize_advantage", True),
                    "normalize_input": ppo_cfg.get("normalize_input", True),
                    "normalize_value": ppo_cfg.get("normalize_value", True),
                    "grad_norm": ppo_cfg.get("max_grad_norm", 1.0),
                    "save_frequency": self.save_freq,
                },
            }
        }

    def train(self) -> None:
        """Run the full training loop.

        Executes the rl_games Runner training loop. During training,
        randomizations are applied at each environment reset, and ADR
        ranges are updated based on boundary worker performance.
        """
        logger.info(
            "Starting DR training: %d epochs, %d envs, mode=%s",
            self.max_epochs,
            self.num_envs,
            "ADR" if self.use_adr else "Manual DR",
        )

        if self.runner is not None:
            self.runner.run({"train": True})
        else:
            logger.info(
                "No rl_games Runner available. "
                "To train, install isaacgym and rl-games."
            )
            self._demo_training_loop()

        logger.info("Training complete!")

    def _demo_training_loop(self) -> None:
        """Demonstrate the training loop logic without Isaac Gym.

        This method shows the DR/ADR training flow for documentation
        and testing purposes when Isaac Gym is not available.
        """
        logger.info("Running demonstration training loop (no Isaac Gym)...")

        randomize_buf = torch.zeros(self.num_envs, dtype=torch.long, device="cpu")
        reset_buf = torch.zeros(self.num_envs, dtype=torch.long, device="cpu")
        progress_buf = torch.zeros(self.num_envs, dtype=torch.long, device="cpu")
        adr_objective = torch.zeros(self.num_envs, dtype=torch.float, device="cpu")

        episode_length = self.task_cfg.get("episode_length", 320)
        frequency = self.dr_cfg.get("frequency", 720)

        for epoch in range(min(self.max_epochs, 100)):
            # Simulate environment steps
            for step in range(16):  # horizon_length
                progress_buf += 1
                randomize_buf += 1
                self.gym_step_count += 1

                # Check for episode resets
                reset_mask = progress_buf >= episode_length
                reset_envs = torch.where(reset_mask)[0]

                if reset_envs.numel() > 0:
                    # Simulate reward signal for ADR
                    adr_objective[reset_envs] = torch.randint(
                        0, 30, (reset_envs.numel(),), dtype=torch.float
                    )

                    # Apply DR at reset if frequency threshold met
                    needs_randomization = randomize_buf[reset_envs] >= frequency
                    if needs_randomization.any() and self.randomize:
                        dr_params = self._build_dr_params()
                        self.apply_randomizations(dr_params)
                        randomize_buf[reset_envs[needs_randomization]] = 0

                    # ADR range update
                    if self.adr_manager is not None:
                        metrics = self.adr_manager.adr_update(
                            reset_envs, adr_objective
                        )
                        if epoch % 10 == 0 and metrics:
                            nats = metrics.get("adr/nats", 0.0)
                            logger.info(
                                "Epoch %d: ADR nats=%.3f, rollout_perf=%.2f",
                                epoch,
                                nats,
                                metrics.get("rollout_perf", 0.0),
                            )

                    # Reset episode state
                    progress_buf[reset_envs] = 0

            if epoch % 50 == 0:
                logger.info("Demo epoch %d / %d", epoch, min(self.max_epochs, 100))

        logger.info("Demonstration loop finished")

    def save_checkpoint(self, path: Optional[str] = None) -> str:
        """Save training checkpoint including ADR state.

        Args:
            path: Optional explicit path. If None, uses default naming.

        Returns:
            Path to the saved checkpoint file.
        """
        if path is None:
            path = str(self.output_dir / f"checkpoint_{self.epoch:06d}.pth")

        checkpoint = {
            "epoch": self.epoch,
            "gym_step_count": self.gym_step_count,
            "config": self.cfg,
        }

        if self.adr_manager is not None:
            checkpoint["env_state"] = self.adr_manager.get_env_state()

        torch.save(checkpoint, path)
        logger.info("Checkpoint saved: %s", path)
        return path

    def load_checkpoint(self, path: str) -> None:
        """Load a training checkpoint and restore ADR state.

        Args:
            path: Path to the checkpoint file.
        """
        checkpoint = torch.load(path, map_location=self.rl_device)
        self.epoch = checkpoint.get("epoch", 0)
        self.gym_step_count = checkpoint.get("gym_step_count", 0)

        if self.adr_manager is not None and "env_state" in checkpoint:
            if self.adr_cfg.get("adr_load_from_checkpoint", False):
                self.adr_manager.set_env_state(checkpoint["env_state"])
                logger.info("ADR state restored from checkpoint")
            else:
                logger.info("ADR ranges NOT loaded (adr_load_from_checkpoint=false)")

        logger.info("Checkpoint loaded: %s (epoch %d)", path, self.epoch)
