"""Automatic Domain Randomization (ADR) manager.

Implements the ADR algorithm from OpenAI (2019) and DeXtreme (ICRA 2023).
ADR automatically adjusts randomization parameter ranges based on policy
performance, providing a natural curriculum for sim-to-real transfer.

The key idea: a fraction of environments (boundary workers) evaluate policy
performance at the edges of each parameter's range. If performance is high,
the range expands; if low, it contracts. This produces a curriculum that
gradually increases difficulty as the policy improves.

Reference:
    - OpenAI et al., "Solving Rubik's Cube with a Robot Hand" (2019)
    - Handa et al., "DeXtreme: Transfer of Agile In-Hand Manipulation
      from Simulation to Reality" (ICRA 2023)
"""

import copy
import logging
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


class RolloutWorkerModes:
    """Environment worker type assignments for ADR.

    During ADR training, environments are partitioned into:
    - ADR_ROLLOUT: Use current ADR parameter ranges for normal training
    - ADR_BOUNDARY: Evaluate policy performance at parameter range boundaries
    - TEST_ENV: Use default (non-randomized) parameters for baseline testing
    """

    ADR_ROLLOUT = 0
    ADR_BOUNDARY = 1
    TEST_ENV = 2


class ADRManager:
    """Manages Automatic Domain Randomization parameter adaptation.

    This class maintains ADR state including current parameter ranges,
    performance queues for boundary evaluation, worker type assignments,
    and the logic for expanding/contracting ranges.

    Args:
        adr_cfg: ADR configuration dictionary containing:
            - use_adr: bool, whether ADR is active
            - update_adr_ranges: bool, whether to update ranges
            - worker_adr_boundary_fraction: float, fraction of envs for boundary eval
            - adr_queue_threshold_length: int, performance queue length
            - adr_objective_threshold_low: float, performance threshold for contraction
            - adr_objective_threshold_high: float, performance threshold for expansion
            - adr_rollout_perf_alpha: float, EMA smoothing for rollout performance
            - adr_extended_boundary_sample: bool, test at boundary+delta vs boundary
            - clear_other_queues: bool, clear other param queues on update
            - params: dict of ADR parameter definitions
        dr_params: Base domain randomization parameter dictionary.
        num_envs: Total number of parallel environments.
        device: Torch device for tensor operations.

    Example:
        >>> adr_cfg = yaml.safe_load(open("config/experiments/allegro_hand_adr.yaml"))["adr"]
        >>> manager = ADRManager(adr_cfg, dr_params, num_envs=16384, device="cuda:0")
        >>> manager.adr_update(reset_env_ids, adr_objective_tensor)
    """

    def __init__(
        self,
        adr_cfg: Dict[str, Any],
        dr_params: Dict[str, Any],
        num_envs: int,
        device: str = "cuda:0",
    ) -> None:
        self.cfg = adr_cfg
        self.dr_params = copy.deepcopy(dr_params)
        self.num_envs = num_envs
        self.device = device

        self.use_adr = adr_cfg.get("use_adr", False)
        self.update_adr_ranges = adr_cfg.get("update_adr_ranges", True)
        self.boundary_fraction = adr_cfg.get("worker_adr_boundary_fraction", 0.4)
        self.queue_length = adr_cfg.get("adr_queue_threshold_length", 256)
        self.threshold_low = adr_cfg.get("adr_objective_threshold_low", 5.0)
        self.threshold_high = adr_cfg.get("adr_objective_threshold_high", 20.0)
        self.perf_alpha = adr_cfg.get("adr_rollout_perf_alpha", 0.99)
        self.extended_boundary = adr_cfg.get("adr_extended_boundary_sample", False)
        self.clear_other_queues = adr_cfg.get("clear_other_queues", False)

        # ADR parameter definitions
        self.adr_params = adr_cfg.get("params", {})
        self.param_names = list(self.adr_params.keys())
        self.num_params = len(self.param_names)

        # Initialize current ranges from init_range
        self._current_ranges: Dict[str, List[float]] = {}
        for name, param_def in self.adr_params.items():
            self._current_ranges[name] = list(param_def["init_range"])

        # Worker type tensor: 0=rollout, 1=boundary
        self.worker_types = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        num_boundary = int(num_envs * self.boundary_fraction)
        self.worker_types[:num_boundary] = RolloutWorkerModes.ADR_BOUNDARY

        # ADR modes: which parameter and boundary (lo/hi) each boundary env tests
        # Shape: (num_envs,) — stores index into (2 * num_params) space
        # Even indices = lower boundary, odd indices = upper boundary
        self.adr_modes = torch.zeros(num_envs, dtype=torch.long, device=device)
        if self.num_params > 0:
            self.adr_modes = torch.randint(
                0, 2 * self.num_params, (num_envs,), device=device
            )

        # Performance queues: one per boundary (lower and upper for each param)
        self.objective_queues: List[deque] = [
            deque(maxlen=self.queue_length) for _ in range(2 * self.num_params)
        ]

        # Rollout performance tracking (EMA)
        self.rollout_perf = 0.0

        # Stored ADR tensor values per parameter
        self.adr_tensor_values: Dict[str, torch.Tensor] = {}

        logger.info(
            "ADR Manager initialized with %d parameters, %d boundary envs / %d total",
            self.num_params,
            num_boundary,
            num_envs,
        )

    def get_current_ranges(self) -> Dict[str, List[float]]:
        """Get current ADR parameter ranges.

        Returns:
            Dictionary mapping parameter names to [lo, hi] range lists.
        """
        return copy.deepcopy(self._current_ranges)

    def get_range_for_param(self, param_name: str) -> List[float]:
        """Get the current range for a specific ADR parameter.

        Args:
            param_name: Name of the ADR parameter.

        Returns:
            [lo, hi] range for the parameter.
        """
        return list(self._current_ranges[param_name])

    def modify_adr_param(
        self,
        param_name: str,
        direction: str,
        delta: float,
        limits: List[float],
    ) -> Tuple[float, bool]:
        """Modify a single ADR parameter boundary.

        Args:
            param_name: Name of the ADR parameter to modify.
            direction: "increase" or "decrease" the boundary value.
            delta: Step size for the modification.
            limits: [hard_lo, hard_hi] limits that cannot be exceeded.

        Returns:
            Tuple of (new_value, was_clamped) indicating the new boundary
            value and whether it was clamped to the hard limits.
        """
        current_range = self._current_ranges[param_name]
        param_def = self.adr_params[param_name]
        delta_style = param_def.get("delta_style", "additive")

        was_clamped = False

        if direction == "increase_upper":
            if delta_style == "additive":
                current_range[1] += delta
            else:
                current_range[1] *= (1.0 + delta)
            if current_range[1] > limits[1]:
                current_range[1] = limits[1]
                was_clamped = True
            new_val = current_range[1]

        elif direction == "decrease_upper":
            if delta_style == "additive":
                current_range[1] -= delta
            else:
                current_range[1] *= (1.0 - delta)
            if current_range[1] < current_range[0]:
                current_range[1] = current_range[0]
                was_clamped = True
            new_val = current_range[1]

        elif direction == "decrease_lower":
            if delta_style == "additive":
                current_range[0] -= delta
            else:
                current_range[0] *= (1.0 - delta)
            if current_range[0] < limits[0]:
                current_range[0] = limits[0]
                was_clamped = True
            new_val = current_range[0]

        elif direction == "increase_lower":
            if delta_style == "additive":
                current_range[0] += delta
            else:
                current_range[0] *= (1.0 + delta)
            if current_range[0] > current_range[1]:
                current_range[0] = current_range[1]
                was_clamped = True
            new_val = current_range[0]

        else:
            raise ValueError(f"Unknown direction: {direction}")

        self._current_ranges[param_name] = current_range
        return new_val, was_clamped

    def adr_update(
        self,
        rand_envs: torch.Tensor,
        adr_objective: torch.Tensor,
    ) -> Dict[str, Any]:
        """Execute one ADR update step.

        For each ADR parameter, checks the performance queues at the
        lower and upper boundaries. Based on the configured thresholds,
        expands or contracts the parameter range.

        Args:
            rand_envs: Tensor of environment indices that were reset.
            adr_objective: Per-environment performance metric (e.g.,
                consecutive successes).

        Returns:
            Dictionary of ADR metrics for logging:
                - nats: entropy measure (nats per dimension)
                - param ranges: current range for each parameter
                - rollout_perf: EMA of rollout performance
        """
        if not self.use_adr or self.num_params == 0:
            return {}

        metrics: Dict[str, Any] = {}

        # Collect performance data from boundary workers
        boundary_mask = (
            self.worker_types[rand_envs] == RolloutWorkerModes.ADR_BOUNDARY
        )
        boundary_envs = rand_envs[boundary_mask]
        rollout_mask = (
            self.worker_types[rand_envs] == RolloutWorkerModes.ADR_ROLLOUT
        )
        rollout_envs = rand_envs[rollout_mask]

        # Update rollout performance EMA
        if rollout_envs.numel() > 0:
            rollout_perf = adr_objective[rollout_envs].float().mean().item()
            self.rollout_perf = (
                self.perf_alpha * self.rollout_perf
                + (1 - self.perf_alpha) * rollout_perf
            )
        metrics["rollout_perf"] = self.rollout_perf

        # Enqueue boundary worker performance
        for env_id in boundary_envs:
            mode = self.adr_modes[env_id].item()
            perf = adr_objective[env_id].item()
            self.objective_queues[mode].append(perf)

        if not self.update_adr_ranges:
            return metrics

        # Evaluate queues and update ranges
        nats = 0.0
        for param_idx, param_name in enumerate(self.param_names):
            param_def = self.adr_params[param_name]
            delta = param_def.get("delta", 0.01)
            limits = param_def["limits"]

            lo_queue_idx = 2 * param_idx
            hi_queue_idx = 2 * param_idx + 1

            lo_queue = self.objective_queues[lo_queue_idx]
            hi_queue = self.objective_queues[hi_queue_idx]

            # Check lower boundary queue
            if len(lo_queue) >= self.queue_length:
                mean_perf = np.mean(list(lo_queue))
                if mean_perf < self.threshold_low:
                    # Performance too low at lower boundary -> contract (increase lower)
                    self.modify_adr_param(param_name, "increase_lower", delta, limits)
                    lo_queue.clear()
                elif mean_perf > self.threshold_high:
                    # Performance high at lower boundary -> expand (decrease lower)
                    self.modify_adr_param(param_name, "decrease_lower", delta, limits)
                    lo_queue.clear()

            # Check upper boundary queue
            if len(hi_queue) >= self.queue_length:
                mean_perf = np.mean(list(hi_queue))
                if mean_perf > self.threshold_high:
                    # Performance high at upper boundary -> expand (increase upper)
                    self.modify_adr_param(param_name, "increase_upper", delta, limits)
                    hi_queue.clear()
                elif mean_perf < self.threshold_low:
                    # Performance too low at upper boundary -> contract (decrease upper)
                    self.modify_adr_param(param_name, "decrease_upper", delta, limits)
                    hi_queue.clear()

            # Compute entropy contribution (nats)
            current_range = self._current_ranges[param_name]
            range_width = max(current_range[1] - current_range[0], 1e-8)
            limit_width = max(limits[1] - limits[0], 1e-8)
            nats += np.log(range_width / limit_width + 1e-8)

            metrics[f"adr/{param_name}/lo"] = current_range[0]
            metrics[f"adr/{param_name}/hi"] = current_range[1]

        metrics["adr/nats"] = nats / max(self.num_params, 1)

        # Recycle boundary workers with new random assignments
        if boundary_envs.numel() > 0:
            self.adr_modes[boundary_envs] = torch.randint(
                0,
                2 * self.num_params,
                (boundary_envs.numel(),),
                device=self.device,
            )

        return metrics

    def get_boundary_value(self, env_id: int) -> Tuple[str, float]:
        """Get the boundary parameter value assigned to a specific environment.

        Args:
            env_id: Environment index.

        Returns:
            Tuple of (param_name, boundary_value) for the assigned parameter.
        """
        mode = self.adr_modes[env_id].item()
        param_idx = mode // 2
        is_upper = mode % 2 == 1

        param_name = self.param_names[param_idx]
        current_range = self._current_ranges[param_name]

        if is_upper:
            value = current_range[1]
            if self.extended_boundary:
                delta = self.adr_params[param_name].get("delta", 0.01)
                value += delta
        else:
            value = current_range[0]
            if self.extended_boundary:
                delta = self.adr_params[param_name].get("delta", 0.01)
                value -= delta

        return param_name, value

    def sample_adr_value(
        self,
        param_name: str,
        size: int = 1,
    ) -> np.ndarray:
        """Sample a value from the current ADR range for a parameter.

        Args:
            param_name: Name of the ADR parameter.
            size: Number of samples to generate.

        Returns:
            Numpy array of sampled values.
        """
        lo, hi = self._current_ranges[param_name]
        return np.random.uniform(lo, hi, size=size)

    def get_env_state(self) -> Dict[str, Any]:
        """Serialize ADR state for checkpointing.

        Returns:
            Dictionary containing all ADR state needed to resume training:
                - current_ranges: current parameter ranges
                - objective_queues: performance queue contents
                - rollout_perf: current EMA performance
                - adr_tensor_values: stored tensor values
        """
        return {
            "current_ranges": copy.deepcopy(self._current_ranges),
            "objective_queues": [list(q) for q in self.objective_queues],
            "rollout_perf": self.rollout_perf,
            "adr_tensor_values": {
                k: v.cpu() for k, v in self.adr_tensor_values.items()
            },
        }

    def set_env_state(self, state: Dict[str, Any]) -> None:
        """Restore ADR state from a checkpoint.

        Args:
            state: Dictionary previously returned by get_env_state().
        """
        if "current_ranges" in state:
            self._current_ranges = state["current_ranges"]
            logger.info("Restored ADR ranges from checkpoint")

        if "objective_queues" in state:
            for i, q_data in enumerate(state["objective_queues"]):
                self.objective_queues[i] = deque(q_data, maxlen=self.queue_length)

        if "rollout_perf" in state:
            self.rollout_perf = state["rollout_perf"]

        if "adr_tensor_values" in state:
            self.adr_tensor_values = {
                k: v.to(self.device) for k, v in state["adr_tensor_values"].items()
            }

    def sync_ranges_to_dr_params(self) -> Dict[str, Any]:
        """Sync current ADR ranges back to the DR parameter dictionary.

        Updates the base DR params dict with current ADR ranges so that
        the standard apply_randomizations() picks up the evolved ranges.

        Returns:
            Updated DR parameter dictionary.
        """
        for param_name, param_def in self.adr_params.items():
            range_path = param_def.get("range_path", None)
            if range_path is None:
                continue

            # Navigate the nested dict to set the range
            keys = range_path.split(".")
            target = self.dr_params
            for key in keys[:-1]:
                if key not in target:
                    target[key] = {}
                target = target[key]
            target[keys[-1]] = list(self._current_ranges[param_name])

        return self.dr_params
