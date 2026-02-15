"""Allegro Hand DeXtreme task with domain randomization support.

Implements the Allegro Hand cube reorientation task with support for both
Manual DR and ADR. The task uses asymmetric actor-critic training where
the policy receives only real-world-available observations while the value
function receives privileged simulator information.

Reference:
    - DeXtreme: Transfer of Agile In-Hand Manipulation from Simulation
      to Reality (ICRA 2023)

Observation space (actor):
    - Joint positions (16), velocities (16), forces (16)
    - Object pose (7), object velocities (6)
    - Camera-frame object pose with noise (7)
    - Goal pose (7), relative rotation (4)
    - Fingertip states (13*4=52), forces (6*4=24)
    - Last actions (16), gravity vector (3)
    Total: ~211 dimensions

State space (critic, privileged):
    - All actor observations + ground-truth object state
    - Randomized parameter values (cube/hand scale, mass, friction)
    - ADR affine transform parameters
    - Stochastic delay parameters
    Total: ~427 dimensions
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

# Reward computation constants
DIST_REWARD_SCALE = -10.0
ROT_REWARD_SCALE = 1.0
ACTION_PENALTY_SCALE = -0.001
ACTION_DELTA_PENALTY_SCALE = -0.2
VELOCITY_PENALTY_SCALE = -0.05
REACH_GOAL_BONUS = 250.0
FALL_DISTANCE = 0.24
SUCCESS_TOLERANCE = 0.1  # radians


def get_obs_dimensions(mode: str = "manual") -> Dict[str, int]:
    """Get observation dimensions for each observation component.

    Args:
        mode: "manual" for Manual DR or "adr" for ADR mode.
            ADR mode includes additional observation channels for
            randomized parameters and affine transforms.

    Returns:
        Dictionary mapping observation key names to their dimensions.
    """
    obs_dict = {
        "dof_pos": 16,
        "dof_vel": 16,
        "dof_force": 16,
        "object_pose": 7,
        "object_vels": 6,
        "object_pose_cam": 7,
        "goal_pose": 7,
        "goal_relative_rot": 4,
        "goal_relative_rot_cam": 4,
        "ft_states": 52,       # 13 * 4 fingertips
        "ft_force_torques": 24,  # 6 * 4 fingertips
        "last_actions": 16,
        "gravity_vec": 3,
        "rot_dist": 1,
    }

    if mode == "adr":
        obs_dict.update({
            "dof_pos_randomized": 16,
            "object_pose_cam_randomized": 7,
            "goal_relative_rot_cam_randomized": 4,
            "cube_random_params": 3,      # scale, mass, friction
            "hand_random_params": 1,      # scale
            "stochastic_delay_params": 4,
            "affine_params": 8,
        })

    total = sum(obs_dict.values())
    logger.debug("Observation dimensions (%s mode): %d total", mode, total)
    return obs_dict


def get_state_dimensions(mode: str = "manual") -> int:
    """Get privileged critic state dimension.

    The critic receives all actor observations plus privileged information
    about the true simulation state and randomization parameters.

    Args:
        mode: "manual" or "adr".

    Returns:
        Total dimension of the critic state vector.
    """
    obs_dim = sum(get_obs_dimensions(mode).values())
    # Privileged information: ground truth state, DR params, forces
    privileged_dim = 216  # Approximate for DeXtreme
    return obs_dim + privileged_dim


def compute_reward(
    object_pos: torch.Tensor,
    object_rot: torch.Tensor,
    goal_pos: torch.Tensor,
    goal_rot: torch.Tensor,
    actions: torch.Tensor,
    prev_targets: torch.Tensor,
    cur_targets: torch.Tensor,
    dof_vel: torch.Tensor,
    reward_cfg: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute per-environment reward for the Allegro Hand task.

    The reward combines:
    - Distance to goal (position)
    - Rotation alignment with goal
    - Action magnitude penalty
    - Action smoothness penalty (delta between consecutive targets)
    - Velocity penalty
    - Bonus for reaching the goal rotation
    - Penalty for dropping the object

    Args:
        object_pos: Object position (num_envs, 3).
        object_rot: Object quaternion (num_envs, 4).
        goal_pos: Goal position (num_envs, 3).
        goal_rot: Goal quaternion (num_envs, 4).
        actions: Current actions (num_envs, num_actions).
        prev_targets: Previous action targets (num_envs, num_actions).
        cur_targets: Current action targets (num_envs, num_actions).
        dof_vel: Joint velocities (num_envs, num_dofs).
        reward_cfg: Reward scaling configuration.

    Returns:
        Tuple of (total_reward, reward_components) where reward_components
        is a dictionary of individual reward terms for logging.
    """
    dist_reward_scale = reward_cfg.get("dist_reward_scale", DIST_REWARD_SCALE)
    rot_reward_scale = reward_cfg.get("rot_reward_scale", ROT_REWARD_SCALE)
    action_penalty_scale = reward_cfg.get("action_penalty_scale", ACTION_PENALTY_SCALE)
    action_delta_scale = reward_cfg.get(
        "action_delta_penalty_scale", ACTION_DELTA_PENALTY_SCALE
    )
    velocity_penalty_scale = reward_cfg.get(
        "velocity_penalty_scale", VELOCITY_PENALTY_SCALE
    )
    reach_goal_bonus = reward_cfg.get("reach_goal_bonus", REACH_GOAL_BONUS)
    fall_distance = reward_cfg.get("fall_distance", FALL_DISTANCE)
    success_tolerance = reward_cfg.get("success_tolerance", SUCCESS_TOLERANCE)

    # Position distance reward
    pos_diff = object_pos - goal_pos
    pos_dist = torch.norm(pos_diff, dim=-1)
    dist_rew = dist_reward_scale * pos_dist

    # Rotation distance reward (quaternion distance)
    # Compute relative rotation angle
    quat_diff = _quat_mul(object_rot, _quat_conjugate(goal_rot))
    rot_dist = 2.0 * torch.asin(
        torch.clamp(torch.norm(quat_diff[:, :3], dim=-1), max=1.0)
    )
    rot_rew = rot_reward_scale / (torch.abs(rot_dist) + 0.1)

    # Action penalties
    action_penalty = action_penalty_scale * torch.sum(actions ** 2, dim=-1)
    action_delta = cur_targets - prev_targets
    action_delta_penalty = action_delta_scale * torch.sum(action_delta ** 2, dim=-1)

    # Velocity penalty
    vel_penalty = velocity_penalty_scale * torch.sum(
        (dof_vel / 4.0) ** 2, dim=-1
    )

    # Goal bonus
    goal_reached = rot_dist <= success_tolerance
    goal_bonus = torch.where(
        goal_reached,
        torch.full_like(rot_dist, reach_goal_bonus),
        torch.zeros_like(rot_dist),
    )

    # Fall penalty (object dropped)
    object_dropped = pos_dist > fall_distance
    fall_penalty = torch.where(
        object_dropped,
        torch.full_like(pos_dist, -reach_goal_bonus),
        torch.zeros_like(pos_dist),
    )

    total_reward = (
        dist_rew + rot_rew + action_penalty + action_delta_penalty
        + vel_penalty + goal_bonus + fall_penalty
    )

    components = {
        "dist_rew": dist_rew,
        "rot_rew": rot_rew,
        "action_penalty": action_penalty,
        "action_delta_penalty": action_delta_penalty,
        "vel_penalty": vel_penalty,
        "goal_bonus": goal_bonus,
        "fall_penalty": fall_penalty,
        "rot_dist": rot_dist,
    }

    return total_reward, components


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Quaternion multiplication (Hamilton product).

    Args:
        q1: First quaternion (N, 4) in [x, y, z, w] format.
        q2: Second quaternion (N, 4) in [x, y, z, w] format.

    Returns:
        Product quaternion (N, 4).
    """
    x1, y1, z1, w1 = q1.unbind(-1)
    x2, y2, z2, w2 = q2.unbind(-1)

    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2

    return torch.stack([x, y, z, w], dim=-1)


def _quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate (inverse for unit quaternions).

    Args:
        q: Quaternion (N, 4) in [x, y, z, w] format.

    Returns:
        Conjugate quaternion (N, 4).
    """
    return torch.cat([-q[:, :3], q[:, 3:]], dim=-1)
