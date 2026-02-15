"""Core domain randomization engine.

Provides functions for generating random samples from configured distributions
and applying them to simulation parameters. Supports uniform, loguniform, and
gaussian distributions with additive or scaling operations and optional
linear/constant scheduling.

This module is the heart of the DR framework. It handles:
- Random sample generation with configurable distributions
- Applying samples to Isaac Gym simulation properties
- Bucketing for material property quantization (PhysX limit: 64K buckets)
- Schedule-based interpolation for gradual randomization onset

Reference: IsaacGymEnvs dr_utils.py
"""

import logging
from bisect import bisect
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


def get_property_setter_map(gym: Any) -> Dict[str, Callable]:
    """Map property names to Isaac Gym setter methods.

    Args:
        gym: Isaac Gym API instance.

    Returns:
        Dictionary mapping property category names to their setter functions.
    """
    return {
        "dof_properties": gym.set_actor_dof_properties,
        "tendon_properties": gym.set_actor_tendon_properties,
        "rigid_body_properties": gym.set_actor_rigid_body_properties,
        "rigid_shape_properties": gym.set_actor_rigid_shape_properties,
        "sim_params": gym.set_sim_params,
    }


def get_property_getter_map(gym: Any) -> Dict[str, Callable]:
    """Map property names to Isaac Gym getter methods.

    Args:
        gym: Isaac Gym API instance.

    Returns:
        Dictionary mapping property category names to their getter functions.
    """
    return {
        "dof_properties": gym.get_actor_dof_properties,
        "tendon_properties": gym.get_actor_tendon_properties,
        "rigid_body_properties": gym.get_actor_rigid_body_properties,
        "rigid_shape_properties": gym.get_actor_rigid_shape_properties,
        "sim_params": gym.get_sim_params,
    }


def get_default_setter_args(gym: Any) -> Dict[str, List]:
    """Get default extra arguments for property setter methods.

    Args:
        gym: Isaac Gym API instance.

    Returns:
        Dictionary mapping property names to their default setter args.
        For rigid_body_properties, includes [True] to recompute inertia.
    """
    return {
        "dof_properties": [],
        "tendon_properties": [],
        "rigid_body_properties": [True],
        "rigid_shape_properties": [],
        "sim_params": [],
    }


def generate_random_samples(
    attr_randomization_params: Dict[str, Any],
    shape: Union[int, Tuple[int, ...]],
    curr_gym_step_count: int,
    extern_sample: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate random samples from the configured distribution.

    Supports three distributions (uniform, loguniform, gaussian) with
    two operations (additive, scaling) and optional scheduling (linear,
    constant) that interpolates randomization strength over training.

    Args:
        attr_randomization_params: Dictionary containing:
            - range: [a, b] distribution parameters
            - distribution: "uniform", "loguniform", or "gaussian"
            - operation: "additive" or "scaling"
            - schedule (optional): "linear" or "constant"
            - schedule_steps (optional): number of steps for schedule
        shape: Shape of the sample array to generate.
        curr_gym_step_count: Current simulation step for scheduling.
        extern_sample: Optional externally provided sample to apply
            scheduling to (bypasses distribution sampling).

    Returns:
        Numpy array of random samples with the requested shape.

    Example:
        >>> params = {"range": [0.5, 1.5], "distribution": "uniform",
        ...           "operation": "scaling"}
        >>> samples = generate_random_samples(params, (100,), 1000)
    """
    rand_range = attr_randomization_params["range"]
    distribution = attr_randomization_params["distribution"]
    operation = attr_randomization_params["operation"]

    sched_type = attr_randomization_params.get("schedule", None)
    sched_step = attr_randomization_params.get("schedule_steps", None)

    # Compute schedule scaling factor
    if sched_type == "linear":
        sched_scaling = (1.0 / sched_step) * min(curr_gym_step_count, sched_step)
    elif sched_type == "constant":
        sched_scaling = 0.0 if curr_gym_step_count < sched_step else 1.0
    else:
        sched_scaling = 1.0

    # Apply scheduling to external sample if provided
    if extern_sample is not None:
        sample = extern_sample
        if operation == "additive":
            sample *= sched_scaling
        elif operation == "scaling":
            sample = sample * sched_scaling + 1.0 * (1.0 - sched_scaling)
        return sample

    # Generate samples from the configured distribution
    if distribution == "gaussian":
        mu, var = rand_range
        if operation == "additive":
            mu *= sched_scaling
            var *= sched_scaling
        elif operation == "scaling":
            var = var * sched_scaling
            mu = mu * sched_scaling + 1.0 * (1.0 - sched_scaling)
        sample = np.random.normal(mu, var, shape)

    elif distribution == "loguniform":
        lo, hi = rand_range
        if operation == "additive":
            lo *= sched_scaling
            hi *= sched_scaling
        elif operation == "scaling":
            lo = lo * sched_scaling + 1.0 * (1.0 - sched_scaling)
            hi = hi * sched_scaling + 1.0 * (1.0 - sched_scaling)
        sample = np.exp(np.random.uniform(np.log(lo), np.log(hi), shape))

    elif distribution == "uniform":
        lo, hi = rand_range
        if operation == "additive":
            lo *= sched_scaling
            hi *= sched_scaling
        elif operation == "scaling":
            lo = lo * sched_scaling + 1.0 * (1.0 - sched_scaling)
            hi = hi * sched_scaling + 1.0 * (1.0 - sched_scaling)
        sample = np.random.uniform(lo, hi, shape)

    else:
        raise ValueError(
            f"Unknown distribution: {distribution}. "
            "Expected 'uniform', 'loguniform', or 'gaussian'."
        )

    return sample


def get_bucketed_val(
    new_prop_val: float,
    attr_randomization_params: Dict[str, Any],
) -> float:
    """Quantize a property value into discrete buckets.

    Material properties in PhysX are limited to 64K unique combinations.
    This function maps continuous values to discrete buckets to respect
    that limit.

    Args:
        new_prop_val: The continuous property value to quantize.
        attr_randomization_params: Dictionary with 'range', 'distribution',
            and 'num_buckets' keys.

    Returns:
        The quantized bucket value closest to (but not exceeding) new_prop_val.
    """
    if attr_randomization_params["distribution"] == "uniform":
        lo = attr_randomization_params["range"][0]
        hi = attr_randomization_params["range"][1]
    else:
        # For gaussian, set bucket range to +/- 2 stddev from mean
        mean = attr_randomization_params["range"][0]
        stddev = np.sqrt(attr_randomization_params["range"][1])
        lo = mean - 2 * stddev
        hi = mean + 2 * stddev

    num_buckets = attr_randomization_params["num_buckets"]
    buckets = [(hi - lo) * i / num_buckets + lo for i in range(num_buckets)]
    return buckets[bisect(buckets, new_prop_val) - 1]


def apply_random_samples(
    prop: Any,
    og_prop: Any,
    attr: str,
    attr_randomization_params: Dict[str, Any],
    curr_gym_step_count: int,
    extern_sample: Optional[np.ndarray] = None,
    bucketing_randomization_params: Optional[Dict[str, Any]] = None,
) -> None:
    """Apply randomization samples to a simulation property.

    Handles three property types:
    1. SimParams objects (e.g., gravity)
    2. Numpy structured arrays (e.g., dof_properties, rigid_shape_properties)
    3. Generic objects with settable attributes

    Args:
        prop: The property object to randomize.
        og_prop: The original (unrandomized) property for relative operations.
        attr: The specific attribute name to randomize (e.g., "damping", "mass").
        attr_randomization_params: Randomization configuration dict.
        curr_gym_step_count: Current simulation step for scheduling.
        extern_sample: Optional externally provided sample.
        bucketing_randomization_params: Optional separate bucketing params.
    """
    try:
        from isaacgym import gymapi

        is_sim_params = isinstance(prop, gymapi.SimParams)
    except ImportError:
        is_sim_params = False

    if is_sim_params:
        if attr == "gravity":
            sample = generate_random_samples(
                attr_randomization_params, 3, curr_gym_step_count
            )
            if attr_randomization_params["operation"] == "scaling":
                prop.gravity.x = og_prop["gravity"].x * sample[0]
                prop.gravity.y = og_prop["gravity"].y * sample[1]
                prop.gravity.z = og_prop["gravity"].z * sample[2]
            elif attr_randomization_params["operation"] == "additive":
                prop.gravity.x = og_prop["gravity"].x + sample[0]
                prop.gravity.y = og_prop["gravity"].y + sample[1]
                prop.gravity.z = og_prop["gravity"].z + sample[2]

        elif attr == "rest_offset":
            sample = generate_random_samples(
                attr_randomization_params, 1, curr_gym_step_count
            )
            prop.physx.rest_offset = sample

    elif isinstance(prop, np.ndarray):
        sample = generate_random_samples(
            attr_randomization_params,
            prop[attr].shape,
            curr_gym_step_count,
            extern_sample,
        )

        if attr_randomization_params["operation"] == "scaling":
            new_prop_val = og_prop[attr] * sample
        elif attr_randomization_params["operation"] == "additive":
            new_prop_val = og_prop[attr] + sample

        if (
            "num_buckets" in attr_randomization_params
            and attr_randomization_params["num_buckets"] > 0
        ):
            new_prop_val = get_bucketed_val(new_prop_val, attr_randomization_params)

        prop[attr] = new_prop_val

    else:
        sample = generate_random_samples(
            attr_randomization_params, 1, curr_gym_step_count, extern_sample
        )
        cur_attr_val = og_prop[attr]

        if attr_randomization_params["operation"] == "scaling":
            new_prop_val = cur_attr_val * sample
        elif attr_randomization_params["operation"] == "additive":
            new_prop_val = cur_attr_val + sample

        if (
            "num_buckets" in attr_randomization_params
            and attr_randomization_params["num_buckets"] > 0
        ):
            if bucketing_randomization_params is None:
                new_prop_val = get_bucketed_val(
                    new_prop_val, attr_randomization_params
                )
            else:
                new_prop_val = get_bucketed_val(
                    new_prop_val, bucketing_randomization_params
                )

        setattr(prop, attr, new_prop_val)


def check_buckets(
    gym: Any,
    envs: List[Any],
    dr_params: Dict[str, Any],
) -> None:
    """Validate that total material bucket count is within PhysX limits.

    PhysX supports at most 64K unique material combinations. This function
    checks the configured bucketing and shape counts to ensure they stay
    within that limit.

    Args:
        gym: Isaac Gym API instance.
        envs: List of environment handles.
        dr_params: Domain randomization parameter dictionary.

    Raises:
        AssertionError: If bucket count exceeds 64K or shapes exceed
            material limit without explicit bucketing.
    """
    total_num_buckets = 0
    for actor, actor_properties in dr_params.get("actor_params", {}).items():
        cur_num_buckets = 0

        if "rigid_shape_properties" in actor_properties:
            prop_attrs = actor_properties["rigid_shape_properties"]
            if "restitution" in prop_attrs and "num_buckets" in prop_attrs["restitution"]:
                cur_num_buckets = prop_attrs["restitution"]["num_buckets"]
            if "friction" in prop_attrs and "num_buckets" in prop_attrs["friction"]:
                if cur_num_buckets > 0:
                    cur_num_buckets *= prop_attrs["friction"]["num_buckets"]
                else:
                    cur_num_buckets = prop_attrs["friction"]["num_buckets"]
            total_num_buckets += cur_num_buckets

    assert total_num_buckets <= 64000, (
        f"Explicit material bucketing exceeds 64K limit: "
        f"{total_num_buckets} specified buckets"
    )

    shape_ct = 0
    for env in envs:
        for i in range(gym.get_actor_count(env)):
            actor_handle = gym.get_actor_handle(env, i)
            actor_name = gym.get_actor_name(env, actor_handle)
            if (
                actor_name in dr_params.get("actor_params", {})
                and "rigid_shape_properties"
                in dr_params["actor_params"][actor_name]
            ):
                shape_ct += gym.get_actor_rigid_shape_count(env, actor_handle)

    assert shape_ct <= 64000 or total_num_buckets > 0, (
        "Explicit material bucketing is not used but the total number of shapes "
        "exceeds the material limit. Please specify bucketing to limit material count."
    )
    logger.debug(
        "Bucket check passed: %d buckets, %d shapes", total_num_buckets, shape_ct
    )
