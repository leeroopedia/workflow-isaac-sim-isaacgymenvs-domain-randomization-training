"""Configuration loading and merging utilities.

Provides functions for loading YAML configs and merging experiment-specific
overrides with the default configuration.
"""

import copy
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

logger = logging.getLogger(__name__)


def load_config(
    config_path: Union[str, Path],
    experiment: Optional[str] = None,
) -> Dict[str, Any]:
    """Load configuration from YAML file with optional experiment overrides.

    Args:
        config_path: Path to the base configuration YAML file.
        experiment: Optional experiment name. If provided, loads the
            corresponding experiment config from config/experiments/
            and merges it with the base config.

    Returns:
        Merged configuration dictionary.

    Example:
        >>> cfg = load_config("config/default.yaml")
        >>> cfg = load_config("config/default.yaml", experiment="allegro_hand_adr")
    """
    config_path = Path(config_path)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    logger.info("Loaded base config: %s", config_path)

    if experiment is not None:
        exp_path = config_path.parent / "experiments" / f"{experiment}.yaml"
        if exp_path.exists():
            with open(exp_path) as f:
                exp_cfg = yaml.safe_load(f)
            cfg = merge_configs(cfg, exp_cfg)
            logger.info("Merged experiment config: %s", exp_path)
        else:
            logger.warning("Experiment config not found: %s", exp_path)

    return cfg


def merge_configs(
    base: Dict[str, Any],
    override: Dict[str, Any],
) -> Dict[str, Any]:
    """Deep merge override config into base config.

    Values in override replace values in base. Nested dictionaries
    are merged recursively. Non-dict values in override completely
    replace the corresponding base values.

    Args:
        base: Base configuration dictionary.
        override: Override configuration dictionary.

    Returns:
        New dictionary with merged configuration.

    Example:
        >>> base = {"a": 1, "b": {"c": 2, "d": 3}}
        >>> override = {"b": {"c": 10}, "e": 5}
        >>> merge_configs(base, override)
        {"a": 1, "b": {"c": 10, "d": 3}, "e": 5}
    """
    result = copy.deepcopy(base)

    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = copy.deepcopy(value)

    return result
