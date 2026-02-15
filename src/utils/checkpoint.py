"""Checkpoint utilities with ADR state serialization.

Provides functions for saving and loading training checkpoints that
include the full ADR state (parameter ranges, performance queues,
tensor values). This enables training resumption with identical
randomization state.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)


def save_checkpoint_with_adr(
    path: str,
    epoch: int,
    model_state: Optional[Dict[str, Any]] = None,
    optimizer_state: Optional[Dict[str, Any]] = None,
    adr_state: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Save a training checkpoint with optional ADR state.

    The checkpoint includes the policy weights, optimizer state, ADR
    parameter ranges and queues, and the training configuration. This
    enables full training resumption including ADR state.

    Args:
        path: File path for the checkpoint.
        epoch: Current training epoch.
        model_state: Model state_dict.
        optimizer_state: Optimizer state_dict.
        adr_state: ADR environment state from ADRManager.get_env_state().
        config: Training configuration dictionary.
        extra: Additional data to include in the checkpoint.

    Returns:
        Path to the saved checkpoint.

    Example:
        >>> adr_state = adr_manager.get_env_state()
        >>> save_checkpoint_with_adr(
        ...     "runs/exp/checkpoint_001000.pth",
        ...     epoch=1000,
        ...     model_state=model.state_dict(),
        ...     adr_state=adr_state,
        ... )
    """
    checkpoint: Dict[str, Any] = {
        "epoch": epoch,
    }

    if model_state is not None:
        checkpoint["model_state_dict"] = model_state
    if optimizer_state is not None:
        checkpoint["optimizer_state_dict"] = optimizer_state
    if adr_state is not None:
        checkpoint["env_state"] = adr_state
    if config is not None:
        checkpoint["config"] = config
    if extra is not None:
        checkpoint.update(extra)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    logger.info("Checkpoint saved: %s (epoch %d)", path, epoch)
    return path


def load_checkpoint_with_adr(
    path: str,
    device: str = "cpu",
    load_adr: bool = True,
) -> Dict[str, Any]:
    """Load a training checkpoint with optional ADR state restoration.

    Args:
        path: Path to the checkpoint file.
        device: Device to map tensors to.
        load_adr: Whether to include ADR state in the returned dict.
            Set to False if you only need the model weights.

    Returns:
        Dictionary containing checkpoint data with keys:
            - epoch: Training epoch number
            - model_state_dict: Model weights (if saved)
            - optimizer_state_dict: Optimizer state (if saved)
            - env_state: ADR state (if saved and load_adr=True)
            - config: Training configuration (if saved)

    Example:
        >>> ckpt = load_checkpoint_with_adr("checkpoint.pth", device="cuda:0")
        >>> model.load_state_dict(ckpt["model_state_dict"])
        >>> if "env_state" in ckpt:
        ...     adr_manager.set_env_state(ckpt["env_state"])
    """
    checkpoint = torch.load(path, map_location=device)

    if not load_adr and "env_state" in checkpoint:
        del checkpoint["env_state"]
        logger.info("ADR state excluded from loaded checkpoint")

    epoch = checkpoint.get("epoch", 0)
    has_adr = "env_state" in checkpoint
    logger.info(
        "Checkpoint loaded: %s (epoch %d, ADR state: %s)",
        path,
        epoch,
        "yes" if has_adr else "no",
    )
    return checkpoint
