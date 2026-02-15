"""Training callbacks for DR/ADR monitoring and logging.

Provides callback classes that hook into the rl_games training loop
to log ADR metrics, randomization statistics, and training progress.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


class DRTrainingCallback:
    """Callback for logging domain randomization metrics during training.

    Logs ADR range evolution, performance metrics, randomization
    statistics, and training progress to TensorBoard and/or W&B.

    Args:
        adr_manager: Optional ADRManager instance for ADR metric logging.
        log_frequency: How often (in epochs) to log detailed metrics.
        use_wandb: Whether to also log to Weights & Biases.
    """

    def __init__(
        self,
        adr_manager: Optional[Any] = None,
        log_frequency: int = 10,
        use_wandb: bool = False,
    ) -> None:
        self.adr_manager = adr_manager
        self.log_frequency = log_frequency
        self.use_wandb = use_wandb
        self.writer = None

    def on_train_begin(self, log_dir: str) -> None:
        """Called at the start of training.

        Args:
            log_dir: Directory for TensorBoard logs.
        """
        try:
            from tensorboardX import SummaryWriter
            self.writer = SummaryWriter(log_dir)
            logger.info("TensorBoard logging to: %s", log_dir)
        except ImportError:
            logger.warning("tensorboardX not available, skipping TensorBoard logging")

        if self.use_wandb:
            try:
                import wandb
                logger.info("W&B logging enabled")
            except ImportError:
                logger.warning("wandb not available")
                self.use_wandb = False

    def on_epoch_end(
        self,
        epoch: int,
        metrics: Dict[str, float],
        adr_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called at the end of each training epoch.

        Args:
            epoch: Current epoch number.
            metrics: Training metrics (rewards, losses, etc.).
            adr_metrics: Optional ADR-specific metrics from adr_update().
        """
        if epoch % self.log_frequency != 0:
            return

        # Log training metrics
        if self.writer is not None:
            for key, value in metrics.items():
                self.writer.add_scalar(f"Training/{key}", value, epoch)

        # Log ADR metrics
        if adr_metrics and self.writer is not None:
            for key, value in adr_metrics.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(f"ADR/{key}", value, epoch)

        # Log ADR ranges
        if self.adr_manager is not None and self.writer is not None:
            ranges = self.adr_manager.get_current_ranges()
            for param_name, (lo, hi) in ranges.items():
                self.writer.add_scalar(f"ADR_Range/{param_name}/lo", lo, epoch)
                self.writer.add_scalar(f"ADR_Range/{param_name}/hi", hi, epoch)
                self.writer.add_scalar(
                    f"ADR_Range/{param_name}/width", hi - lo, epoch
                )

        # W&B logging
        if self.use_wandb:
            try:
                import wandb
                log_dict = {f"train/{k}": v for k, v in metrics.items()}
                if adr_metrics:
                    log_dict.update(
                        {
                            f"adr/{k}": v
                            for k, v in adr_metrics.items()
                            if isinstance(v, (int, float))
                        }
                    )
                wandb.log(log_dict, step=epoch)
            except Exception as e:
                logger.debug("W&B logging failed: %s", e)

    def on_train_end(self) -> None:
        """Called at the end of training."""
        if self.writer is not None:
            self.writer.close()
            logger.info("TensorBoard writer closed")

    def log_randomization_stats(
        self,
        epoch: int,
        dr_params: Dict[str, Any],
    ) -> None:
        """Log current randomization parameter statistics.

        Args:
            epoch: Current epoch number.
            dr_params: Current domain randomization parameters.
        """
        if self.writer is None:
            return

        for group_name in ["sim_params", "actor_params"]:
            if group_name not in dr_params:
                continue

            group = dr_params[group_name]
            if group_name == "actor_params":
                for actor_name, actor_params in group.items():
                    for prop_name, prop_attrs in actor_params.items():
                        if not isinstance(prop_attrs, dict):
                            continue
                        for attr_name, attr_params in prop_attrs.items():
                            if not isinstance(attr_params, dict) or "range" not in attr_params:
                                continue
                            lo, hi = attr_params["range"]
                            tag = f"DR/{actor_name}/{prop_name}/{attr_name}"
                            self.writer.add_scalar(f"{tag}/lo", lo, epoch)
                            self.writer.add_scalar(f"{tag}/hi", hi, epoch)
