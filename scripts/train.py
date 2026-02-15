#!/usr/bin/env python3
"""Train an RL policy with Domain Randomization (Manual DR or ADR).

This is the main entry point for training sim-to-real robust policies.
It supports both Manual Domain Randomization (fixed parameter ranges)
and Automatic Domain Randomization (ADR, adaptive ranges).

Usage:
    # Train with default Manual DR configuration
    python scripts/train.py --config config/default.yaml

    # Train with ADR (DeXtreme-style)
    python scripts/train.py --config config/default.yaml --experiment allegro_hand_adr

    # Train with Manual DR experiment config
    python scripts/train.py --config config/default.yaml --experiment allegro_hand_manual_dr

    # Resume from checkpoint
    python scripts/train.py --config config/default.yaml --checkpoint runs/exp/checkpoint.pth

    # Override specific parameters
    python scripts/train.py --config config/default.yaml --num-envs 4096 --max-epochs 5000

    # Show help
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.trainer import DRTrainer
from src.training.callbacks import DRTrainingCallback
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to base configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Experiment config name from config/experiments/ (e.g., allegro_hand_adr)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint for resuming training",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Override number of parallel environments",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Override maximum training epochs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=None,
        help="Run without visualization",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override sim device (e.g., cuda:0, cpu)",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        default=False,
        help="Enable Weights & Biases logging",
    )

    return parser.parse_args()


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Apply command-line overrides to the configuration.

    Args:
        cfg: Configuration dictionary.
        args: Parsed command-line arguments.

    Returns:
        Updated configuration dictionary.
    """
    if args.num_envs is not None:
        cfg["task"]["num_envs"] = args.num_envs
    if args.max_epochs is not None:
        cfg["training"]["max_epochs"] = args.max_epochs
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.headless is not None:
        cfg["task"]["headless"] = args.headless
    if args.device is not None:
        cfg["task"]["sim_device"] = args.device
        cfg["task"]["rl_device"] = args.device
    if args.wandb:
        cfg.setdefault("logging", {}).setdefault("wandb", {})["activate"] = True

    return cfg


def main() -> None:
    """Main training entry point."""
    args = parse_args()

    # Load configuration
    config_path = PROJECT_ROOT / args.config
    cfg = load_config(config_path, experiment=args.experiment)
    cfg = apply_overrides(cfg, args)

    mode = "ADR" if cfg.get("adr", {}).get("use_adr", False) else "Manual DR"
    logger.info("=" * 60)
    logger.info("Domain Randomization Training")
    logger.info("=" * 60)
    logger.info("Mode: %s", mode)
    logger.info("Task: %s", cfg["task"].get("name", "Unknown"))
    logger.info("Environments: %d", cfg["task"].get("num_envs", 0))
    logger.info("Max epochs: %d", cfg["training"].get("max_epochs", 0))
    logger.info("Device: %s", cfg["task"].get("sim_device", "cuda:0"))
    logger.info("=" * 60)

    # Create trainer
    trainer = DRTrainer(cfg)

    # Setup training components
    trainer.setup()

    # Load checkpoint if resuming
    if args.checkpoint is not None:
        trainer.load_checkpoint(args.checkpoint)
        logger.info("Resumed from checkpoint: %s", args.checkpoint)

    # Run training
    trainer.train()

    # Save final checkpoint
    trainer.save_checkpoint()

    logger.info("Training finished successfully!")


if __name__ == "__main__":
    main()
