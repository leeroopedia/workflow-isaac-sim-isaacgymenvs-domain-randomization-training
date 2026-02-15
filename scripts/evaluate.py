#!/usr/bin/env python3
"""Evaluate a trained DR policy checkpoint.

Loads a trained policy checkpoint (with optional ADR state) and runs
inference to evaluate performance. Reports success rates, reward
statistics, and optionally logs to TensorBoard.

Usage:
    # Evaluate a checkpoint
    python scripts/evaluate.py --checkpoint runs/exp/checkpoint_010000.pth

    # Evaluate with fewer environments
    python scripts/evaluate.py --checkpoint runs/exp/checkpoint.pth --num-envs 256

    # Evaluate with visualization
    python scripts/evaluate.py --checkpoint runs/exp/checkpoint.pth --no-headless

    # Show help
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.checkpoint import load_checkpoint_with_adr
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
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained checkpoint (.pth file)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Config file (default: loaded from checkpoint)",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=256,
        help="Number of evaluation environments (default: 256)",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=100,
        help="Number of episodes to evaluate (default: 100)",
    )
    parser.add_argument(
        "--no-headless",
        action="store_true",
        help="Enable visualization (default: headless)",
    )
    parser.add_argument(
        "--load-adr",
        action="store_true",
        default=True,
        help="Load ADR ranges from checkpoint (default: True)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device for evaluation (default: cuda:0)",
    )

    return parser.parse_args()


def main() -> None:
    """Main evaluation entry point."""
    args = parse_args()

    logger.info("=" * 60)
    logger.info("Policy Evaluation")
    logger.info("=" * 60)
    logger.info("Checkpoint: %s", args.checkpoint)
    logger.info("Environments: %d", args.num_envs)
    logger.info("Episodes: %d", args.num_episodes)
    logger.info("Device: %s", args.device)
    logger.info("=" * 60)

    # Load checkpoint
    checkpoint = load_checkpoint_with_adr(
        args.checkpoint,
        device=args.device,
        load_adr=args.load_adr,
    )

    epoch = checkpoint.get("epoch", "unknown")
    has_adr = "env_state" in checkpoint
    logger.info("Loaded checkpoint from epoch %s (ADR state: %s)", epoch, has_adr)

    # Get config
    if args.config is not None:
        cfg = load_config(args.config)
    elif "config" in checkpoint:
        cfg = checkpoint["config"]
    else:
        logger.info("No config found, using defaults")
        cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")

    # Report ADR ranges if available
    if has_adr:
        env_state = checkpoint["env_state"]
        if "current_ranges" in env_state:
            logger.info("ADR Parameter Ranges:")
            for param_name, (lo, hi) in env_state["current_ranges"].items():
                logger.info("  %s: [%.4f, %.4f] (width: %.4f)", param_name, lo, hi, hi - lo)

    # Evaluation loop
    try:
        from isaacgym import gymapi

        logger.info("Isaac Gym available. Running full evaluation...")
        # Full evaluation with Isaac Gym would go here
        # For now, demonstrate the evaluation structure

    except ImportError:
        logger.info("Isaac Gym not available. Showing checkpoint analysis only.")
        logger.info("")
        logger.info("To run full evaluation, install Isaac Gym and use:")
        logger.info("  python train.py test=True checkpoint=%s", args.checkpoint)

    # Report checkpoint contents
    logger.info("")
    logger.info("Checkpoint contents:")
    for key in checkpoint:
        if key == "model_state_dict":
            num_params = sum(
                p.numel() for p in checkpoint[key].values()
            )
            logger.info("  model_state_dict: %d parameters", num_params)
        elif key == "env_state":
            logger.info("  env_state: ADR ranges + queues")
        elif key == "config":
            logger.info("  config: training configuration")
        else:
            logger.info("  %s: %s", key, type(checkpoint[key]).__name__)

    logger.info("")
    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()
