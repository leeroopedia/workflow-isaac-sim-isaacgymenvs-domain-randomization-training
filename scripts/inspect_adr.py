#!/usr/bin/env python3
"""Inspect ADR state from a training checkpoint.

Loads a checkpoint and displays the current ADR parameter ranges,
performance queue statistics, and entropy (nats per dimension).
Useful for monitoring ADR progression during long training runs.

Usage:
    # Inspect ADR state from a checkpoint
    python scripts/inspect_adr.py --checkpoint runs/exp/checkpoint_010000.pth

    # Compare two checkpoints
    python scripts/inspect_adr.py --checkpoint runs/exp/checkpoint_001000.pth \
                                   --compare runs/exp/checkpoint_010000.pth

    # Show help
    python scripts/inspect_adr.py --help
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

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
        help="Path to checkpoint file",
    )
    parser.add_argument(
        "--compare",
        type=str,
        default=None,
        help="Optional second checkpoint to compare against",
    )

    return parser.parse_args()


def display_adr_state(env_state: Dict, label: str = "") -> None:
    """Display ADR state information.

    Args:
        env_state: ADR environment state dictionary.
        label: Optional label for the display header.
    """
    header = f"ADR State{f' ({label})' if label else ''}"
    logger.info("")
    logger.info("=" * 60)
    logger.info(header)
    logger.info("=" * 60)

    if "current_ranges" not in env_state:
        logger.info("No ADR ranges found in checkpoint")
        return

    ranges = env_state["current_ranges"]
    logger.info("")
    logger.info("%-30s  %10s  %10s  %10s", "Parameter", "Low", "High", "Width")
    logger.info("-" * 64)

    total_nats = 0.0
    for param_name, (lo, hi) in sorted(ranges.items()):
        width = hi - lo
        logger.info("%-30s  %10.4f  %10.4f  %10.4f", param_name, lo, hi, width)
        if width > 0:
            total_nats += np.log(width)

    num_params = len(ranges)
    nats_per_dim = total_nats / max(num_params, 1)
    logger.info("-" * 64)
    logger.info("Total parameters: %d", num_params)
    logger.info("Nats per dimension: %.4f", nats_per_dim)

    # Queue statistics
    if "objective_queues" in env_state:
        queues = env_state["objective_queues"]
        non_empty = [q for q in queues if len(q) > 0]
        logger.info("")
        logger.info("Performance Queues:")
        logger.info("  Total queues: %d", len(queues))
        logger.info("  Non-empty: %d", len(non_empty))
        if non_empty:
            all_values = [v for q in non_empty for v in q]
            logger.info("  Mean performance: %.2f", np.mean(all_values))
            logger.info("  Std performance: %.2f", np.std(all_values))

    if "rollout_perf" in env_state:
        logger.info("  Rollout performance (EMA): %.2f", env_state["rollout_perf"])


def main() -> None:
    """Main inspection entry point."""
    args = parse_args()

    # Load primary checkpoint
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    epoch = ckpt.get("epoch", "unknown")
    logger.info("Loaded checkpoint: %s (epoch %s)", args.checkpoint, epoch)

    if "env_state" not in ckpt:
        logger.info("No ADR state found in checkpoint. This may be a Manual DR checkpoint.")
        return

    display_adr_state(ckpt["env_state"], label=f"epoch {epoch}")

    # Compare with second checkpoint if provided
    if args.compare is not None:
        ckpt2 = torch.load(args.compare, map_location="cpu")
        epoch2 = ckpt2.get("epoch", "unknown")

        if "env_state" not in ckpt2:
            logger.info("No ADR state in comparison checkpoint")
            return

        display_adr_state(ckpt2["env_state"], label=f"epoch {epoch2}")

        # Show diffs
        ranges1 = ckpt["env_state"].get("current_ranges", {})
        ranges2 = ckpt2["env_state"].get("current_ranges", {})

        logger.info("")
        logger.info("=" * 60)
        logger.info("Range Changes (epoch %s -> %s)", epoch, epoch2)
        logger.info("=" * 60)
        logger.info("%-30s  %10s  %10s", "Parameter", "Width Change", "Direction")
        logger.info("-" * 54)

        for param_name in sorted(set(ranges1.keys()) | set(ranges2.keys())):
            if param_name in ranges1 and param_name in ranges2:
                w1 = ranges1[param_name][1] - ranges1[param_name][0]
                w2 = ranges2[param_name][1] - ranges2[param_name][0]
                delta = w2 - w1
                direction = "expanded" if delta > 0 else "contracted" if delta < 0 else "unchanged"
                logger.info("%-30s  %+10.4f  %10s", param_name, delta, direction)

    logger.info("")
    logger.info("Inspection complete!")


if __name__ == "__main__":
    main()
