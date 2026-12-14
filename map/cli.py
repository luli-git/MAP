"""Command-line argument parsing for MAP."""

from __future__ import annotations

import argparse
import os
from typing import Sequence

import torch

from map.utils import get_hex_time


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for MAP model merging and evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "MAP: Low-compute Model Merging with Amortized Pareto Fronts "
            "via Quadratic Approximation."
        )
    )

    # Task arithmetic / backbone evaluation options
    task_group = parser.add_argument_group("Task arithmetic options")
    task_group.add_argument(
        "--data-location",
        type=str,
        default=os.path.expanduser("/data"),
        help="Root directory for evaluation datasets.",
    )
    task_group.add_argument(
        "--eval-datasets",
        default=None,
        type=_split_csv,
        help="Comma-separated datasets for evaluation, e.g. MNIST,EuroSAT.",
    )
    task_group.add_argument(
        "--train-dataset",
        default=None,
        type=_split_csv,
        help="Comma-separated dataset(s) to patch/train on.",
    )
    task_group.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="Experiment name (for organization purposes only).",
    )
    task_group.add_argument(
        "--results-db",
        type=str,
        default=None,
        help="Path to store results database; if omitted, results are not stored.",
    )
    task_group.add_argument(
        "--model",
        type=str,
        default="ViT-B-32",
        help="Backbone model architecture (e.g. RN50, ViT-B-32).",
    )
    task_group.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for evaluation/training.",
    )
    task_group.add_argument("--lr", type=float, default=0.001, help="Learning rate.")
    task_group.add_argument("--wd", type=float, default=0.1, help="Weight decay.")
    task_group.add_argument("--ls", type=float, default=0.0, help="Label smoothing.")
    task_group.add_argument(
        "--warmup_length",
        type=int,
        default=500,
        help="Number of learning rate warmup steps.",
    )
    task_group.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs.",
    )
    task_group.add_argument(
        "--load",
        type=_split_csv,
        default=None,
        help="Comma-separated classifier checkpoint path(s) to load.",
    )
    task_group.add_argument(
        "--save",
        type=str,
        default="/checkpoints/ViT-B-32",
        help="Directory containing task checkpoints / where merged checkpoints are saved.",
    )
    task_group.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for caching features and encoder.",
    )

    # Core MAP options
    map_group = parser.add_argument_group("MAP options")
    map_group.add_argument(
        "--method",
        type=str.lower,
        choices=["map", "nested", "bayesian"],
        default="nested",
        help="MAP method to run: 'map', 'nested', or 'bayesian'.",
    )
    map_group.add_argument(
        "--pretrained-checkpoint",
        type=str,
        default="/checkpoints/ViT-B-32/zeroshot.pt",
        help="Path to the pretrained zero-shot backbone checkpoint.",
    )
    map_group.add_argument(
        "--openclip-cachedir",
        type=str,
        default=".cache/open_clip",
        help="Directory for caching OpenCLIP models.",
    )
    map_group.add_argument(
        "--results-path",
        type=str,
        default="nested_experiments4",
        help="Directory for storing Pareto fronts, surrogate parameters, and logs.",
    )
    map_group.add_argument(
        "--points",
        "--point",
        dest="points",
        type=int,
        default=None,
        help=(
            "Number of sampled scaling points used to fit the quadratic surrogate "
            "(defaults to (d + 1) * (d + 2) for MAP and 20 per stage for nested MAP)."
        ),
    )
    map_group.add_argument(
        "--metric-type",
        type=str.lower,
        choices=["accuracy", "loss"],
        default="accuracy",
        help="Metric to optimize ('accuracy' or 'loss').",
    )
    map_group.add_argument(
        "--exp-id",
        type=str,
        default=None,
        help="Experiment ID for logging (defaults to a hex timestamp).",
    )
    map_group.add_argument(
        "--zeroshot-eval-datasets",
        nargs="+",
        default=["SUN397Val", "CarsVal", "DTDVal", "SVHNVal"],
        help="Space-separated list of datasets for zero-shot evaluation.",
    )
    map_group.add_argument(
        "--zeroshot-merge-models",
        nargs="+",
        default=["SUN397Val", "CarsVal", "DTDVal", "SVHNVal"],
        help="Space-separated list of task models to merge.",
    )

    # Nested MAP options
    nested_group = parser.add_argument_group("Nested merging options")
    nested_group.add_argument(
        "--preference",
        type=str,
        default="configs/example_preference.yaml",
        help="Path to a YAML/JSON preference weights file for nested merging.",
    )
    nested_group.add_argument(
        "--single-task-accuracy",
        type=str,
        default=None,
        help=(
            "Optional path to a YAML/JSON mapping of task names to single-task "
            "validation accuracies (used to choose merge order in nested MAP; "
            "overrides built-in defaults for the 8 standard ViT-B-32 datasets)."
        ),
    )

    # Bayesian MAP options
    bayes_group = parser.add_argument_group("Bayesian MAP options")
    bayes_group.add_argument(
        "--bayes-iter",
        type=int,
        default=3,
        help="Total number of Bayesian MAP stages (initial + updates).",
    )
    bayes_group.add_argument(
        "--bayes-update-pts",
        type=int,
        default=10,
        help="Number of new points sampled per Bayesian update iteration.",
    )
    bayes_group.add_argument(
        "--bayes-initial-pts",
        type=int,
        default=None,
        help=(
            "Number of initial points sampled before Bayesian updates "
            "(defaults to max(15, (d + 1) * (d + 2) // 2 + 1))."
        ),
    )

    parsed_args = parser.parse_args(argv)
    if parsed_args.exp_id is None:
        parsed_args.exp_id = get_hex_time()
    parsed_args.device = "cuda" if torch.cuda.is_available() else "cpu"

    if parsed_args.load is not None and len(parsed_args.load) == 1:
        parsed_args.load = parsed_args.load[0]

    return parsed_args
