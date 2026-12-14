"""Task-vector model merging utilities."""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any, Sequence

import torch


def _import_task_vector():
    try:
        from task_vectors.src.task_vectors import TaskVector
    except ImportError as exc:
        raise ImportError(
            "The `task_vectors` repository is required for model merging. "
            "Clone it into the project root with: "
            "`git clone https://github.com/mlfoundations/task_vectors`"
        ) from exc
    return TaskVector


def tv_merge_to_pretrain(
    pretrained_model: torch.nn.Module,
    vector: dict[str, torch.Tensor],
    scaling_coef: float = 1.0,
) -> torch.nn.Module:
    """Apply a scaled task vector state dict to a pretrained model in-place."""
    with torch.no_grad():
        new_state_dict: dict[str, torch.Tensor] = {}
        pretrained_state_dict = pretrained_model.state_dict()
        for key in pretrained_state_dict:
            if key not in vector:
                print(
                    f"Warning: key {key} is present in the pretrained state dict "
                    "but not in the task vector."
                )
                continue
            new_state_dict[key] = (
                pretrained_state_dict[key] + scaling_coef * vector[key]
            )
    pretrained_model.load_state_dict(new_state_dict, strict=False)
    return pretrained_model


def get_merged_model_from_vectors(
    vectors: Sequence[dict[str, torch.Tensor]],
    pretrained_model: torch.nn.Module,
    scaling: Sequence[float],
    save_merged_model_dir: str | None = None,
) -> Any:
    """Merge precomputed task vectors with scaling factors onto a pretrained model.

    Args:
        vectors: Sequence of task vector state dicts.
        pretrained_model: Loaded pretrained backbone model.
        scaling: Scaling coefficient for each task vector.
        save_merged_model_dir: Optional directory to save ``finetuned.pt``.
    """
    TaskVector = _import_task_vector()
    task_vectors = [
        TaskVector(vector=vector).scale(scale)
        for vector, scale in zip(vectors, scaling)
    ]
    task_vector_sum = sum(task_vectors)
    image_encoder = tv_merge_to_pretrain(
        deepcopy(pretrained_model), task_vector_sum.vector, scaling_coef=1.0
    )
    if save_merged_model_dir:
        os.makedirs(save_merged_model_dir, exist_ok=True)
        ft_path = os.path.join(save_merged_model_dir, "finetuned.pt")
        image_encoder.save(ft_path)
    return image_encoder


def get_merged_model(
    pretrained_checkpoint: str,
    finetuned_checkpoints: Sequence[str],
    scaling: Sequence[float],
    save_merged_model_dir: str | None = None,
) -> Any:
    """Load task vectors from checkpoints, merge them with ``scaling``, and apply.

    Args:
        pretrained_checkpoint: Path to the pretrained backbone checkpoint.
        finetuned_checkpoints: Paths to the task-specific finetuned checkpoints.
        scaling: Scaling coefficient for each task checkpoint.
        save_merged_model_dir: Optional directory to save ``finetuned.pt``.
    """
    TaskVector = _import_task_vector()
    task_vectors = [
        TaskVector(pretrained_checkpoint, ft).scale(scale)
        for ft, scale in zip(finetuned_checkpoints, scaling)
    ]
    task_vector_sum = sum(task_vectors)
    image_encoder = task_vector_sum.apply_to(pretrained_checkpoint, scaling_coef=1.0)
    if save_merged_model_dir:
        os.makedirs(save_merged_model_dir, exist_ok=True)
        ft_path = os.path.join(save_merged_model_dir, "finetuned.pt")
        image_encoder.save(ft_path)
    return image_encoder
