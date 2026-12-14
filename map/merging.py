"""Task-vector model merging utilities."""

from __future__ import annotations

import functools
import operator
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Sequence

import torch


def ensure_task_vectors_on_path(
    search_roots: Sequence[str | os.PathLike[str]] | None = None,
) -> Path | None:
    """Add the cloned ``task_vectors`` directory to ``sys.path`` if present.

    Upstream ``mlfoundations/task_vectors`` uses internal ``from src...`` imports,
    so ``<root>/task_vectors`` must be on ``sys.path`` for those imports to resolve.
    By default, checks ``Path.cwd()`` first and then the repository root.
    """
    if search_roots is None:
        repo_root = Path(__file__).resolve().parent.parent
        roots = [Path.cwd(), repo_root]
    else:
        roots = [Path(root) for root in search_roots]

    found: Path | None = None
    for root in roots:
        candidate = root / "task_vectors"
        if candidate.is_dir():
            found = candidate
            for path_entry in (str(candidate), str(candidate.parent)):
                if path_entry not in sys.path:
                    sys.path.insert(0, path_entry)
            break
    return found


def _import_task_vector():
    tv_dir = ensure_task_vectors_on_path()
    try:
        from task_vectors.src.task_vectors import TaskVector
    except ImportError as exc:
        if tv_dir is None or exc.name == "task_vectors":
            raise ImportError(
                "The `task_vectors` repository is required for model merging. "
                "Clone it into the project root with: "
                "`git clone https://github.com/mlfoundations/task_vectors` "
                f"(original error: {exc})"
            ) from exc
        raise ImportError(
            f"Failed to import `TaskVector` from `{tv_dir}`: {exc}"
        ) from exc
    return TaskVector


def scale_task_vector(task_vector: Any, scale: float, task_vector_cls: Any = None) -> Any:
    """Return a new ``TaskVector`` with every tensor in ``.vector`` scaled by ``scale``."""
    cls = task_vector_cls if task_vector_cls is not None else type(task_vector)
    scaled_dict = {
        key: value * float(scale) for key, value in task_vector.vector.items()
    }
    return cls(vector=scaled_dict)


def sum_task_vectors(task_vectors: Sequence[Any]) -> Any:
    """Sum a non-empty sequence of ``TaskVector`` objects."""
    if not task_vectors:
        raise ValueError("task_vectors must be a non-empty sequence.")
    return functools.reduce(operator.add, task_vectors)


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
        scale_task_vector(TaskVector(vector=vector), scale, task_vector_cls=TaskVector)
        for vector, scale in zip(vectors, scaling)
    ]
    task_vector_sum = sum_task_vectors(task_vectors)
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
        scale_task_vector(
            TaskVector(pretrained_checkpoint, ft), scale, task_vector_cls=TaskVector
        )
        for ft, scale in zip(finetuned_checkpoints, scaling)
    ]
    task_vector_sum = sum_task_vectors(task_vectors)
    image_encoder = task_vector_sum.apply_to(pretrained_checkpoint, scaling_coef=1.0)
    if save_merged_model_dir:
        os.makedirs(save_merged_model_dir, exist_ok=True)
        ft_path = os.path.join(save_merged_model_dir, "finetuned.pt")
        image_encoder.save(ft_path)
    return image_encoder
