"""Evaluation interfaces and scaling evaluation loops for MAP."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import tqdm

from map.merging import (
    ensure_task_vectors_on_path,
    get_merged_model,
    get_merged_model_from_vectors,
)
from map.utils import read_config


def _import_task_vectors_eval_deps():
    tv_dir = ensure_task_vectors_on_path()
    try:
        from task_vectors.src import utils as tv_utils
        from task_vectors.src.datasets.common import (
            get_dataloader,
            maybe_dictionarize,
        )
        from task_vectors.src.datasets.registry import get_dataset
        from task_vectors.src.heads import get_classification_head
        from task_vectors.src.modeling import ImageClassifier
    except ImportError as exc:
        if tv_dir is None or exc.name == "task_vectors":
            raise ImportError(
                "The `task_vectors` repository is required for zero-shot evaluation. "
                "Clone it into the project root with: "
                "`git clone https://github.com/mlfoundations/task_vectors` "
                f"(original error: {exc})"
            ) from exc
        raise ImportError(
            f"Failed to import evaluation dependencies from `{tv_dir}`: {exc}"
        ) from exc
    return (
        tv_utils,
        get_dataloader,
        maybe_dictionarize,
        get_dataset,
        get_classification_head,
        ImageClassifier,
    )


class AbstractEvaluator(ABC):
    """Base class for evaluating merged models across datasets."""

    def __init__(self, model: Any, args: Any) -> None:
        self.model = model
        self.args = args
        self.results: list[dict[str, Any]] = []

    @abstractmethod
    def eval_single_dataset(self, dataset_name: str) -> dict[str, float]:
        """Evaluate on a single dataset and return ``{metric_name: value}``."""

    @abstractmethod
    def evaluate(self) -> dict[str, dict[str, float]]:
        """Evaluate across configured datasets and return ``{dataset: metrics}``."""


class ZeroShotEvaluator(AbstractEvaluator):
    """Zero-shot image classification evaluator backed by ``task_vectors``."""

    def __init__(self, image_encoder: Any, args: Any) -> None:
        super().__init__(image_encoder, args)
        self.image_encoder = image_encoder

    def eval_single_dataset(self, dataset_name: str) -> dict[str, float]:
        """Evaluate ``self.image_encoder`` on a single dataset and return accuracy and loss."""
        (
            tv_utils,
            get_dataloader,
            maybe_dictionarize,
            get_dataset,
            get_classification_head,
            ImageClassifier,
        ) = _import_task_vectors_eval_deps()

        classification_head = get_classification_head(self.args, dataset_name)
        model = ImageClassifier(self.image_encoder, classification_head)
        model.eval()

        dataset = get_dataset(
            dataset_name,
            model.val_preprocess,
            location=self.args.data_location,
            batch_size=self.args.batch_size,
        )
        dataloader = get_dataloader(dataset, is_train=False, args=self.args)
        device = self.args.device
        criterion = nn.CrossEntropyLoss()
        total_loss, correct, n = 0.0, 0.0, 0.0

        with torch.no_grad():
            for data in tqdm.tqdm(dataloader):
                data = maybe_dictionarize(data)
                x, y = data["images"].to(device), data["labels"].to(device)
                logits = tv_utils.get_logits(x, model)
                pred = logits.argmax(dim=1, keepdim=True).to(device)
                correct += pred.eq(y.view_as(pred)).sum().item()
                total_loss += criterion(logits, y).item()
                n += y.size(0)

        top1 = correct / n
        average_loss = total_loss / len(dataloader)
        print(f"Done evaluating on {dataset_name}. Accuracy: {top1 * 100:.2f}%")
        return {"accuracy": top1, "loss": average_loss}

    def evaluate(self) -> dict[str, dict[str, float]]:
        """Evaluate on every dataset in ``self.args.zeroshot_eval_datasets``."""
        results: dict[str, dict[str, float]] = {}
        for dataset_name in self.args.zeroshot_eval_datasets:
            results[dataset_name] = self.eval_single_dataset(dataset_name)
        return results

    def save_results(self, filename: str = "results.json") -> None:
        """Save ``self.results`` as a JSON file inside ``results_path/exp_id``."""
        if not self.args.results_path:
            print("Results not saved (specify --results-path to enable saving).")
            return
        output_dir = os.path.join(self.args.results_path, self.args.exp_id)
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, filename)
        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(self.results, file, indent=4)
        print(f"Results saved to {output_path}.")

    def save_results_incrementally(
        self,
        index: str,
        result: dict[str, Any],
        eval_dataset: str | None = None,
    ) -> None:
        """Append or update one scaling evaluation record in the results JSON file."""
        names = "_".join(self.args.zeroshot_merge_models)
        results_dir = os.path.join(self.args.results_path, self.args.exp_id)
        os.makedirs(results_dir, exist_ok=True)

        if eval_dataset:
            file_name = f"{names}_{eval_dataset}_scaling_results.json"
        else:
            file_name = f"{names}_scaling_results.json"
        file_path = os.path.join(results_dir, file_name)

        results: dict[str, Any] = {}
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as file:
                try:
                    results = json.load(file)
                except json.JSONDecodeError:
                    results = {}

        results[str(index)] = result
        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=4)


def evaluate_scalings_single(
    scalings: Sequence[Sequence[float]],
    eval_dataset: str,
    task_vectors: Sequence[dict[str, torch.Tensor]],
    pretrained_model: torch.nn.Module,
    args: Any,
    start: int = 0,
) -> dict[str, dict[str, Any]]:
    """Evaluate a batch of scaling vectors on a single dataset using preloaded vectors."""
    scaling_coefficients_results: dict[str, dict[str, Any]] = {}
    for index, scaling in enumerate(scalings):
        image_encoder = get_merged_model_from_vectors(
            task_vectors, pretrained_model, scaling
        )
        evaluator = ZeroShotEvaluator(image_encoder, args)
        eval_results = evaluator.eval_single_dataset(eval_dataset)
        scaling_list = scaling.tolist() if isinstance(scaling, np.ndarray) else list(scaling)
        models_info = {
            ds: float(scale) for ds, scale in zip(args.zeroshot_merge_models, scaling_list)
        }
        entry_key = str(index + start)
        entry = {
            "evals": {eval_dataset: eval_results},
            "models": models_info,
        }
        scaling_coefficients_results[entry_key] = entry
        if args.results_path:
            evaluator.save_results_incrementally(
                entry_key, entry, eval_dataset=eval_dataset
            )
    return scaling_coefficients_results


def evaluate_scalings(
    scalings: Sequence[Sequence[float]], args: Any
) -> dict[str, dict[str, Any]]:
    """Evaluate merged models for each scaling vector across all eval datasets."""
    scaling_coefficients_results: dict[str, dict[str, Any]] = {}
    finetune_checkpoints = [
        os.path.join(args.save, f"{data}/finetuned.pt")
        for data in args.zeroshot_merge_models
    ]
    if args.results_path:
        os.makedirs(os.path.join(args.results_path, args.exp_id), exist_ok=True)
    else:
        print("Results not saved (specify --results-path to enable saving).")

    for index, scaling in enumerate(scalings):
        image_encoder = get_merged_model(
            args.pretrained_checkpoint, finetune_checkpoints, scaling
        )
        evaluator = ZeroShotEvaluator(image_encoder, args)
        eval_results = evaluator.evaluate()
        scaling_list = scaling.tolist() if isinstance(scaling, np.ndarray) else list(scaling)
        models_info = {
            ds: float(scale) for ds, scale in zip(args.zeroshot_merge_models, scaling_list)
        }
        entry = {"evals": eval_results, "models": models_info}
        scaling_coefficients_results[str(index)] = entry
        if args.results_path:
            evaluator.save_results_incrementally(str(index), entry)

    return scaling_coefficients_results


def evaluate_scalings_nested(
    scalings: Sequence[Sequence[float]],
    args: Any,
    merge_dict: dict[str, list[str]],
) -> float | dict[str, dict[str, Any]]:
    """Evaluate scalings during a nested MAP merge stage using preference-weighted metrics."""
    preferences = read_config(args.preference)
    scaling_coefficients_results: dict[str, dict[str, Any]] = {}

    if args.results_path:
        os.makedirs(os.path.join(args.results_path, args.exp_id), exist_ok=True)
    else:
        print("Results not saved (specify --results-path to enable saving).")

    used_preferences: list[float] = []
    for index, scaling in enumerate(scalings):
        image_encoder = get_merged_model(
            args.pretrained_checkpoint, args.finetuned_checkpoints, scaling
        )
        evaluator = ZeroShotEvaluator(image_encoder, args)
        eval_results = evaluator.evaluate()
        scaling_list = scaling.tolist() if isinstance(scaling, np.ndarray) else list(scaling)
        models_info = {
            ds: float(scale) for ds, scale in zip(args.zeroshot_merge_models, scaling_list)
        }

        weighted_eval_results: dict[str, dict[str, float]] = {}
        used_preferences = []
        for dataset in args.zeroshot_merge_models:
            weighted_eval_results[dataset] = {}
            if dataset not in merge_dict:
                raise KeyError(f"Dataset '{dataset}' not found in merge_dict.")

            eval_datasets = merge_dict[dataset]
            preferences_lst = [float(preferences[ds]) for ds in eval_datasets]
            used_preferences.extend(preferences_lst)
            pref_sum = sum(preferences_lst)
            normalized_preferences = [p / pref_sum for p in preferences_lst]

            for metric_name in eval_results[eval_datasets[0]].keys():
                weighted_metric = sum(
                    normalized_preferences[i] * eval_results[ds][metric_name]
                    for i, ds in enumerate(eval_datasets)
                )
                weighted_eval_results[dataset][metric_name] = float(weighted_metric)

        entry_key = "final" if len(scalings) == 1 else str(index)
        entry = {
            "evals": weighted_eval_results,
            "raw_evals": eval_results,
            "models": models_info,
        }
        if args.results_path:
            evaluator.save_results_incrementally(entry_key, entry)
        scaling_coefficients_results[entry_key] = entry

    if len(scalings) == 1:
        print("Calculating combined metric")
        pref_sum = sum(used_preferences)
        normalized_combined_preference = [p / pref_sum for p in used_preferences]
        metric_key = args.metric_type.lower()
        combined_metric = sum(
            normalized_combined_preference[i]
            * scaling_coefficients_results["final"]["raw_evals"][ds][metric_key]
            for i, ds in enumerate(args.zeroshot_eval_datasets)
        )
        return float(combined_metric)

    return scaling_coefficients_results
