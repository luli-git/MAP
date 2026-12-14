"""High-level MAP runner orchestrating standard, Bayesian, and nested merging."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any, Sequence

import torch

from map.cli import parse_arguments
from map.core import (
    bayesian_pipeline,
    choose_activation,
    find_pareto_front,
    fit_quadratic_functions,
    get_scaling_metric_pairs,
    quadratic_model,
)
from map.evaluation import (
    evaluate_scalings,
    evaluate_scalings_nested,
    evaluate_scalings_single,
)
from map.merging import _import_task_vector, get_merged_model
from map.utils import (
    find_closest_datasets,
    get_sample_n_bins,
    get_scaling_from_pf,
    get_scalings,
    mean_plus_half_std,
    plot_pareto_front_curves,
    prepare_metric,
    read_config,
    save_pf,
)

# Default single-task validation accuracies (in [0, 1]) for ViT-B-32 used to
# determine pairwise merge order in nested MAP.
DEFAULT_SINGLE_TASK_ACCURACY: dict[str, float] = {
    "CarsVal": 0.7887,
    "DTDVal": 0.7660,
    "EuroSATVal": 0.9878,
    "GTSRBVal": 0.9996,
    "MNISTVal": 0.9960,
    "RESISC45Val": 0.9656,
    "SUN397Val": 0.7486,
    "SVHNVal": 0.9650,
}


def _normalize_accuracy_dict(accuracy_dict: dict[str, float]) -> dict[str, float]:
    """Ensure single-task accuracies are on the ``[0, 1]`` scale matching ZeroShotEvaluator."""
    normalized: dict[str, float] = {}
    for key, value in accuracy_dict.items():
        val = float(value)
        normalized[key] = val / 100.0 if val > 1.0 else val
    return normalized


class MAPRunner:
    """Orchestrates MAP, Bayesian MAP, and Nested MAP model merging runs."""

    def __init__(self, args: Any) -> None:
        self.args = args
        self.higherbetter = self.args.metric_type.lower() == "accuracy"
        self.scalings = None

    def run_MAP(
        self,
        xy_labels: Sequence[str] | None = None,
        args: Any | None = None,
    ) -> tuple[Any, Any]:
        """Run standard MAP: sample scalings, fit quadratic surrogates, find Pareto front."""
        cfg = args if args is not None else self.args
        dimension = len(cfg.zeroshot_merge_models)
        total_points = (
            cfg.points
            if getattr(cfg, "points", None) is not None
            else (dimension + 1) * (dimension + 2)
        )
        self.scalings = get_scalings(
            dimension=dimension,
            total_points=total_points,
            prop_isotropic=0.0,
            prop_onehot=0.0,
        )
        scaling_coefficients_results = evaluate_scalings(self.scalings, cfg)
        activation = choose_activation(cfg.metric_type)
        params, error_encountered = fit_quadratic_functions(
            cfg,
            activation=activation,
            scaling_coefficients_results=scaling_coefficients_results,
        )
        if error_encountered:
            raise RuntimeError("Failed to fit quadratic surrogate functions for MAP.")

        res = find_pareto_front(
            params, higher=self.higherbetter, activation=activation, ngen=25
        )
        pareto_points = res["pareto_points"]
        pareto_decision_variables = res["pareto_decision_variables"]

        if cfg.results_path:
            save_pf(pareto_points, pareto_decision_variables, cfg)
            if len(pareto_points) > 2 and dimension == 2:
                y = prepare_metric(
                    scaling_coefficients_results, cfg.metric_type.lower()
                )
                plot_pareto_front_curves(
                    pareto_points=pareto_points,
                    Y=y,
                    xy_labels=xy_labels or cfg.zeroshot_merge_models,
                    higher=self.higherbetter,
                    path_to_save_fig=os.path.join(
                        cfg.results_path, cfg.exp_id, "pareto_front.png"
                    ),
                )
        return pareto_points, pareto_decision_variables

    def run_MAP_Bayesian(
        self,
        sampling_schedule: Sequence[int] | None = None,
        r_dist_type: str = "uniform",
        r_dist_info: dict[str, float] | None = None,
        temp: float = 0.07,
        mean_std_tradeoff_in_aqc_func: float = 0.5,
        std_percentage: float = 20,
        std_sample: int = 30,
        xy_labels: Sequence[str] | None = None,
        args: Any | None = None,
    ) -> tuple[Any, Any]:
        """Run Bayesian MAP with iterative adaptive sampling in hyperspherical bins."""
        cfg = args if args is not None else self.args
        if r_dist_info is None:
            r_dist_info = {"min": 0.2, "max": 0.8}

        dimension = len(cfg.zeroshot_merge_models)
        min_required_pts = (dimension + 1) * (dimension + 2) // 2

        if sampling_schedule is None:
            if cfg.bayes_update_pts is None or cfg.bayes_iter is None:
                raise ValueError(
                    "Provide sampling_schedule or set --bayes-update-pts and --bayes-iter."
                )
            initial_pts = (
                cfg.bayes_initial_pts
                if cfg.bayes_initial_pts is not None
                else max(15, min_required_pts + 1)
            )
            sampling_schedule = [initial_pts] + [cfg.bayes_update_pts] * max(
                0, cfg.bayes_iter - 1
            )

        if not sampling_schedule or sampling_schedule[0] < min_required_pts:
            raise ValueError(
                f"Initial Bayesian sample count ({sampling_schedule[0] if sampling_schedule else 0}) "
                f"must be at least {min_required_pts} to fit a {dimension}D quadratic surrogate "
                f"(pass --bayes-initial-pts >= {min_required_pts})."
            )

        TaskVector = _import_task_vector()
        with torch.no_grad():
            init_scalings = get_scalings(
                dimension=dimension,
                total_points=sampling_schedule[0],
                prop_isotropic=0.0,
                prop_onehot=0.0,
            )
            finetuned_checkpoints = [
                os.path.join(cfg.save, f"{data}/finetuned.pt")
                for data in cfg.zeroshot_merge_models
            ]
            task_vectors = [
                TaskVector(cfg.pretrained_checkpoint, ft).vector
                for ft in finetuned_checkpoints
            ]
            pretrained_model = torch.load(
                cfg.pretrained_checkpoint, weights_only=False
            )
            activation = choose_activation(cfg.metric_type)
            sampled_n_bins = get_sample_n_bins(dimension)
            final_params: list[list[float]] = []

            for d in range(dimension):
                eval_dataset = cfg.zeroshot_eval_datasets[d]
                scaling_coefficients_results = evaluate_scalings_single(
                    init_scalings,
                    eval_dataset,
                    task_vectors,
                    pretrained_model,
                    cfg,
                    start=0,
                )
                prior_dist = None

                # Perform iterative Bayesian updates for each subsequent stage in the schedule
                for stage_idx in range(len(sampling_schedule) - 1):
                    ground_truth_target, scalings = get_scaling_metric_pairs(
                        scaling_coefficients_results, cfg.metric_type.lower()
                    )
                    params, error_encountered = fit_quadratic_functions(
                        cfg,
                        activation=activation,
                        scaling_coefficients_results=scaling_coefficients_results,
                        dimension=dimension,
                        single_dimension=True,
                        save_params=False,
                    )
                    if error_encountered or not params:
                        raise RuntimeError(
                            f"Error fitting quadratic function for {eval_dataset}."
                        )
                    updated_points, posterior_dist = bayesian_pipeline(
                        data=deepcopy(scalings),
                        nb_task=1,
                        params=params[0],
                        sampled_n_bins=sampled_n_bins,
                        ground_truth_target=ground_truth_target,
                        acquisition_function=mean_plus_half_std,
                        quadratic_model_func=quadratic_model,
                        activation=activation,
                        temperature=temp,
                        points_to_sample=sampling_schedule[stage_idx + 1],
                        prior_dist=prior_dist,
                        lamba=mean_std_tradeoff_in_aqc_func,
                        std_percentage=std_percentage,
                        std_sample=std_sample,
                        r_dist_type=r_dist_type,
                        r_dist_info=r_dist_info,
                    )
                    new_results = evaluate_scalings_single(
                        updated_points,
                        eval_dataset,
                        task_vectors,
                        pretrained_model,
                        cfg,
                        start=len(scaling_coefficients_results),
                    )
                    scaling_coefficients_results.update(new_results)
                    prior_dist = posterior_dist

                # Final surrogate fit on all accumulated evaluations for task d
                params, error_encountered = fit_quadratic_functions(
                    cfg,
                    activation=activation,
                    scaling_coefficients_results=scaling_coefficients_results,
                    dimension=dimension,
                    single_dimension=True,
                    save_params=False,
                )
                if error_encountered or not params:
                    raise RuntimeError(
                        f"Error fitting final quadratic function for {eval_dataset}."
                    )
                final_params.append(params[0])

            if cfg.results_path:
                names = "_".join(cfg.zeroshot_merge_models)
                output_dir = os.path.join(cfg.results_path, cfg.exp_id)
                os.makedirs(output_dir, exist_ok=True)
                with open(
                    os.path.join(output_dir, f"{names}_params.json"),
                    "w",
                    encoding="utf-8",
                ) as file:
                    json.dump(final_params, file, indent=4)

            res = find_pareto_front(
                final_params, higher=self.higherbetter, activation=activation, ngen=25
            )
            pareto_points = res["pareto_points"]
            pareto_decision_variables = res["pareto_decision_variables"]

            if cfg.results_path:
                save_pf(pareto_points, pareto_decision_variables, cfg)
            return pareto_points, pareto_decision_variables

    def run_MAP_nested(
        self,
        accuracy_dict: dict[str, float],
        args: Any | None = None,
    ) -> dict[str, float]:
        """Run Nested MAP by iteratively merging the two closest tasks via 2D MAP."""
        cfg = deepcopy(args if args is not None else self.args)
        working_accuracy = _normalize_accuracy_dict(accuracy_dict)
        dimension = 2
        total_points = (
            cfg.points if getattr(cfg, "points", None) is not None else 20
        )
        self.scalings = get_scalings(
            dimension=dimension,
            total_points=total_points,
            prop_isotropic=0.2,
            prop_onehot=0.0,
        )

        all_datasets = list(cfg.zeroshot_merge_models)
        missing_accuracies = [ds for ds in all_datasets if ds not in working_accuracy]
        if missing_accuracies:
            raise KeyError(
                f"Missing single-task validation accuracy for dataset(s): {missing_accuracies}. "
                "Provide a YAML/JSON mapping via --single-task-accuracy <path>."
            )

        merge_dict: dict[str, list[str]] = {ds: [ds] for ds in all_datasets}
        preferences = read_config(cfg.preference)
        activation = choose_activation(cfg.metric_type)

        while len(all_datasets) > 1:
            datasets = list(find_closest_datasets(all_datasets, working_accuracy))
            for dataset in datasets:
                all_datasets.remove(dataset)

            merged_model_name = "_".join(datasets)
            merged_key = f"{merged_model_name}_{cfg.exp_id}"
            merge_dict[merged_key] = []
            for ds in datasets:
                merge_dict[merged_key].extend(merge_dict[ds])

            cfg.zeroshot_merge_models = datasets
            cfg.zeroshot_eval_datasets = merge_dict[merged_key]
            cfg.finetuned_checkpoints = [
                os.path.join(cfg.save, f"{data}/finetuned.pt") for data in datasets
            ]

            scaling_coefficients_results = evaluate_scalings_nested(
                self.scalings, cfg, merge_dict
            )
            params, error_encountered = fit_quadratic_functions(
                cfg,
                activation=activation,
                scaling_coefficients_results=scaling_coefficients_results,
            )
            if error_encountered:
                raise RuntimeError(
                    f"Failed to fit quadratic surrogates for nested stage {merged_model_name}."
                )

            res = find_pareto_front(
                params, higher=self.higherbetter, activation=activation, ngen=25
            )
            pareto_points = res["pareto_points"]
            pareto_decision_variables = res["pareto_decision_variables"]

            if cfg.results_path:
                save_pf(pareto_points, pareto_decision_variables, cfg)
                y = prepare_metric(
                    scaling_coefficients_results, cfg.metric_type.lower()
                )
                plot_pareto_front_curves(
                    pareto_points=pareto_points,
                    Y=y,
                    xy_labels=datasets,
                    higher=self.higherbetter,
                    path_to_save_fig=os.path.join(
                        cfg.results_path,
                        cfg.exp_id,
                        f"{merged_model_name}_pareto_front.png",
                    ),
                )

            preference_lst = [
                sum(float(preferences[ds]) for ds in merge_dict[model_name])
                for model_name in datasets
            ]
            scaling_coefficients = get_scaling_from_pf(
                pareto_points,
                pareto_decision_variables,
                preference_lst,
                higher=self.higherbetter,
            )

            get_merged_model(
                cfg.pretrained_checkpoint,
                cfg.finetuned_checkpoints,
                scaling_coefficients,
                save_merged_model_dir=os.path.join(cfg.save, merged_key),
            )
            combined_metric = evaluate_scalings_nested(
                [scaling_coefficients], cfg, merge_dict
            )

            all_datasets.append(merged_key)
            working_accuracy[merged_key] = float(combined_metric)

            if cfg.results_path:
                output_dir = os.path.join(cfg.results_path, cfg.exp_id)
                os.makedirs(output_dir, exist_ok=True)
                with open(
                    os.path.join(output_dir, "accuracy_dict.json"),
                    "w",
                    encoding="utf-8",
                ) as file:
                    json.dump(working_accuracy, file, indent=4)

        return working_accuracy


# Backwards-compatible alias
MAP = MAPRunner


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for running MAP, Nested MAP, or Bayesian MAP."""
    args = parse_arguments(argv)
    runner = MAPRunner(args)
    method = args.method.lower()

    if method == "map":
        runner.run_MAP(args=args)
    elif method == "nested":
        accuracy_dict = dict(DEFAULT_SINGLE_TASK_ACCURACY)
        if getattr(args, "single_task_accuracy", None):
            accuracy_dict.update(read_config(args.single_task_accuracy))
        runner.run_MAP_nested(accuracy_dict, args=args)
    elif method == "bayesian":
        runner.run_MAP_Bayesian(args=args)
    else:
        raise ValueError(
            f"Invalid method '{args.method}'. Expected one of: map, nested, bayesian."
        )
