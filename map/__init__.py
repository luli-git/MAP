"""MAP: Low-compute Model Merging with Amortized Pareto Fronts via Quadratic Approximation."""

from map.cli import parse_arguments
from map.core import (
    bayesian_compute_score_per_bin,
    bayesian_pipeline,
    choose_activation,
    find_pareto_front,
    fit_quadratic_functions,
    fit_quadratic_model,
    quadratic_model,
    sigmoid,
    softplus,
)
from map.runner import DEFAULT_SINGLE_TASK_ACCURACY, MAP, MAPRunner
from map.sampling import Sampling

__all__ = [
    "DEFAULT_SINGLE_TASK_ACCURACY",
    "MAP",
    "MAPRunner",
    "Sampling",
    "bayesian_compute_score_per_bin",
    "bayesian_pipeline",
    "choose_activation",
    "find_pareto_front",
    "fit_quadratic_functions",
    "fit_quadratic_model",
    "parse_arguments",
    "quadratic_model",
    "sigmoid",
    "softplus",
]
