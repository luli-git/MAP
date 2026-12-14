"""Core MAP algorithms: quadratic surrogate fitting, NSGA-III Pareto fronts, and Bayesian MAP."""

from __future__ import annotations

import itertools
import json
import os
from functools import partial
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import curve_fit

from map.utils import (
    batch_cartesian_to_hyperspherical,
    batch_hyperspherical_to_cartesian,
    get_middle_points,
    load_json_data,
    mean_plus_half_std,
    normalize_dict,
    prepare_metric,
    prepare_scaling,
    sample_keys,
    sample_theta_uniformly,
)


def _import_deap():
    try:
        from deap import algorithms, base, creator, tools
    except ImportError as exc:
        raise ImportError(
            "DEAP is required for NSGA-III Pareto front optimization. "
            "Install it with `pip install deap`."
        ) from exc
    return algorithms, base, creator, tools


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def softplus(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable softplus ``log(1 + exp(x))``."""
    return np.logaddexp(0.0, x)


def create_objective_function(
    params: Sequence[float], activation: Callable[[Any], Any]
) -> Callable[[Sequence[float]], Any]:
    """Create a callable objective wrapping :func:`quadratic_model`."""

    def objective(individual: Sequence[float]) -> Any:
        return quadratic_model(individual, params, activation=activation)

    return objective


def quadratic_model(
    X: np.ndarray | Sequence[Any],
    params: Sequence[float],
    activation: Callable[[Any], Any] = lambda x: x,
) -> Any:
    """Evaluate a multivariate quadratic model with an optional output activation.

    Args:
        X: Array-like of shape ``(nb_task,)`` or ``(nb_task, nb_point)``.
        params: Flat parameter list of length ``(n + 1) * (n + 2) // 2`` ordered as
            quadratic terms (``x_i^2``), cross terms (``x_i * x_j`` for ``i < j``),
            linear terms (``x_i``), and constant term.
        activation: Output activation function (defaults to identity).
    """
    n = len(X)
    expected_num_params = (n + 1) * (n + 2) // 2
    if len(params) != expected_num_params:
        raise ValueError(
            f"Expected {expected_num_params} parameters for dimension {n}, "
            f"got {len(params)}."
        )

    result = 0.0
    index = 0

    # Quadratic terms: x_i^2
    for i in range(n):
        result = result + params[index] * (X[i] ** 2)
        index += 1

    # Cross-product terms: x_i * x_j for all i < j
    for i in range(n):
        for j in range(i + 1, n):
            result = result + params[index] * X[i] * X[j]
            index += 1

    # Linear terms: x_i
    for i in range(n):
        result = result + params[index] * X[i]
        index += 1

    # Constant term
    result = result + params[index]
    return activation(result)


def fit_quadratic_model(
    X: np.ndarray,
    y: np.ndarray,
    dimension: int,
    activation: Callable[[Any], Any] = lambda x: x,
) -> np.ndarray | None:
    """Fit a quadratic surrogate model to ``(X, y)`` using non-linear least squares.

    Args:
        X: Array of shape ``(nb_points, dimension)``.
        y: 1D array of shape ``(nb_points,)`` containing target metric values.
        dimension: Number of task scaling variables.
        activation: Output activation applied to the quadratic polynomial.
    """
    try:
        initial_guess = np.ones((dimension + 1) * (dimension + 2) // 2)

        def model(x_transposed: np.ndarray, *params: float) -> Any:
            return quadratic_model(x_transposed, params, activation)

        params, _ = curve_fit(model, X.T, y, p0=initial_guess, maxfev=10000)
        return params
    except Exception as exc:
        print(f"Quadratic curve_fit failed: {exc}")
        return None


# Backwards-compatible alias
fit_quadratic_from_json = fit_quadratic_model


def create_reference_points(
    nobj: int, p_values: Sequence[int], scale_values: Sequence[float]
) -> np.ndarray:
    """Create combined unique reference points for NSGA-III optimization."""
    _, _, _, tools = _import_deap()

    ref_points = [
        tools.uniform_reference_points(nobj, p, s)
        for p, s in zip(p_values, scale_values)
    ]
    combined = np.concatenate(ref_points, axis=0)
    _, unique_indices = np.unique(combined, axis=0, return_index=True)
    return combined[unique_indices]


def setup_nsga3(
    *objectives: Callable[[Sequence[float]], Any],
    higher: bool = True,
    specific_dim: int | None = None,
) -> Any:
    """Configure a DEAP toolbox for NSGA-III multi-objective optimization."""
    _, base, creator, tools = _import_deap()

    dimension = specific_dim if specific_dim is not None else len(objectives)
    weights = (1.0,) * dimension if higher else (-1.0,) * dimension

    # Reset DEAP creator classes cleanly to avoid duplicate-class warnings or stale weights
    if hasattr(creator, "FitnessMulti"):
        del creator.FitnessMulti
    if hasattr(creator, "Individual"):
        del creator.Individual

    creator.create("FitnessMulti", base.Fitness, weights=weights)
    creator.create("Individual", list, fitness=creator.FitnessMulti)

    toolbox = base.Toolbox()
    bound_low, bound_up = -3.0, 3.0

    toolbox.register("attr_float", np.random.uniform, bound_low, bound_up)
    toolbox.register(
        "individual",
        tools.initRepeat,
        creator.Individual,
        toolbox.attr_float,
        n=dimension,
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("evaluate", lambda ind: tuple(obj(ind) for obj in objectives))
    toolbox.register(
        "mate", tools.cxSimulatedBinaryBounded, low=bound_low, up=bound_up, eta=20.0
    )
    toolbox.register(
        "mutate",
        tools.mutPolynomialBounded,
        low=bound_low,
        up=bound_up,
        eta=20.0,
        indpb=1.0 / dimension,
    )

    ref_points = create_reference_points(dimension, p_values=[2, 1], scale_values=[1, 0.5])
    toolbox.register("select", tools.selNSGA3, ref_points=ref_points)
    return toolbox


def find_pareto_front(
    params: Sequence[Sequence[float]],
    higher: bool = True,
    activation: Callable[[Any], Any] = sigmoid,
    path: str | None = None,
    ngen: int = 150,
    specific_dim: int | None = None,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Find the amortized Pareto front using NSGA-III over fitted quadratic surrogates."""
    algorithms, _, _, tools = _import_deap()

    objectives = [create_objective_function(p, activation) for p in params]
    setup_with_higher = partial(setup_nsga3, higher=higher, specific_dim=specific_dim)
    toolbox = setup_with_higher(*objectives)

    mu = 100
    pop = toolbox.population(n=mu)
    hof = tools.ParetoFront()
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean, axis=0)
    stats.register("std", np.std, axis=0)
    stats.register("min", np.min, axis=0)
    stats.register("max", np.max, axis=0)

    algorithms.eaMuPlusLambda(
        pop,
        toolbox,
        mu=mu,
        lambda_=mu,
        cxpb=0.7,
        mutpb=0.3,
        ngen=ngen,
        stats=stats,
        halloffame=hof,
        verbose=verbose,
    )

    return {
        "pareto_points": np.array([ind.fitness.values for ind in hof], dtype=float),
        "pareto_decision_variables": np.array([list(ind) for ind in hof], dtype=float),
    }


def fit_quadratic_functions(
    config: Any,
    activation: Callable[[Any], Any],
    scaling_coefficients_results: dict[str, dict[str, Any]] | None = None,
    dimension: int | None = None,
    single_dimension: bool = False,
    save_params: bool = True,
) -> tuple[list[list[float]], bool]:
    """Fit one quadratic surrogate per task from evaluated scaling results."""
    names = "_".join(config.zeroshot_merge_models)
    if scaling_coefficients_results is None:
        results_file = os.path.join(
            config.results_path, config.exp_id, f"{names}_scaling_results.json"
        )
        scaling_coefficients_results = load_json_data(results_file)
    elif not isinstance(scaling_coefficients_results, dict):
        raise TypeError(
            "scaling_coefficients_results must be a dictionary containing the results."
        )

    metric_name = config.metric_type.lower()
    X = prepare_scaling(scaling_coefficients_results)
    y = prepare_metric(scaling_coefficients_results, metric_name)

    if dimension is None:
        first_entry = next(iter(scaling_coefficients_results.values()))
        dimension = len(first_entry["models"])

    num_targets = 1 if single_dimension else y.shape[1]
    dataset_labels = getattr(config, "zeroshot_eval_datasets", None) or []

    params: list[list[float]] = []
    error_encountered = False

    for i in range(num_targets):
        label = dataset_labels[i] if i < len(dataset_labels) else f"task_{i}"
        try:
            fitted = fit_quadratic_model(X, y[:, i], dimension, activation=activation)
            if fitted is not None:
                params.append([float(v) for v in fitted])
            else:
                print(f"Fit failed for {label}")
                error_encountered = True
        except Exception as exc:
            print(f"An unexpected error occurred in processing {label}: {exc}")
            error_encountered = True

    if save_params and not error_encountered and getattr(config, "results_path", None):
        output_dir = os.path.join(config.results_path, config.exp_id)
        os.makedirs(output_dir, exist_ok=True)
        with open(
            os.path.join(output_dir, f"{names}_params.json"), "w", encoding="utf-8"
        ) as file:
            json.dump(params, file, indent=4)

    return params, error_encountered


def read_params(path_: str) -> Any:
    """Load saved quadratic surrogate parameters from JSON."""
    with open(path_, "r", encoding="utf-8") as file:
        return json.load(file)


def choose_activation(
    metric_type: str, activation: Callable[[Any], Any] | None = None
) -> Callable[[Any], Any]:
    """Return the output activation function corresponding to ``metric_type``."""
    if activation is not None:
        return activation
    if not isinstance(metric_type, str):
        raise TypeError("metric_type must be a string.")
    lower = metric_type.lower()
    if lower == "accuracy":
        return sigmoid
    if lower == "loss":
        return softplus
    raise ValueError(
        "metric_type must be 'accuracy' or 'loss', or specify a custom activation."
    )


def r_distribution(
    number: int, distribution_type: str, dist_info: dict[str, float]
) -> np.ndarray:
    """Sample radii ``r`` in hyperspherical coordinates clipped to ``[0, 1.5]``."""
    dist_lower = distribution_type.lower()
    if dist_lower == "gaussian":
        if "mean" not in dist_info or "std" not in dist_info:
            raise KeyError("Gaussian distribution requires 'mean' and 'std' in dist_info.")
        rs = np.random.normal(dist_info["mean"], dist_info["std"], number)
    elif dist_lower in {"uniform", "heuristic"}:
        if "min" not in dist_info or "max" not in dist_info:
            raise KeyError("Uniform distribution requires 'min' and 'max' in dist_info.")
        rs = np.random.uniform(dist_info["min"], dist_info["max"], number)
    else:
        raise ValueError(f"Unsupported distribution type: {distribution_type}")
    return np.clip(rs, 0.0, 1.5)


def bayesian_compute_score_per_bin(
    data: np.ndarray,
    nb_task: int,
    params: Sequence[float],
    sampled_n_bins: int,
    ground_truth_target: np.ndarray,
    acquisition_function: Callable[..., float] = mean_plus_half_std,
    quadratic_model_func: Callable[..., Any] | None = None,
    activation: Callable[[Any], Any] | None = None,
    lamba: float = 2.5,
    std_percentage: float = 20,
    std_sample: int = 30,
) -> tuple[dict[tuple[float, ...], float], float]:
    """Compute acquisition scores per angular bin in hyperspherical coordinates."""
    if quadratic_model_func is None:
        raise ValueError("quadratic_model_func must be provided.")
    if activation is None:
        activation = lambda x: x
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError(f"data must be 2D, got shape {data.shape}.")

    phi, _ = batch_cartesian_to_hyperspherical(data)
    prediction = quadratic_model_func(data.T, params, activation=activation)
    losses = (prediction - np.asarray(ground_truth_target, dtype=float).reshape(-1)) ** 2

    theta_dim = phi.shape[-1]
    bins = {i: np.linspace(0.0, np.pi / 2.0, sampled_n_bins + 1) for i in range(theta_dim)}
    bin_size = (np.pi / 2.0) / sampled_n_bins
    bin_middle_points = {i: get_middle_points(edges) for i, edges in bins.items()}

    all_bins = list(
        itertools.product(*(bin_middle_points[i] for i in sorted(bin_middle_points)))
    )

    bin_score: dict[tuple[float, ...], float] = {}
    upper_boundary = np.pi / 2.0
    for bin_combination in all_bins:
        bin_edges = [
            (bin_combination[i] - bin_size / 2.0, bin_combination[i] + bin_size / 2.0)
            for i in range(theta_dim)
        ]

        mask = np.ones(len(phi), dtype=bool)
        for i in range(theta_dim):
            low, high = bin_edges[i]
            if np.isclose(high, upper_boundary):
                mask &= (phi[:, i] >= low) & (phi[:, i] <= high + 1e-12)
            else:
                mask &= (phi[:, i] >= low) & (phi[:, i] < high)

        score = acquisition_function(
            mask,
            losses,
            lamba=lamba,
            std_percentage=std_percentage,
            std_sample=std_sample,
        )
        bin_score[bin_combination] = score

    return bin_score, bin_size


def bayesian_pipeline(
    data: np.ndarray,
    nb_task: int,
    params: Sequence[float],
    sampled_n_bins: int,
    ground_truth_target: np.ndarray,
    acquisition_function: Callable[..., float] | None = None,
    quadratic_model_func: Callable[..., Any] = quadratic_model,
    activation: Callable[[Any], Any] = sigmoid,
    temperature: float = 0.07,
    points_to_sample: int | None = None,
    prior_dist: dict[Any, float] | None = None,
    lamba: float = 0.5,
    std_percentage: float = 20,
    std_sample: int = 30,
    r_distribution_func: Callable[..., np.ndarray] = r_distribution,
    r_dist_type: str | None = None,
    r_dist_info: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[tuple[float, ...], float]]:
    """Sample next scaling points in regions with highest surrogate uncertainty/error."""
    if not r_dist_type:
        raise ValueError("r_dist_type must be specified.")
    if points_to_sample is None or points_to_sample <= 0:
        raise ValueError("points_to_sample must be a positive integer.")
    if r_dist_info is None:
        raise ValueError("r_dist_info must be provided.")
    if acquisition_function is None:
        acquisition_function = mean_plus_half_std

    bin_score, bin_size = bayesian_compute_score_per_bin(
        data=data,
        nb_task=nb_task,
        params=params,
        sampled_n_bins=sampled_n_bins,
        ground_truth_target=ground_truth_target,
        acquisition_function=acquisition_function,
        quadratic_model_func=quadratic_model_func,
        activation=activation,
        lamba=lamba,
        std_percentage=std_percentage,
        std_sample=std_sample,
    )
    score_dist = normalize_dict(bin_score, temperature=temperature)

    if prior_dist is not None:
        if set(prior_dist.keys()) != set(score_dist.keys()):
            raise ValueError("Keys of prior_dist and score_dist must match.")
        if abs(sum(prior_dist.values()) - 1.0) >= 1e-5:
            raise ValueError("Values of prior_dist must sum to 1.")
    # Score distribution is computed over all accumulated evaluations so far.
    posterior_dist = score_dist

    realization_dict = sample_keys(posterior_dist, points_to_sample)
    list_cartesian_points: list[np.ndarray] = []
    for key, count in realization_dict.items():
        if count <= 0:
            continue
        theta_s = sample_theta_uniformly(key, bin_size, count)
        rs = r_distribution_func(count, r_dist_type, r_dist_info)
        list_cartesian_points.append(batch_hyperspherical_to_cartesian(theta_s, rs))

    cartesian_points = np.vstack(list_cartesian_points)
    return cartesian_points, posterior_dist


def get_scaling_metric_pairs(
    scaling_coefficients_eval: dict[str, dict[str, Any]], metric_type: str
) -> tuple[np.ndarray, np.ndarray]:
    """Extract aligned ``(metrics, scalings)`` arrays from an evaluation results dict."""
    metrics: list[list[float]] = []
    scalings: list[list[float]] = []
    for eval_and_model in scaling_coefficients_eval.values():
        metric = [
            eval_and_model["evals"][dataset][metric_type]
            for dataset in eval_and_model["evals"].keys()
        ]
        metrics.append(metric)
        scalings.append(list(eval_and_model["models"].values()))
    return np.array(metrics, dtype=float), np.array(scalings, dtype=float)
