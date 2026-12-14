"""Utility functions for I/O, plotting, coordinate transforms, and Bayesian MAP."""

from __future__ import annotations

import json
import os
import pickle
import random
import time
import warnings
from datetime import datetime
from typing import Any, Sequence

import numpy as np
import yaml

from map.sampling import Sampling


def load_json_data(json_path: str) -> Any:
    """Load and return JSON data from ``json_path``."""
    with open(json_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json_data(json_path: str, data: Any, indent: int | None = 4) -> None:
    """Serialize ``data`` as JSON to ``json_path``."""
    parent = os.path.dirname(json_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=indent)


def save_pkl_data(pkl_path: str, data: Any) -> None:
    """Serialize ``data`` with pickle to ``pkl_path``."""
    parent = os.path.dirname(pkl_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(pkl_path, "wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)


def load_pkl_data(pkl_path: str) -> Any:
    """Load and return pickled data from ``pkl_path``."""
    with open(pkl_path, "rb") as file:
        return pickle.load(file)


def save_pf(
    pareto_points: np.ndarray,
    pareto_decision_variables: np.ndarray,
    args: Any,
) -> str:
    """Save Pareto front points and decision variables to a JSON file."""
    if len(pareto_points) != len(pareto_decision_variables):
        raise ValueError(
            "Length mismatch between decision variables and Pareto points."
        )
    out_dict = {
        json.dumps([float(v) for v in pareto_decision_variables[i]]): [
            float(v) for v in pareto_points[i]
        ]
        for i in range(len(pareto_points))
    }
    output_dir = os.path.join(args.results_path, args.exp_id)
    os.makedirs(output_dir, exist_ok=True)
    models = "_".join(args.zeroshot_merge_models)
    output_path = os.path.join(output_dir, f"{models}_pareto_front.json")
    save_json_data(output_path, out_dict)
    return output_path


def load_pf(loading_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load Pareto front points and decision variables from a saved JSON file."""
    data = load_json_data(loading_path)
    pareto_decision_variables = np.array(
        [json.loads(key) for key in data.keys()], dtype=float
    )
    pareto_points = np.array(list(data.values()), dtype=float)
    return pareto_points, pareto_decision_variables


def prepare_scaling(json_data: dict[str, dict[str, Any]]) -> np.ndarray:
    """Extract scaling coefficient vectors as a 2D float array."""
    prepared_data = [
        list(details["models"].values()) for details in json_data.values()
    ]
    return np.array(prepared_data, dtype=float)


def prepare_metric(json_data: dict[str, dict[str, Any]], metric: str) -> np.ndarray:
    """Extract evaluated metric values for all datasets as a 2D float array."""
    prepared_data = [
        [eval_metrics[metric] for eval_metrics in details["evals"].values()]
        for details in json_data.values()
    ]
    return np.array(prepared_data, dtype=float)


def plot_pareto_front_curves(
    pareto_points: np.ndarray,
    Y: np.ndarray,
    xy_labels: Sequence[str] | None = None,
    pareto_front_df: Any = None,
    higher: bool = True,
    title: str | None = None,
    accu1: float | None = None,
    accu2: float | None = None,
    path_to_save_fig: str | None = None,
) -> None:
    """Plot 2D evaluated grid points alongside the predicted MAP Pareto front."""
    import matplotlib.pyplot as plt

    labels = list(xy_labels) if xy_labels is not None else ["Task 1", "Task 2"]

    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    ax.scatter(
        Y[:, 0],
        Y[:, 1],
        marker=".",
        label="Sampled evaluations",
        color="#C4E4FF",
        s=80,
    )

    if pareto_front_df is not None:
        ax.scatter(
            pareto_front_df.iloc[:, 0],
            pareto_front_df.iloc[:, 1],
            color="#FF8E8F",
            s=150,
            marker="*",
            label="Pareto Front (Grid search)",
            alpha=0.8,
        )

    if pareto_points.size > 0:
        ax.scatter(
            pareto_points[:, 0],
            pareto_points[:, 1],
            c="#B1AFFF",
            marker=">",
            s=10,
            alpha=0.4,
            label="Pareto Front (MAP, predicted)",
        )

    ax.set_xlabel(str(labels[0]))
    ax.set_ylabel(str(labels[1]))
    ax.set_title(title if title is not None else "Pareto Front (MAP)")

    if accu1 is not None and accu2 is not None:
        ax.axhline(
            y=accu2 / 100.0 if accu2 > 1.0 else accu2,
            color="#FDDE55",
            linestyle="-",
            label=f"Single-task y = {accu2}",
            linewidth=2,
        )
        ax.axvline(
            x=accu1 / 100.0 if accu1 > 1.0 else accu1,
            color="#FDDE55",
            linestyle="-",
            label=f"Single-task x = {accu1}",
            linewidth=2,
        )

    ax.legend(loc="lower left" if higher else "upper right")
    fig.tight_layout()

    if path_to_save_fig:
        parent = os.path.dirname(path_to_save_fig)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(path_to_save_fig)
        plt.close(fig)


def get_scaling_from_pf(
    pareto_points: np.ndarray,
    pareto_decision_variables: np.ndarray,
    preference_lst: Sequence[float],
    higher: bool = True,
) -> np.ndarray:
    """Select the optimal scaling coefficients on a Pareto front given preferences."""
    if len(pareto_points) != len(pareto_decision_variables):
        raise ValueError(
            "Length mismatch between decision variables and Pareto points."
        )
    pref_arr = np.asarray(preference_lst, dtype=float)
    norm = np.linalg.norm(pref_arr)
    if norm == 0:
        raise ValueError("Preference vector must have non-zero norm.")
    normalized_preference = pref_arr / norm

    weighted_sum = np.sum(pareto_points * normalized_preference, axis=1)
    idx = int(np.argmax(weighted_sum) if higher else np.argmin(weighted_sum))
    return pareto_decision_variables[idx]


def get_hex_time(ms: bool = False) -> str:
    """Return the current Unix timestamp encoded as a hexadecimal string."""
    now = time.time()
    if ms:
        return hex(int(now * 1e6))[2:]
    return hex(int(now))[2:]


def hex_to_time(hex_time: str, ms: bool = False) -> str:
    """Convert a hexadecimal timestamp string into ``DD/MM/YY HH:MM:SS`` format."""
    if ms:
        unix_time = int(hex_time, 16) / 1e6
        return datetime.fromtimestamp(unix_time).strftime("%d/%m/%y %H:%M:%S.%f")
    unix_time = int(hex_time, 16)
    return datetime.fromtimestamp(unix_time).strftime("%d/%m/%y %H:%M:%S")


def get_scalings(
    dimension: int,
    total_points: int,
    prop_isotropic: float = 0.0,
    prop_onehot: float = 0.0,
    include_onehot: bool = True,
) -> np.ndarray:
    """Convenience wrapper around :class:`Sampling` to generate scaling vectors."""
    sampler = Sampling(dimension=dimension)
    return sampler.generate_combined_points(
        total_points=total_points,
        prop_isotropic=prop_isotropic,
        prop_onehot=prop_onehot,
        include_onehot=include_onehot,
    )


def read_config(file_path: str) -> dict[str, Any]:
    """Load a YAML or JSON configuration file into a dictionary."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Config file {file_path} not found.")
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            config_data = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ValueError(f"Error parsing config file {file_path}: {exc}") from exc
    if not isinstance(config_data, dict):
        raise ValueError(
            f"Config file {file_path} must contain a key-value mapping."
        )
    return config_data


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable softmax values with temperature scaling."""
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return arr
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return np.full_like(arr, 1.0 / arr.size, dtype=float)
    max_val = np.max(arr[finite_mask])
    shifted = np.where(finite_mask, (arr - max_val) / temperature, -np.inf)
    e_x = np.exp(shifted)
    return e_x / np.sum(e_x, axis=0)


def normalize_dict(d: dict[Any, float], temperature: float = 1.0) -> dict[Any, float]:
    """Normalize a dictionary's numeric values into probabilities via softmax."""
    if not d:
        return {}
    keys = list(d.keys())
    values = np.array(list(d.values()), dtype=float)
    softmax_values = softmax(values, temperature=temperature)
    return {keys[i]: float(softmax_values[i]) for i in range(len(keys))}


def get_middle_points(bins: np.ndarray) -> np.ndarray:
    """Return bin midpoints for 1D bin edge array ``bins``."""
    return (bins[:-1] + bins[1:]) / 2.0


def sample_keys(prob_dict: dict[Any, float], num_samples: int) -> dict[Any, int]:
    """Sample keys from ``prob_dict`` according to their probabilities and return counts."""
    total_prob = sum(prob_dict.values())
    if not (0.999 <= total_prob <= 1.001):
        raise ValueError(
            f"The sum of probabilities must be approximately 1, got {total_prob}."
        )
    if not isinstance(num_samples, int) or num_samples < 0:
        raise ValueError("Number of samples must be a non-negative integer.")

    keys = list(prob_dict.keys())
    probabilities = list(prob_dict.values())
    result_dict = {key: 0 for key in keys}
    if num_samples == 0:
        return result_dict

    sampled_keys = random.choices(keys, weights=probabilities, k=num_samples)
    for key in sampled_keys:
        result_dict[key] += 1
    return result_dict


def batch_cartesian_to_hyperspherical(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 2D array of Cartesian coordinates ``(N, D)`` to ``(phi, r)``."""
    x = np.asarray(x, dtype=float)
    r = np.linalg.norm(x, axis=1)
    squares = np.square(x)
    cumulative_sums = np.cumsum(squares[:, ::-1], axis=1)[:, ::-1]
    phi = np.arctan2(np.sqrt(cumulative_sums[:, 1:]), x[:, :-1])
    return phi, r


def batch_hyperspherical_to_cartesian(
    phi: np.ndarray, r: np.ndarray
) -> np.ndarray:
    """Convert hyperspherical coordinates ``(phi, r)`` back to Cartesian ``(N, D)``."""
    phi = np.asarray(phi, dtype=float)
    r = np.asarray(r, dtype=float)
    n_points, dim_phi = phi.shape
    n = dim_phi + 1
    sin_vals = np.sin(phi)
    cos_vals = np.cos(phi)
    sin_product = np.cumprod(sin_vals, axis=1)

    x = np.zeros((n_points, n), dtype=float)
    x[:, 0] = r * cos_vals[:, 0]
    if n > 2:
        x[:, 1:-1] = r[:, np.newaxis] * sin_product[:, :-1] * cos_vals[:, 1:]
    x[:, -1] = r * sin_product[:, -1]
    return x


def flip_true_values(array: np.ndarray, percentage: float = 20) -> np.ndarray:
    """Return a copy of boolean ``array`` with ``percentage`` of True entries flipped to False."""
    if not 0 <= percentage <= 100:
        raise ValueError("Percentage must be between 0 and 100.")

    result = np.array(array, dtype=bool, copy=True)
    true_indices = np.where(result)[0]
    num_to_flip = int((percentage / 100.0) * len(true_indices))
    if num_to_flip > 0:
        indices_to_flip = np.random.choice(true_indices, num_to_flip, replace=False)
        result[indices_to_flip] = False
    return result


def mean_plus_half_std(
    mask: np.ndarray,
    losses: np.ndarray,
    lamba: float = 0.5,
    std_percentage: float = 20,
    std_sample: int = 30,
) -> float:
    """Compute acquisition score ``mean + lamba * bootstrap_std`` for masked losses."""
    if not np.any(mask):
        return float(-np.inf)

    mean_val = float(np.mean(losses[mask]))
    sample_means: list[float] = []
    for _ in range(std_sample):
        sub_mask = flip_true_values(mask, percentage=std_percentage)
        if np.any(sub_mask):
            sample_means.append(float(np.mean(losses[sub_mask])))
    std_val = float(np.std(sample_means)) if sample_means else 0.0
    return mean_val + lamba * std_val


def sample_theta_uniformly(
    middles: Sequence[float], delta: float, k: int
) -> np.ndarray:
    """Uniformly sample ``k`` angular vectors inside the hypercube centered at ``middles``."""
    middles_arr = np.asarray(middles, dtype=float)
    n = len(middles_arr)
    lows = middles_arr - delta / 2.0
    highs = middles_arr + delta / 2.0

    samples = np.empty((k, n), dtype=float)
    for i in range(n):
        samples[:, i] = np.random.uniform(low=lows[i], high=highs[i], size=k)
    return samples


def get_sample_n_bins(dim: int) -> int:
    """Choose the number of angular bins per dimension for Bayesian MAP."""
    if dim < 4:
        return 4
    if dim <= 6:
        return 2
    warnings.warn(
        f"Dimension {dim} > 6 is not officially supported for binned Bayesian MAP; "
        "using 2 bins per dimension may degrade results.",
        UserWarning,
        stacklevel=2,
    )
    return 2


def find_closest_datasets(
    all_datasets: Sequence[str], accuracy_dict: dict[str, float]
) -> tuple[str, str]:
    """Return the pair of datasets with the smallest absolute accuracy difference."""
    if len(all_datasets) < 2:
        raise ValueError("Need at least two datasets to find the closest pair.")

    closest_pair: tuple[str, str] = (all_datasets[0], all_datasets[1])
    min_diff = float("inf")

    for i in range(len(all_datasets)):
        for j in range(i + 1, len(all_datasets)):
            ds1, ds2 = all_datasets[i], all_datasets[j]
            diff = abs(accuracy_dict[ds1] - accuracy_dict[ds2])
            if diff < min_diff:
                min_diff = diff
                closest_pair = (ds1, ds2)

    return closest_pair
