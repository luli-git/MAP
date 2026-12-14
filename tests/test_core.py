"""Tests for core MAP algorithms (quadratic surrogate and Bayesian pipeline)."""

from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from map.core import (
    bayesian_compute_score_per_bin,
    bayesian_pipeline,
    choose_activation,
    fit_quadratic_functions,
    fit_quadratic_model,
    get_scaling_metric_pairs,
    quadratic_model,
    r_distribution,
    sigmoid,
    softplus,
)


class TestCore(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(123)

    def test_activations_are_numerically_stable(self) -> None:
        self.assertAlmostEqual(float(sigmoid(0.0)), 0.5)
        self.assertTrue(np.isfinite(sigmoid(1000.0)))
        self.assertTrue(np.isfinite(sigmoid(-1000.0)))
        self.assertTrue(np.isfinite(softplus(1000.0)))
        self.assertAlmostEqual(float(softplus(1000.0)), 1000.0)
        self.assertIs(choose_activation("accuracy"), sigmoid)
        self.assertIs(choose_activation("loss"), softplus)
        with self.assertRaises(ValueError):
            choose_activation("f1")

    def test_quadratic_model_fit_recovers_true_parameters(self) -> None:
        true_params = np.array([-1.2, -0.8, 0.5, 1.4, 0.9, -0.3])
        X = np.random.uniform(0.0, 1.0, size=(30, 2))
        y = quadratic_model(X.T, true_params, activation=sigmoid)

        fitted = fit_quadratic_model(X, y, dimension=2, activation=sigmoid)
        self.assertIsNotNone(fitted)
        np.testing.assert_allclose(fitted, true_params, atol=1e-4)

    def test_fit_quadratic_functions_respects_metric_type_and_saves_params(self) -> None:
        true_params_a = np.array([-0.5, -0.3, 0.2, 0.7, 0.4, 0.1])
        true_params_b = np.array([-0.4, -0.6, 0.1, 0.3, 0.8, 0.2])
        X = np.random.uniform(0.0, 1.0, size=(20, 2))
        y_a = quadratic_model(X.T, true_params_a, activation=softplus)
        y_b = quadratic_model(X.T, true_params_b, activation=softplus)

        results = {
            str(i): {
                "models": {"TaskA": float(X[i, 0]), "TaskB": float(X[i, 1])},
                "evals": {
                    "TaskA": {"accuracy": 0.5, "loss": float(y_a[i])},
                    "TaskB": {"accuracy": 0.5, "loss": float(y_b[i])},
                },
            }
            for i in range(len(X))
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = SimpleNamespace(
                zeroshot_merge_models=["TaskA", "TaskB"],
                zeroshot_eval_datasets=["TaskA", "TaskB"],
                metric_type="loss",
                results_path=tmpdir,
                exp_id="exp_loss",
            )
            params, err = fit_quadratic_functions(
                cfg, activation=softplus, scaling_coefficients_results=results
            )
            self.assertFalse(err)
            self.assertEqual(len(params), 2)
            np.testing.assert_allclose(params[0], true_params_a, atol=1e-3)
            np.testing.assert_allclose(params[1], true_params_b, atol=1e-3)
            self.assertTrue(
                os.path.exists(
                    os.path.join(tmpdir, "exp_loss", "TaskA_TaskB_params.json")
                )
            )

    def test_r_distribution_supports_gaussian_uniform_and_heuristic(self) -> None:
        g = r_distribution(10, "gaussian", {"mean": 0.5, "std": 0.1})
        u = r_distribution(10, "uniform", {"min": 0.2, "max": 0.8})
        h = r_distribution(10, "heuristic", {"min": 0.2, "max": 0.8})
        for arr in (g, u, h):
            self.assertEqual(arr.shape, (10,))
            self.assertTrue(np.all(arr >= 0.0) and np.all(arr <= 1.5))

    def test_bayesian_pipeline_samples_requested_number_of_points(self) -> None:
        X = np.random.uniform(0.05, 1.0, size=(20, 2))
        params = np.array([-0.5, -0.5, 0.1, 0.6, 0.6, 0.0])
        targets = quadratic_model(X.T, params, activation=sigmoid) + np.random.normal(
            0.0, 0.02, size=20
        )

        bin_score, bin_size = bayesian_compute_score_per_bin(
            data=X,
            nb_task=1,
            params=params,
            sampled_n_bins=4,
            ground_truth_target=targets,
            quadratic_model_func=quadratic_model,
            activation=sigmoid,
        )
        self.assertEqual(len(bin_score), 4)
        self.assertGreater(bin_size, 0.0)

        new_points, posterior = bayesian_pipeline(
            data=X,
            nb_task=1,
            params=params,
            sampled_n_bins=4,
            ground_truth_target=targets,
            activation=sigmoid,
            points_to_sample=8,
            r_dist_type="uniform",
            r_dist_info={"min": 0.2, "max": 0.8},
        )
        self.assertEqual(new_points.shape, (8, 2))
        self.assertAlmostEqual(sum(posterior.values()), 1.0, places=5)

    def test_get_scaling_metric_pairs_alignment(self) -> None:
        eval_dict = {
            "0": {
                "models": {"A": 0.2, "B": 0.8},
                "evals": {"A": {"accuracy": 0.7}, "B": {"accuracy": 0.9}},
            },
            "1": {
                "models": {"A": 0.5, "B": 0.5},
                "evals": {"A": {"accuracy": 0.8}, "B": {"accuracy": 0.85}},
            },
        }
        metrics, scalings = get_scaling_metric_pairs(eval_dict, "accuracy")
        self.assertEqual(metrics.shape, (2, 2))
        self.assertEqual(scalings.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
