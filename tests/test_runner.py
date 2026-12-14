"""Mocked end-to-end tests for MAPRunner (standard, Bayesian, and nested modes)."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
import numpy as np

matplotlib.use("Agg")

from map.cli import parse_arguments
from map.core import quadratic_model, sigmoid
from map.runner import MAPRunner


def _fake_pf(*args, **kwargs):
    return {
        "pareto_points": np.array([[0.90, 0.65], [0.80, 0.80], [0.65, 0.90]]),
        "pareto_decision_variables": np.array([[0.8, 0.2], [0.5, 0.5], [0.2, 0.8]]),
    }


class TestMAPRunner(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(7)

    def test_run_map_standard_flow(self) -> None:
        true_a = np.array([-0.8, -0.2, 0.1, 1.2, 0.3, 0.0])
        true_b = np.array([-0.2, -0.8, 0.1, 0.3, 1.2, 0.0])

        def fake_evaluate_scalings(scalings, cfg):
            out = {}
            for i, s in enumerate(scalings):
                out[str(i)] = {
                    "models": {"TaskA": float(s[0]), "TaskB": float(s[1])},
                    "evals": {
                        "TaskA": {"accuracy": float(quadratic_model(s, true_a, sigmoid))},
                        "TaskB": {"accuracy": float(quadratic_model(s, true_b, sigmoid))},
                    },
                }
            return out

        with tempfile.TemporaryDirectory() as tmpdir:
            args = parse_arguments(
                [
                    "--method",
                    "map",
                    "--zeroshot-merge-models",
                    "TaskA",
                    "TaskB",
                    "--zeroshot-eval-datasets",
                    "TaskA",
                    "TaskB",
                    "--results-path",
                    tmpdir,
                    "--exp-id",
                    "test_map",
                ]
            )
            runner = MAPRunner(args)
            with patch("map.runner.evaluate_scalings", side_effect=fake_evaluate_scalings), patch(
                "map.runner.find_pareto_front", side_effect=_fake_pf
            ):
                pf_pts, pf_vars = runner.run_MAP(args=args)

            self.assertEqual(pf_pts.shape, (3, 2))
            self.assertEqual(pf_vars.shape, (3, 2))
            # Default points for dim=2 is (2+1)*(2+2) = 12
            self.assertEqual(runner.scalings.shape, (12, 2))
            self.assertTrue(
                os.path.exists(
                    os.path.join(tmpdir, "test_map", "TaskA_TaskB_pareto_front.json")
                )
            )
            self.assertTrue(
                os.path.exists(os.path.join(tmpdir, "test_map", "pareto_front.png"))
            )

    def test_run_map_bayesian_updates_incrementally(self) -> None:
        true_params = {
            "TaskA": np.array([-0.7, -0.2, 0.1, 1.0, 0.2, 0.0]),
            "TaskB": np.array([-0.2, -0.7, 0.1, 0.2, 1.0, 0.0]),
        }
        seen_starts: list[int] = []

        def fake_eval_single(scalings, eval_dataset, task_vectors, pretrained_model, cfg, start=0):
            seen_starts.append(start)
            out = {}
            for i, s in enumerate(scalings):
                acc = float(quadratic_model(s, true_params[eval_dataset], sigmoid))
                out[str(start + i)] = {
                    "models": {"TaskA": float(s[0]), "TaskB": float(s[1])},
                    "evals": {eval_dataset: {"accuracy": acc}},
                }
            return out

        class FakeTaskVector:
            def __init__(self, pretrained, ft):
                self.vector = {}

        with tempfile.TemporaryDirectory() as tmpdir:
            args = parse_arguments(
                [
                    "--method",
                    "bayesian",
                    "--zeroshot-merge-models",
                    "TaskA",
                    "TaskB",
                    "--zeroshot-eval-datasets",
                    "TaskA",
                    "TaskB",
                    "--bayes-iter",
                    "3",
                    "--bayes-initial-pts",
                    "10",
                    "--bayes-update-pts",
                    "5",
                    "--results-path",
                    tmpdir,
                    "--exp-id",
                    "test_bayes",
                ]
            )
            runner = MAPRunner(args)
            with patch("map.runner._import_task_vector", return_value=FakeTaskVector), patch(
                "map.runner.torch.load", return_value=object()
            ), patch(
                "map.runner.evaluate_scalings_single", side_effect=fake_eval_single
            ), patch(
                "map.runner.find_pareto_front", side_effect=_fake_pf
            ):
                pf_pts, pf_vars = runner.run_MAP_Bayesian(args=args)

            self.assertEqual(pf_pts.shape, (3, 2))
            self.assertEqual(pf_vars.shape, (3, 2))
            # For each of 2 tasks: start=0 (10 pts), start=10 (5 pts), start=15 (5 pts)
            self.assertEqual(seen_starts, [0, 10, 15, 0, 10, 15])

    def test_run_map_nested_normalizes_accuracy_scale_and_merges_hierarchically(self) -> None:
        true_a = np.array([-0.6, -0.3, 0.1, 0.9, 0.3, 0.0])
        true_b = np.array([-0.3, -0.6, 0.1, 0.3, 0.9, 0.0])

        def fake_eval_nested(scalings, cfg, merge_dict):
            if len(scalings) == 1:
                return 0.82
            m0, m1 = cfg.zeroshot_merge_models
            out = {}
            for i, s in enumerate(scalings):
                out[str(i)] = {
                    "models": {m0: float(s[0]), m1: float(s[1])},
                    "evals": {
                        m0: {"accuracy": float(quadratic_model(s, true_a, sigmoid))},
                        m1: {"accuracy": float(quadratic_model(s, true_b, sigmoid))},
                    },
                }
            return out

        with tempfile.TemporaryDirectory() as tmpdir:
            args = parse_arguments(
                [
                    "--method",
                    "nested",
                    "--zeroshot-merge-models",
                    "SUN397Val",
                    "CarsVal",
                    "DTDVal",
                    "SVHNVal",
                    "--zeroshot-eval-datasets",
                    "SUN397Val",
                    "CarsVal",
                    "DTDVal",
                    "SVHNVal",
                    "--preference",
                    "configs/example_preference.yaml",
                    "--results-path",
                    tmpdir,
                    "--exp-id",
                    "test_nested",
                ]
            )
            runner = MAPRunner(args)
            # Pass percentage accuracies (0-100) to confirm automatic normalization to [0, 1]
            pct_accuracies = {
                "SUN397Val": 74.86,
                "CarsVal": 78.87,
                "DTDVal": 76.60,
                "SVHNVal": 96.50,
            }
            with patch(
                "map.runner.evaluate_scalings_nested", side_effect=fake_eval_nested
            ), patch("map.runner.find_pareto_front", side_effect=_fake_pf), patch(
                "map.runner.get_merged_model", return_value=None
            ):
                final_acc = runner.run_MAP_nested(pct_accuracies, args=args)

            # All values should be in [0, 1] and 3 pairwise merges should have occurred for 4 tasks
            self.assertEqual(len(final_acc), 4 + 3)
            for value in final_acc.values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
            self.assertTrue(
                os.path.exists(
                    os.path.join(tmpdir, "test_nested", "accuracy_dict.json")
                )
            )


if __name__ == "__main__":
    unittest.main()
