"""Mocked end-to-end tests for MAPRunner (standard, Bayesian, and nested modes)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
import numpy as np

matplotlib.use("Agg")

from map.cli import parse_arguments
from map.core import quadratic_model, sigmoid
from map.runner import MAPRunner, main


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

            # Verify final_params saved for ALL tasks (not overwritten by last task only)
            params_path = os.path.join(tmpdir, "test_bayes", "TaskA_TaskB_params.json")
            self.assertTrue(os.path.exists(params_path))
            with open(params_path, "r", encoding="utf-8") as f:
                saved_params = json.load(f)
            self.assertEqual(len(saved_params), 2)
            self.assertEqual(len(saved_params[0]), 6)
            self.assertEqual(len(saved_params[1]), 6)

    def test_run_map_bayesian_auto_initial_pts_and_validation_for_5_tasks(self) -> None:
        tasks = ["T1", "T2", "T3", "T4", "T5"]
        seen_init_counts: list[int] = []

        def fake_eval_single(scalings, eval_dataset, task_vectors, pretrained_model, cfg, start=0):
            if start == 0:
                seen_init_counts.append(len(scalings))
            out = {}
            for i, s in enumerate(scalings):
                acc = float(sigmoid(float(np.sum(s)) - 2.0))
                out[str(start + i)] = {
                    "models": {t: float(v) for t, v in zip(tasks, s)},
                    "evals": {eval_dataset: {"accuracy": acc}},
                }
            return out

        class FakeTaskVector:
            def __init__(self, pretrained, ft):
                self.vector = {}

        # Explicit too-small initial points (< 21 for 5D) must raise ValueError immediately
        bad_args = parse_arguments(
            [
                "--method",
                "bayesian",
                "--zeroshot-merge-models",
                *tasks,
                "--zeroshot-eval-datasets",
                *tasks,
                "--bayes-initial-pts",
                "15",
            ]
        )
        with self.assertRaises(ValueError):
            MAPRunner(bad_args).run_MAP_Bayesian(args=bad_args)

        # Default (None) automatically picks max(15, 21 + 1) = 22 initial points
        with tempfile.TemporaryDirectory() as tmpdir:
            auto_args = parse_arguments(
                [
                    "--method",
                    "bayesian",
                    "--zeroshot-merge-models",
                    *tasks,
                    "--zeroshot-eval-datasets",
                    *tasks,
                    "--bayes-iter",
                    "1",
                    "--results-path",
                    tmpdir,
                    "--exp-id",
                    "test_bayes_5d",
                ]
            )
            with patch("map.runner._import_task_vector", return_value=FakeTaskVector), patch(
                "map.runner.torch.load", return_value=object()
            ), patch(
                "map.runner.evaluate_scalings_single", side_effect=fake_eval_single
            ), patch(
                "map.runner.find_pareto_front", side_effect=_fake_pf
            ):
                MAPRunner(auto_args).run_MAP_Bayesian(args=auto_args)

            self.assertEqual(seen_init_counts, [22] * 5)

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

    def test_run_map_nested_custom_datasets_and_accuracy_config(self) -> None:
        true_a = np.array([-0.6, -0.3, 0.1, 0.9, 0.3, 0.0])
        true_b = np.array([-0.3, -0.6, 0.1, 0.3, 0.9, 0.0])

        def fake_eval_nested(scalings, cfg, merge_dict):
            if len(scalings) == 1:
                return 0.85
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
            pref_path = os.path.join(tmpdir, "pref.yaml")
            acc_path = os.path.join(tmpdir, "acc.yaml")
            with open(pref_path, "w", encoding="utf-8") as f:
                f.write("CustomA: 0.6\nCustomB: 0.4\n")
            with open(acc_path, "w", encoding="utf-8") as f:
                f.write("CustomA: 0.81\nCustomB: 0.79\n")

            # Missing custom dataset accuracies raises an actionable KeyError
            missing_args = parse_arguments(
                [
                    "--method",
                    "nested",
                    "--zeroshot-merge-models",
                    "CustomA",
                    "CustomB",
                    "--zeroshot-eval-datasets",
                    "CustomA",
                    "CustomB",
                    "--preference",
                    pref_path,
                ]
            )
            with self.assertRaises(KeyError) as ctx:
                MAPRunner(missing_args).run_MAP_nested({}, args=missing_args)
            self.assertIn("--single-task-accuracy", str(ctx.exception))

            # Passing --single-task-accuracy works via main()
            with patch(
                "map.runner.evaluate_scalings_nested", side_effect=fake_eval_nested
            ), patch("map.runner.find_pareto_front", side_effect=_fake_pf), patch(
                "map.runner.get_merged_model", return_value=None
            ):
                main(
                    [
                        "--method",
                        "nested",
                        "--zeroshot-merge-models",
                        "CustomA",
                        "CustomB",
                        "--zeroshot-eval-datasets",
                        "CustomA",
                        "CustomB",
                        "--preference",
                        pref_path,
                        "--single-task-accuracy",
                        acc_path,
                        "--results-path",
                        tmpdir,
                        "--exp-id",
                        "custom_nested",
                    ]
                )

            self.assertTrue(
                os.path.exists(
                    os.path.join(tmpdir, "custom_nested", "accuracy_dict.json")
                )
            )


if __name__ == "__main__":
    unittest.main()
