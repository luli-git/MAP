"""Tests for CLI argument parsing."""

from __future__ import annotations

import unittest

from map.cli import parse_arguments


class TestCLI(unittest.TestCase):
    def test_defaults_parse_without_duplicate_flag_error(self) -> None:
        args = parse_arguments([])
        self.assertEqual(args.method, "nested")
        self.assertEqual(args.metric_type, "accuracy")
        self.assertEqual(args.preference, "configs/example_preference.yaml")
        self.assertIsNone(args.points)
        self.assertIsNotNone(args.exp_id)
        self.assertIn(args.device, {"cpu", "cuda"})
        self.assertEqual(args.bayes_iter, 3)
        self.assertIsNone(args.bayes_initial_pts)
        self.assertEqual(args.bayes_update_pts, 10)
        self.assertIsNone(args.single_task_accuracy)

    def test_method_and_points_aliases(self) -> None:
        args = parse_arguments(
            [
                "--method",
                "MAP",
                "--point",
                "18",
                "--metric-type",
                "LOSS",
                "--zeroshot-merge-models",
                "SUN397Val",
                "CarsVal",
            ]
        )
        self.assertEqual(args.method, "map")
        self.assertEqual(args.points, 18)
        self.assertEqual(args.metric_type, "loss")
        self.assertEqual(args.zeroshot_merge_models, ["SUN397Val", "CarsVal"])

    def test_invalid_method_exits(self) -> None:
        with self.assertRaises(SystemExit):
            parse_arguments(["--method", "unknown"])

    def test_single_task_accuracy_flag(self) -> None:
        args = parse_arguments(["--single-task-accuracy", "configs/my_acc.yaml"])
        self.assertEqual(args.single_task_accuracy, "configs/my_acc.yaml")

    def test_single_load_collapses_to_string(self) -> None:
        args = parse_arguments(["--load", "/tmp/model.pt"])
        self.assertEqual(args.load, "/tmp/model.pt")

        args_multi = parse_arguments(["--load", "/tmp/a.pt,/tmp/b.pt"])
        self.assertEqual(args_multi.load, ["/tmp/a.pt", "/tmp/b.pt"])


if __name__ == "__main__":
    unittest.main()
