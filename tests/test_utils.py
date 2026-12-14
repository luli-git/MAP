"""Tests for MAP utility functions."""

from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")

from map.utils import (
    batch_cartesian_to_hyperspherical,
    batch_hyperspherical_to_cartesian,
    find_closest_datasets,
    flip_true_values,
    get_hex_time,
    get_scaling_from_pf,
    hex_to_time,
    load_pf,
    mean_plus_half_std,
    normalize_dict,
    plot_pareto_front_curves,
    prepare_metric,
    prepare_scaling,
    read_config,
    sample_keys,
    save_pf,
    softmax,
)


class TestUtils(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(0)

    def test_read_config_yaml_and_json(self) -> None:
        yaml_cfg = read_config("configs/example_preference.yaml")
        self.assertAlmostEqual(yaml_cfg["SUN397Val"], 0.1)
        self.assertAlmostEqual(yaml_cfg["CarsVal"], 0.4)

        yaml_8 = read_config("configs/example_preference_8task.yaml")
        self.assertEqual(len(yaml_8), 8)
        self.assertIn("MNISTVal", yaml_8)

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            tmp.write('{"A": 1, "B": 2}')
            tmp_path = tmp.name
        try:
            json_cfg = read_config(tmp_path)
            self.assertEqual(json_cfg, {"A": 1, "B": 2})
        finally:
            os.remove(tmp_path)

    def test_save_and_load_pf_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            args = SimpleNamespace(
                results_path=tmpdir,
                exp_id="exp1",
                zeroshot_merge_models=["TaskA", "TaskB"],
            )
            pts = np.array([[0.8, 0.7], [0.9, 0.6]])
            vars_ = np.array([[0.4, 0.6], [0.8, 0.2]])
            saved_path = save_pf(pts, vars_, args)
            loaded_pts, loaded_vars = load_pf(saved_path)
            np.testing.assert_allclose(loaded_pts, pts)
            np.testing.assert_allclose(loaded_vars, vars_)

    def test_hyperspherical_roundtrip(self) -> None:
        points = np.array(
            [
                [0.3, 0.4, 0.5],
                [0.8, 0.1, 0.2],
                [0.2, 0.9, 0.6],
            ]
        )
        phi, r = batch_cartesian_to_hyperspherical(points)
        reconstructed = batch_hyperspherical_to_cartesian(phi, r)
        np.testing.assert_allclose(reconstructed, points, atol=1e-7)

    def test_flip_true_values_does_not_mutate_input(self) -> None:
        mask = np.array([True, True, True, True, True, False, False, False])
        original = mask.copy()
        flipped = flip_true_values(mask, percentage=40)
        np.testing.assert_array_equal(mask, original)
        self.assertEqual(int(np.sum(flipped)), 3)

    def test_mean_plus_half_std_preserves_mask_across_samples(self) -> None:
        mask = np.array([True] * 10)
        losses = np.linspace(0.1, 1.0, 10)
        score = mean_plus_half_std(mask, losses, lamba=0.5, std_percentage=20, std_sample=25)
        self.assertTrue(np.isfinite(score))
        self.assertTrue(np.all(mask))

    def test_softmax_and_normalize_dict_all_neg_inf(self) -> None:
        probs = softmax(np.array([-np.inf, -np.inf, -np.inf]))
        np.testing.assert_allclose(probs, np.array([1 / 3, 1 / 3, 1 / 3]))

        norm = normalize_dict({"a": -np.inf, "b": -np.inf})
        self.assertAlmostEqual(sum(norm.values()), 1.0)
        sampled = sample_keys(norm, 10)
        self.assertEqual(sum(sampled.values()), 10)

    def test_get_scaling_from_pf(self) -> None:
        pts = np.array([[0.9, 0.2], [0.6, 0.6], [0.2, 0.9]])
        vars_ = np.array([[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]])
        chosen = get_scaling_from_pf(pts, vars_, [0.9, 0.1], higher=True)
        np.testing.assert_allclose(chosen, [0.9, 0.1])

        chosen_low = get_scaling_from_pf(pts, vars_, [0.9, 0.1], higher=False)
        np.testing.assert_allclose(chosen_low, [0.1, 0.9])

    def test_prepare_scaling_and_metric(self) -> None:
        data = {
            "0": {
                "models": {"A": 0.2, "B": 0.8},
                "evals": {"A": {"accuracy": 0.7, "loss": 0.5}, "B": {"accuracy": 0.9, "loss": 0.2}},
            },
            "1": {
                "models": {"A": 0.6, "B": 0.4},
                "evals": {"A": {"accuracy": 0.85, "loss": 0.3}, "B": {"accuracy": 0.75, "loss": 0.4}},
            },
        }
        X = prepare_scaling(data)
        y = prepare_metric(data, "accuracy")
        self.assertEqual(X.shape, (2, 2))
        self.assertEqual(y.shape, (2, 2))

    def test_hex_time_roundtrip(self) -> None:
        hex_ts = get_hex_time(ms=False)
        formatted = hex_to_time(hex_ts, ms=False)
        self.assertRegex(formatted, r"^\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}$")

    def test_find_closest_datasets(self) -> None:
        acc = {"A": 0.75, "B": 0.76, "C": 0.95}
        self.assertEqual(find_closest_datasets(["A", "B", "C"], acc), ("A", "B"))

    def test_plot_pareto_front_curves_saves_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fig_path = os.path.join(tmpdir, "pf.png")
            plot_pareto_front_curves(
                pareto_points=np.array([[0.7, 0.8], [0.8, 0.7]]),
                Y=np.array([[0.5, 0.6], [0.7, 0.8], [0.8, 0.7]]),
                xy_labels=["A", "B"],
                title="Custom Title",
                accu1=0.85,
                accu2=0.90,
                path_to_save_fig=fig_path,
            )
            self.assertTrue(os.path.exists(fig_path))
            self.assertGreater(os.path.getsize(fig_path), 0)


if __name__ == "__main__":
    unittest.main()
