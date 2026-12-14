"""Tests for scaling coefficient sampling."""

from __future__ import annotations

import unittest

import numpy as np

from map.sampling import Sampling


class TestSampling(unittest.TestCase):
    def setUp(self) -> None:
        np.random.seed(42)

    def test_combined_points_zero_isotropic_and_onehot_prop(self) -> None:
        sampler = Sampling(dimension=3)
        points = sampler.generate_combined_points(
            total_points=20, prop_isotropic=0.0, prop_onehot=0.0, include_onehot=True
        )
        self.assertEqual(points.shape, (20, 3))
        self.assertTrue(np.all(points >= 0.0) and np.all(points <= 1.0))

    def test_combined_points_without_onehot(self) -> None:
        sampler = Sampling(dimension=2)
        points = sampler.generate_combined_points(
            total_points=12, prop_isotropic=0.25, prop_onehot=0.25, include_onehot=False
        )
        self.assertEqual(points.shape, (12, 2))
        self.assertTrue(np.all(points >= 0.0) and np.all(points <= 1.0))

    def test_combined_points_nested_default_config(self) -> None:
        sampler = Sampling(dimension=2)
        points = sampler.generate_combined_points(
            total_points=20, prop_isotropic=0.2, prop_onehot=0.0, include_onehot=True
        )
        self.assertEqual(points.shape, (20, 2))

    def test_invalid_dimension_raises(self) -> None:
        with self.assertRaises(ValueError):
            Sampling(dimension=0)

    def test_too_few_points_with_onehot_raises(self) -> None:
        sampler = Sampling(dimension=4)
        with self.assertRaises(ValueError):
            sampler.generate_combined_points(
                total_points=4, prop_isotropic=0.0, prop_onehot=0.0, include_onehot=True
            )


if __name__ == "__main__":
    unittest.main()
