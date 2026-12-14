"""Sampling utilities for generating model-merging scaling coefficients."""

from __future__ import annotations

import numpy as np


class Sampling:
    """Sampler for generating scaling coefficient vectors in ``[0, 1]^d``."""

    def __init__(self, dimension: int) -> None:
        if dimension < 1:
            raise ValueError(f"dimension must be >= 1, got {dimension}")
        self.dimension = dimension

    def generate_isotropic_points(self, count: int) -> np.ndarray:
        """Generate ``count`` points on the main diagonal ``c_1 = ... = c_d``."""
        if count <= 0:
            return np.empty((0, self.dimension), dtype=float)
        points = np.random.uniform(0.0, 1.0, count)
        return np.repeat(points[:, np.newaxis], self.dimension, axis=1)

    def generate_disturbed_isotropic_points(
        self, base_points: np.ndarray, count: int, std: float = 0.1
    ) -> np.ndarray:
        """Perturb randomly chosen isotropic base points with Gaussian noise."""
        if count <= 0:
            return np.empty((0, self.dimension), dtype=float)
        if base_points.shape[0] == 0:
            base_points = self.generate_isotropic_points(count)
        selected_indices = np.random.choice(base_points.shape[0], size=count)
        disturbed = base_points[selected_indices, :] + np.random.normal(
            0.0, std, (count, self.dimension)
        )
        return np.clip(disturbed, 0.0, 1.0)

    def generate_onehot_points(self, count: int) -> np.ndarray:
        """Generate the standard basis (one-hot) scaling vectors."""
        if count < self.dimension:
            raise ValueError(
                f"Count ({count}) must be at least the dimension ({self.dimension}) "
                "to cover all one-hot vectors."
            )
        return np.eye(self.dimension, dtype=float)

    def generate_disturbed_onehot_points(
        self, base_points: np.ndarray, count: int, std: float = 0.1
    ) -> np.ndarray:
        """Perturb randomly chosen one-hot base points with Gaussian noise."""
        if count <= 0:
            return np.empty((0, self.dimension), dtype=float)
        if base_points.shape[0] == 0:
            base_points = np.eye(self.dimension, dtype=float)
        selected_indices = np.random.choice(
            base_points.shape[0], size=count, replace=True
        )
        disturbed = base_points[selected_indices, :] + np.random.normal(
            0.0, std, (count, self.dimension)
        )
        return np.clip(disturbed, 0.0, 1.0)

    def generate_adjusted_nd_points(
        self, n_points: int, exclude_onehot: bool = True
    ) -> np.ndarray:
        """Sample up to ``n_points`` non-isotropic, off-simplex grid points in ``[0, 1]^d``."""
        if n_points <= 0:
            return np.empty((0, self.dimension), dtype=float)

        grid_size = max(2, int(np.ceil(np.power(n_points / 0.5, 1.0 / self.dimension))))
        while True:
            grid_points = (
                np.indices([grid_size] * self.dimension)
                .reshape(self.dimension, -1)
                .T
                / (grid_size - 1)
            )
            onehot_filter = (
                ~np.apply_along_axis(self.is_onehot, 1, grid_points)
                if exclude_onehot
                else np.ones(len(grid_points), dtype=bool)
            )
            sum_to_one_filter = ~np.isclose(np.sum(grid_points, axis=1), 1.0)
            if self.dimension > 1:
                isotropic_filter = ~np.all(
                    np.isclose(grid_points, grid_points[:, [0]]), axis=1
                )
            else:
                isotropic_filter = np.ones(len(grid_points), dtype=bool)

            mask = onehot_filter & sum_to_one_filter & isotropic_filter
            filtered_points = grid_points[mask]
            if len(filtered_points) >= n_points or grid_size >= 64:
                break
            grid_size += 1

        if len(filtered_points) > n_points:
            indices = np.random.choice(len(filtered_points), n_points, replace=False)
            filtered_points = filtered_points[indices]
        return filtered_points

    @staticmethod
    def is_onehot(point: np.ndarray) -> bool:
        """Return True if ``point`` is a standard basis vector."""
        return bool(
            (np.sum(point == 1) == 1) and (np.sum(point == 0) == len(point) - 1)
        )

    def generate_combined_points(
        self,
        total_points: int,
        prop_isotropic: float = 0.0,
        prop_onehot: float = 0.0,
        include_onehot: bool = True,
    ) -> np.ndarray:
        """Combine one-hot, isotropic, perturbed, and adjusted grid points."""
        if prop_isotropic < 0 or prop_onehot < 0 or prop_isotropic + prop_onehot > 1.0:
            raise ValueError(
                "prop_isotropic and prop_onehot must be non-negative and sum to <= 1.0"
            )

        remaining_points = total_points
        point_blocks: list[np.ndarray] = []

        if include_onehot:
            onehot_points = self.generate_onehot_points(self.dimension)
            remaining_points -= self.dimension
            if remaining_points <= 0:
                raise ValueError(
                    f"total_points ({total_points}) must be greater than dimension "
                    f"({self.dimension}) when include_onehot=True."
                )
            point_blocks.append(onehot_points)
        else:
            onehot_points = np.eye(self.dimension, dtype=float)

        isotropic_count = int(prop_isotropic * remaining_points)
        onehot_count = int(prop_onehot * remaining_points)
        grid_count = remaining_points - isotropic_count - onehot_count

        if isotropic_count > 0:
            base_iso_count = max(1, isotropic_count // 2)
            disturbed_iso_count = isotropic_count - base_iso_count
            isotropic_points = self.generate_isotropic_points(base_iso_count)
            point_blocks.append(isotropic_points)
            if disturbed_iso_count > 0:
                disturbed_isotropic_points = self.generate_disturbed_isotropic_points(
                    isotropic_points, disturbed_iso_count
                )
                point_blocks.append(disturbed_isotropic_points)

        if onehot_count > 0:
            disturbed_onehot_points = self.generate_disturbed_onehot_points(
                onehot_points, onehot_count
            )
            point_blocks.append(disturbed_onehot_points)

        if grid_count > 0:
            grid_points = self.generate_adjusted_nd_points(grid_count)
            point_blocks.append(grid_points)

        if not point_blocks:
            return np.empty((0, self.dimension), dtype=float)
        return np.vstack(point_blocks)
