"""Tests for task-vector merging and task_vectors path/import integration."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from map.evaluation import _import_task_vectors_eval_deps
from map.merging import (
    ensure_task_vectors_on_path,
    get_merged_model,
    get_merged_model_from_vectors,
    scale_task_vector,
    sum_task_vectors,
    tv_merge_to_pretrain,
)


class _UpstreamStyleTaskVector:
    """Minimal replica of upstream mlfoundations/task_vectors.TaskVector (no .scale())."""

    def __init__(self, pretrained_checkpoint=None, finetuned_checkpoint=None, vector=None):
        if vector is not None:
            self.vector = vector
        else:
            pre = torch.load(pretrained_checkpoint, weights_only=False).state_dict()
            ft = torch.load(finetuned_checkpoint, weights_only=False).state_dict()
            self.vector = {k: ft[k] - pre[k] for k in pre}

    def __add__(self, other):
        return _UpstreamStyleTaskVector(
            vector={k: self.vector[k] + other.vector[k] for k in self.vector}
        )

    def apply_to(self, pretrained_checkpoint, scaling_coef=1.0):
        model = torch.load(pretrained_checkpoint, weights_only=False)
        return tv_merge_to_pretrain(model, self.vector, scaling_coef=scaling_coef)


class TestMerging(unittest.TestCase):
    def test_upstream_task_vector_has_no_scale_method_and_merges_correctly(self) -> None:
        self.assertFalse(hasattr(_UpstreamStyleTaskVector, "scale"))

        base_model = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            base_model.weight.fill_(1.0)

        vec_a = {"weight": torch.full((2, 2), 2.0)}
        vec_b = {"weight": torch.full((2, 2), 4.0)}

        with patch("map.merging._import_task_vector", return_value=_UpstreamStyleTaskVector):
            merged = get_merged_model_from_vectors(
                [vec_a, vec_b], base_model, scaling=[0.5, 0.25]
            )

        # 1.0 + 0.5 * 2.0 + 0.25 * 4.0 = 3.0
        torch.testing.assert_close(merged.weight, torch.full((2, 2), 3.0))
        # Ensure original pretrained model was not mutated
        torch.testing.assert_close(base_model.weight, torch.full((2, 2), 1.0))

    def test_get_merged_model_from_checkpoints_without_scale_method(self) -> None:
        base = torch.nn.Linear(2, 2, bias=False)
        ft_a = torch.nn.Linear(2, 2, bias=False)
        ft_b = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            base.weight.fill_(1.0)
            ft_a.weight.fill_(3.0)  # delta = +2.0
            ft_b.weight.fill_(5.0)  # delta = +4.0

        with tempfile.TemporaryDirectory() as tmpdir:
            p_base = os.path.join(tmpdir, "zeroshot.pt")
            p_a = os.path.join(tmpdir, "a.pt")
            p_b = os.path.join(tmpdir, "b.pt")
            torch.save(base, p_base)
            torch.save(ft_a, p_a)
            torch.save(ft_b, p_b)

            with patch("map.merging._import_task_vector", return_value=_UpstreamStyleTaskVector):
                merged = get_merged_model(p_base, [p_a, p_b], scaling=[0.5, 0.25])

            torch.testing.assert_close(merged.weight, torch.full((2, 2), 3.0))

    def test_scale_and_sum_task_vectors(self) -> None:
        tv1 = _UpstreamStyleTaskVector(vector={"w": torch.tensor([2.0, 4.0])})
        tv2 = _UpstreamStyleTaskVector(vector={"w": torch.tensor([1.0, 3.0])})
        total = sum_task_vectors(
            [scale_task_vector(tv1, 0.5), scale_task_vector(tv2, 2.0)]
        )
        torch.testing.assert_close(total.vector["w"], torch.tensor([3.0, 8.0]))

        with self.assertRaises(ValueError):
            sum_task_vectors([])

    def test_ensure_task_vectors_on_path_adds_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tv_dir = Path(tmpdir) / "task_vectors"
            tv_dir.mkdir()
            orig_cwd = os.getcwd()
            orig_path = list(sys.path)
            try:
                # Explicit search_roots isolates discovery from repo root
                found_explicit = ensure_task_vectors_on_path(search_roots=[tmpdir])
                self.assertIsNotNone(found_explicit)
                self.assertEqual(found_explicit.resolve(), tv_dir.resolve())
                self.assertIn(str(found_explicit), sys.path)

                # Default order checks cwd before repo_root
                sys.path[:] = orig_path
                os.chdir(tmpdir)
                found_cwd = ensure_task_vectors_on_path()
                self.assertIsNotNone(found_cwd)
                self.assertEqual(found_cwd.resolve(), tv_dir.resolve())
                self.assertIn(str(found_cwd), sys.path)
            finally:
                os.chdir(orig_cwd)
                sys.path[:] = orig_path

    def test_evaluation_import_error_preserves_inner_cause(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tv_dir = Path(tmpdir) / "task_vectors"
            (tv_dir / "src").mkdir(parents=True)
            (tv_dir / "__init__.py").write_text("", encoding="utf-8")
            (tv_dir / "src" / "__init__.py").write_text("", encoding="utf-8")
            (tv_dir / "src" / "utils.py").write_text(
                "import nonexistent_inner_pkg_xyz\n", encoding="utf-8"
            )
            with patch(
                "map.evaluation.ensure_task_vectors_on_path", return_value=tv_dir
            ):
                orig_path = list(sys.path)
                sys.path.insert(0, str(tv_dir))
                sys.path.insert(0, str(tv_dir.parent))
                try:
                    with self.assertRaises(ImportError) as ctx:
                        _import_task_vectors_eval_deps()
                    self.assertIn("nonexistent_inner_pkg_xyz", str(ctx.exception))
                    self.assertNotIn("git clone", str(ctx.exception))
                finally:
                    sys.path[:] = orig_path
                    for mod in list(sys.modules):
                        if mod == "task_vectors" or mod.startswith("task_vectors."):
                            del sys.modules[mod]


if __name__ == "__main__":
    unittest.main()
