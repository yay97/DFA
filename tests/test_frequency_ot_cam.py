import ast
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import torch
import torch.nn.functional as F

_path = Path(__file__).resolve().parents[1] / "clip" / "frequency_cam.py"
_tree = ast.parse(_path.read_text())
_helpers = ast.Module(
    body=[
        node
        for node in _tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "sinkhorn_transport",
            "collapse_affinity",
            "generate_frequency_guided_ot_cam",
        }
    ],
    type_ignores=[],
)
_namespace = {"torch": torch, "F": F}
exec(compile(_helpers, str(_path), "exec"), _namespace)
generate_frequency_guided_ot_cam = _namespace["generate_frequency_guided_ot_cam"]


class FrequencyOTCamTests(unittest.TestCase):
    def test_single_foreground_class_skips_similarity_and_transport(self):
        similarity = Mock(side_effect=AssertionError("Single-class OT must be skipped"))
        transport = Mock(side_effect=AssertionError("Single-class OT must be skipped"))
        with patch.dict(
            _namespace,
            get_patch_text_similarity=similarity,
            sinkhorn_transport=transport,
        ):
            cam = generate_frequency_guided_ot_cam(
                None, torch.ones(1, 8), torch.eye(4), torch.eye(4), 2, 2, None
            )
        self.assertIsNone(cam)
        similarity.assert_not_called()
        transport.assert_not_called()

    def test_multiple_foreground_classes_keep_spatial_ot_cams(self):
        scores = torch.tensor(
            [[0.9, 0.1, 0.3], [0.8, 0.2, 0.4], [0.1, 0.9, 0.6], [0.2, 0.8, 0.7]]
        )
        for classes in (2, 3):
            with self.subTest(classes=classes):
                similarity = Mock(return_value=scores[:, :classes])
                with patch.dict(_namespace, get_patch_text_similarity=similarity):
                    cam = generate_frequency_guided_ot_cam(
                        None,
                        torch.ones(classes, 8),
                        torch.eye(4),
                        torch.eye(4),
                        2,
                        2,
                        None,
                    )
                similarity.assert_called_once()
                self.assertEqual(tuple(cam.shape), (classes, 2, 2))
                self.assertTrue(torch.isfinite(cam).all().item())
                flat = cam.flatten(1)
                torch.testing.assert_close(flat.max(dim=1).values, torch.ones(classes))
                self.assertTrue(
                    (flat.max(dim=1).values - flat.min(dim=1).values > 0.01)
                    .all()
                    .item()
                )

    def test_empty_foreground_set_keeps_existing_fallback(self):
        similarity = Mock(side_effect=AssertionError("Empty class set must be skipped"))
        with patch.dict(_namespace, get_patch_text_similarity=similarity):
            cam = generate_frequency_guided_ot_cam(
                None, torch.empty(0, 8), torch.eye(4), torch.eye(4), 2, 2, None
            )
        self.assertIsNone(cam)
        similarity.assert_not_called()


if __name__ == "__main__":
    unittest.main()
