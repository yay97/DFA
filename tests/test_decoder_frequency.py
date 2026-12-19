import ast
import math
from pathlib import Path
import unittest
import torch

_path = Path(__file__).resolve().parents[1] / "DFA_model" / "frequency.py"
_tree = ast.parse(_path.read_text())
_helpers = ast.Module(
    body=[
        node
        for node in _tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"build_low_frequency_mask", "split_decoder_frequency"}
    ],
    type_ignores=[],
)
_namespace = {"torch": torch}
exec(compile(_helpers, str(_path), "exec"), _namespace)
build_low_frequency_mask = _namespace["build_low_frequency_mask"]
split_decoder_frequency = _namespace["split_decoder_frequency"]


class DecoderFrequencyTests(unittest.TestCase):
    def test_default_band_is_centered_on_dc(self):
        mask = build_low_frequency_mask(20, 20, 0.25, "cpu", torch.float32)
        expected = torch.zeros_like(mask)
        expected[:, :, 8:13, 8:13] = 1
        torch.testing.assert_close(mask, expected)

    def test_known_low_and_high_frequencies_are_separated(self):
        position = torch.arange(20, dtype=torch.float32)
        slow = torch.cos(2 * math.pi * 2 * position / 20)
        fast = torch.sin(2 * math.pi * 7 * position / 20)
        for axis in (-2, -1):
            with self.subTest(axis=axis):
                shape = (1, 1, 20, 1) if axis == -2 else (1, 1, 1, 20)
                expected_low = slow.reshape(shape).expand(1, 1, 20, 20)
                expected_high = fast.reshape(shape).expand(1, 1, 20, 20)
                low, high = split_decoder_frequency(expected_low + expected_high)
                torch.testing.assert_close(low, expected_low, atol=2e-06, rtol=1e-05)
                torch.testing.assert_close(high, expected_high, atol=2e-06, rtol=1e-05)

    def test_odd_even_and_rectangular_masks_preserve_real_signals(self):
        generator = torch.Generator().manual_seed(17)
        for height, width in ((20, 20), (16, 18), (19, 21), (20, 21), (1, 9)):
            for ratio in (0.0, 0.25, 0.5, 1.0):
                with self.subTest(shape=(height, width), ratio=ratio):
                    mask = build_low_frequency_mask(
                        height, width, ratio, "cpu", torch.float32
                    )
                    unshifted = torch.fft.ifftshift(mask, dim=(-2, -1))
                    neg_h = -torch.arange(height) % height
                    neg_w = -torch.arange(width) % width
                    paired = unshifted.index_select(-2, neg_h).index_select(-1, neg_w)
                    torch.testing.assert_close(unshifted, paired, atol=0, rtol=0)
                    feature = torch.randn(2, 3, height, width, generator=generator)
                    inverse = torch.fft.ifft2(torch.fft.fft2(feature) * unshifted)
                    self.assertLess(inverse.imag.abs().max().item(), 1e-06)

    def test_minimum_band_keeps_dc_and_full_band_keeps_input(self):
        feature = torch.randn(2, 3, 20, 21, generator=torch.Generator().manual_seed(19))
        low, high = split_decoder_frequency(feature, low_ratio=0.0)
        mean = feature.mean(dim=(-2, -1), keepdim=True).expand_as(feature)
        torch.testing.assert_close(low, mean, atol=1e-06, rtol=1e-05)
        torch.testing.assert_close(low + high, feature, atol=1e-06, rtol=1e-05)
        low, high = split_decoder_frequency(feature, low_ratio=1.0)
        torch.testing.assert_close(low, feature, atol=1e-06, rtol=1e-05)
        torch.testing.assert_close(high, torch.zeros_like(high), atol=1e-06, rtol=0)


if __name__ == "__main__":
    unittest.main()
