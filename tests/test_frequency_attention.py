import importlib.util
import math
from pathlib import Path
import unittest
import torch

_path = Path(__file__).resolve().parents[1] / "clip" / "attention.py"
_spec = importlib.util.spec_from_file_location("dfa_frequency_attention", _path)
_attention = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_attention)


class FrequencyAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.layer = _attention.MultiheadAttention(8, 2, dropout=0.0).eval()
        self.tokens = torch.randn(5, 2, 8)

    def test_identity_attention_has_zero_residual(self):
        mask = torch.full((5, 5), float("-inf"))
        mask.fill_diagonal_(0)
        _, low, high = self.layer(
            self.tokens,
            self.tokens,
            self.tokens,
            attn_mask=mask,
            need_high_weights=True,
        )
        torch.testing.assert_close(low, torch.eye(5).expand(2, -1, -1))
        torch.testing.assert_close(high, torch.full_like(high, 1.0 / 5))

    def test_uniform_attention_uses_centered_values(self):
        with torch.no_grad():
            self.layer.in_proj_weight.zero_()
            self.layer.in_proj_weight[16:].copy_(torch.eye(8))
            self.layer.in_proj_bias.zero_()
        _, _, high = self.layer(
            self.tokens, self.tokens, self.tokens, need_high_weights=True
        )
        values = self.tokens.permute(1, 0, 2).reshape(2, 5, 2, 4).permute(0, 2, 1, 3)
        centered = values - values.mean(dim=2, keepdim=True)
        expected = centered @ centered.transpose(-1, -2) / math.sqrt(4)
        expected = expected.softmax(dim=-1).mean(dim=1)
        torch.testing.assert_close(high, expected)
        shifted = self.tokens + torch.randn(1, 2, 8)
        _, _, shifted_high = self.layer(
            shifted, shifted, shifted, need_high_weights=True
        )
        torch.testing.assert_close(shifted_high, high)

    def test_high_branch_preserves_standard_outputs(self):
        output, low = self.layer(self.tokens, self.tokens, self.tokens)
        high_output, high_low, _ = self.layer(
            self.tokens, self.tokens, self.tokens, need_high_weights=True
        )
        torch.testing.assert_close(high_output, output, rtol=0, atol=0)
        torch.testing.assert_close(high_low, low, rtol=0, atol=0)

    def test_masked_high_affinity_has_finite_gradients(self):
        tokens = self.tokens.clone().requires_grad_()
        padding = torch.zeros(2, 5, dtype=torch.bool)
        padding[:, -1] = True
        _, _, high = self.layer(
            tokens, tokens, tokens, key_padding_mask=padding, need_high_weights=True
        )
        self.assertEqual(tuple(high.shape), (2, 5, 5))
        self.assertTrue(torch.isfinite(high).all().item())
        torch.testing.assert_close(high.sum(dim=-1), torch.ones(2, 5))
        (high * torch.randn_like(high)).sum().backward()
        for grad in (tokens.grad, self.layer.in_proj_weight.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all().item())
            self.assertGreater(grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
