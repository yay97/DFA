import ast
from contextlib import ExitStack
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "release_frequency", ROOT / "DFA_model/frequency.py"
)
frequency = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(frequency)


def load_definitions(path, names, namespace):
    tree = ast.parse(path.read_text())
    selected = ast.Module(
        body=[
            n
            for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
        ],
        type_ignores=[],
    )
    exec(compile(selected, str(path), "exec"), namespace)


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Module()
        self.visual.transformer = nn.Module()
        self.visual.transformer.layers = 12
        self.visual.transformer.resblocks = nn.ModuleList(
            [nn.Module() for _ in range(12)]
        )
        for block in self.visual.transformer.resblocks:
            block.ln_1 = nn.Identity()


class FakeQKV(nn.Module):
    def forward(self, tokens):
        return torch.cat((tokens, tokens, tokens), dim=-1)


class FakeDino(nn.Module):
    def __init__(self):
        super().__init__()
        block = nn.Module()
        block.attn = nn.Module()
        block.attn.qkv = FakeQKV()
        self.blocks = nn.ModuleList([block])

    def forward_features(self, image):
        count = image.shape[-2] // 14 * (image.shape[-1] // 14)
        tokens = torch.randn(image.shape[0], count + 5, 768)
        self.blocks[-1].attn.qkv(tokens)
        return {"x_norm_patchtokens": tokens[:, 5:]}


class SmallDecoder(nn.Module):
    def __init__(self, width, layers, heads, output_dim):
        super().__init__()
        self.classifier = nn.Conv2d(width, output_dim, 1)
        self.inputs = []

    def forward(self, features):
        self.inputs.append(features)
        return (self.classifier(features), [])


class DinoFrequencyIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            patch.object(torch.Tensor, "cuda", lambda tensor, *a, **k: tensor)
        )
        self.stack.enter_context(
            patch.object(nn.Module, "cuda", lambda module, *a, **k: module)
        )
        self.stack.enter_context(
            patch.object(torch.hub, "load", lambda *a, **k: FakeDino())
        )
        self.cam_calls = []
        namespace = {"torch": torch, "nn": nn, "F": F, "np": np, "os": os}
        load_definitions(
            ROOT / "DFA_model/projection.py", {"MLP", "MLP_Conv"}, namespace
        )
        namespace.update(
            {
                "clip": SimpleNamespace(load=lambda *a, **k: (FakeEncoder(), None)),
                "clip2": SimpleNamespace(load=lambda *a, **k: (FakeEncoder(), None)),
                "new_class_names": ["object_a", "object_b"],
                "BACKGROUND_CATEGORY": ["background"],
                "zeroshot_classifier": lambda names, *a: torch.randn(len(names), 512),
                "DecoderTransformer": SmallDecoder,
                "AffinityMLP": frequency.AffinityMLP,
                "split_decoder_frequency": frequency.split_decoder_frequency,
                "GradCAM": lambda **kwargs: SimpleNamespace(model=kwargs["model"]),
                "reshape_transform": lambda value: value,
                "PAR": lambda **kwargs: nn.Identity(),
                "generate_clip_fts": self.clip_features,
                "generate_clip_fts_2": self.clip_heads,
                "perform_single_voc_cam": self.cam,
                "generate_cam_label": lambda cams, keys, *a: {
                    "refined_cam": torch.stack(cams),
                    "keys": np.asarray(keys),
                },
                "_refine_cams": lambda *a: torch.tensor([[0, 1], [2, 1]]),
                "multi_scale_cam": lambda features: features,
            }
        )
        self.namespace = namespace
        load_definitions(
            ROOT / "DFA_model/dfa.py",
            {"dino_ft_process", "DFA"},
            namespace,
        )
        self.model = namespace["DFA"](
            num_classes=3,
            clip_model="unused",
            embedding_dim=8,
            in_channels=[768] * 4,
            dataset_root_path="unused",
            device="cpu",
        )
        self.image = torch.randn(2, 3, 32, 32)
        self.dino_image = torch.randn(2, 3, 28, 28)

    def clip_features(self, image, encoder, require_all_fts, return_high_aff):
        self.assertTrue(return_high_aff)
        batch = image.shape[0]
        tokens = image.shape[-2] // 16 * (image.shape[-1] // 16) + 1
        features = [torch.randn(tokens, batch, 768) for _ in range(11)]
        attention = [torch.rand(batch, tokens, tokens).softmax(-1) for _ in range(11)]
        high = [torch.rand(batch, tokens, tokens).softmax(-1) for _ in range(11)]
        return (features, attention, high, torch.randn(batch, tokens, 768))

    def clip_heads(self, image, encoder):
        batch = image.shape[0]
        tokens = image.shape[-2] // 16 * (image.shape[-1] // 16) + 1
        return (
            torch.rand(batch, tokens, tokens),
            torch.rand(batch, 12, tokens, tokens),
        )

    def cam(self, *args, **kwargs):
        self.cam_calls.append(kwargs)
        maps = [torch.rand(2, 2), torch.rand(2, 2)]
        return (maps, maps, [0, 1], 2, 2)

    def test_training_contract_and_joint_decoder_teachers(self):
        output = self.model(
            self.image, self.dino_image, ["a", "b"], return_frequency=True
        )
        self.assertEqual(len(output), 14)
        low_aff, high_aff, low, high = output[-4:]
        self.assertEqual(tuple(low_aff.shape), (2, 11, 4, 4))
        self.assertEqual(tuple(high_aff.shape), (2, 11, 4, 4))
        self.assertTrue(low_aff.requires_grad and high_aff.requires_grad)
        self.assertFalse(low.requires_grad or high.requires_grad)
        joint = torch.cat(self.model.decoder.inputs[-2:], dim=1)
        self.assertEqual(tuple(low.shape), (2, 16, 2, 2))
        torch.testing.assert_close(low + high, joint.detach())
        self.assertEqual(len(self.cam_calls), 2)
        torch.testing.assert_close(
            self.cam_calls[0]["low_frequency_affinity"], low_aff[0]
        )
        torch.testing.assert_close(
            self.cam_calls[0]["high_frequency_affinity"], high_aff[0]
        )

    def test_frequency_heads_receive_gradients_and_optimizer_updates(self):
        output = self.model(
            self.image, self.dino_image, ["a", "b"], return_frequency=True
        )
        low_aff, high_aff, low, high = output[-4:]
        loss = frequency.get_low_freq_alignment_loss(
            low_aff, low
        ) + frequency.get_high_freq_rectification_loss(high_aff, high, output[3])
        groups = self.model.get_param_groups()
        parameters = [p for group in groups for p in group]
        self.assertEqual(len(parameters), len({id(p) for p in parameters}))
        for head in (self.model.low_affinity_mlp, self.model.high_affinity_mlp):
            self.assertTrue(
                {id(p) for p in head.parameters()} <= {id(p) for p in parameters}
            )
        before = [
            head.mlp[-1].weight.detach().clone()
            for head in (self.model.low_affinity_mlp, self.model.high_affinity_mlp)
        ]
        optimizer = torch.optim.AdamW(parameters, lr=0.001)
        optimizer.zero_grad()
        loss.backward()
        for head in (self.model.low_affinity_mlp, self.model.high_affinity_mlp):
            grad = head.mlp[-1].weight.grad
            self.assertTrue(torch.isfinite(grad).all().item())
            self.assertGreater(grad.abs().sum().item(), 0)
        optimizer.step()
        for old, head in zip(
            before, (self.model.low_affinity_mlp, self.model.high_affinity_mlp)
        ):
            self.assertGreater(
                (head.mlp[-1].weight.detach() - old).abs().sum().item(), 0
            )

    def test_inference_preserves_original_ten_outputs(self):
        self.model.eval()
        output = self.model(self.image, self.dino_image, ["a", "b"], mode="val")
        self.assertEqual(len(output), 10)
        torch.testing.assert_close(output[2], (output[0] + output[1]) / 2)
        self.assertEqual(tuple(output[3].shape), (2, 2, 2))


if __name__ == "__main__":
    unittest.main()
