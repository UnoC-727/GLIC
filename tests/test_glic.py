"""Run with python -m unittest discover -s tests. Set GLIC_CHECKPOINT to test released weights."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from compressai.latent_codecs import GaussianConditionalLatentCodec
from torch import nn

import test as evaluation
import train
from glic_model import GLICModel
from glic_model.models.entropy import GLICGaussianCodec
from glic_model.layers.graph_feature_aggregation import GFA
from glic_model.utils.checkpoint import load_state_dict_from_checkpoint


class ToyCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        return {"x_hat": x * self.scale, "likelihoods": {"y": torch.full_like(x[:, :1], 0.5)}}

    def aux_loss(self):
        return self.scale.new_zeros(())


class GLICRegressionTests(unittest.TestCase):
    @patch("test.tqdm", lambda loader, **kwargs: loader)
    def test_forward_metrics_are_batch_independent(self):
        batch = torch.tensor([1., 0.1, 0.2]).view(3, 1, 1, 1).expand(3, 3, 16, 16)
        codec = ToyCodec()
        results = []
        for n in (1, 2, 3):
            loader = [(images, None) for images in batch.split(n)]
            results.append(evaluation.evaluate_forward(codec, loader, torch.device("cpu"), 16))
        for result in results:
            self.assertAlmostEqual(result.bpp, 1.0, places=5)
            self.assertAlmostEqual(result.psnr, results[0].psnr, places=5)

    def test_evaluation_restores_previous_mode(self):
        codec = ToyCodec()
        for training in (True, False):
            codec.train(training)
            batch = torch.ones(1, 3, 192, 192)
            train.evaluate(0, [batch], codec, train.RateDistortionLoss())
            self.assertEqual(codec.training, training)
            with self.assertRaisesRegex(RuntimeError, "invalid batch"):
                train.evaluate(0, [batch], codec, self._fail_eval)
            self.assertEqual(codec.training, training)

    @staticmethod
    def _fail_eval(output, target):
        raise RuntimeError("invalid batch")

    def test_training_loss_skips_unused_metric(self):
        target = torch.ones(1, 3, 16, 16)
        codec = ToyCodec()
        loss = train.RateDistortionLoss()
        with patch("train.ms_ssim", return_value=torch.tensor(0.9)) as metric:
            fast = loss(codec(target), target, compute_ms_ssim=False)
            metric.assert_not_called()
            full = loss(codec(target), target)
            metric.assert_called_once()
        self.assertTrue(torch.equal(full["loss"], fast["loss"]))

    def test_graph_fast_path_matches_grad_path(self):
        block = GFA(dim=24, depth=2, num_heads=3, window_size=4, sample_size=8,
                    graph_flags=True, top_k=16, diff_scales=1.5, stages=("GN", "GS"))
        block.eval()
        for batch in (1, 2):
            x = torch.randn(batch, 24, 16, 24)
            expected = block(x).detach()
            with torch.no_grad():
                torch.testing.assert_close(block(x), expected, rtol=0, atol=0)
        block.train()
        block(x).square().mean().backward()
        for name, param in block.named_parameters():
            if "cpb_mlp" in name:
                self.assertIsNotNone(param.grad)

    def test_entropy_compatibility(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                ref = GaussianConditionalLatentCodec(quantizer="ste").eval()
                fast = GLICGaussianCodec().eval()
                for codec in (ref, fast):
                    codec.gaussian_conditional.update_scale_table([0.11, 0.5, 1., 2.])
                    codec.to(device)
                gc = fast.gaussian_conditional
                ref_gc = ref.gaussian_conditional
                scales = torch.tensor([-1., 0.11, 0.49, 0.5, 0.51, 1., 2., 10.], device=device)
                self.assertTrue(torch.equal(gc.build_indexes(scales), ref_gc.build_indexes(scales)))
                y = torch.randn(2, 4, 4, 6, device=device)
                ctx = torch.randn(2, 8, 4, 6, device=device)
                a = ref.compress(y, ctx)
                b = fast.compress(y, ctx)
                self.assertEqual(a["strings"], b["strings"])
                self.assertTrue(torch.equal(a["y_hat"], b["y_hat"]))
                for codec, data in ((fast, a), (ref, b)):
                    dec = codec.decompress(data["strings"], data["shape"], ctx)
                    self.assertTrue(torch.equal(a["y_hat"], dec["y_hat"]))
                tables = gc.coding_tables()
                fast.load_state_dict(ref.state_dict(), strict=True)
                self.assertIsNot(gc.coding_tables(), tables)
                tables = gc.coding_tables()
                gc.update_scale_table([0.11, 0.4, 1., 2.], force=True)
                self.assertIsNot(gc.coding_tables(), tables)

    def test_checkpoint_wrappers(self):
        state = ToyCodec().state_dict()
        wrapped = {"module." + key: value for key, value in state.items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            for checkpoint in (state, {"state_dict": wrapped}, {"model_state_dict": state}):
                torch.save(checkpoint, path)
                loaded = load_state_dict_from_checkpoint(str(path), torch.device("cpu"))
                ToyCodec().load_state_dict(loaded, strict=True)

    @unittest.skipUnless(os.getenv("GLIC_CHECKPOINT"), "Set GLIC_CHECKPOINT to a released weight file")
    @torch.no_grad()
    def test_released_checkpoint(self):
        model = GLICModel().eval()
        train.load_pretrained(model, os.environ["GLIC_CHECKPOINT"])
        model.update()
        x = torch.rand(1, 3, 128, 128)
        y, *_ = model.energy(x)
        torch.testing.assert_close(y, model.g_a(x), rtol=0, atol=0)
        encoded = model.compress(x)
        decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
        self.assertEqual(decoded.shape, x.shape)
        self.assertTrue(torch.isfinite(decoded).all())
