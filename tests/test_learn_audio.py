"""Spectral representation, reconstruction, and self-distillation regression checks.

Run: python -m unittest discover -s tests
"""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch

from dataloading import ComplexSpectrogram, ESC50Dataset
from learn_audio import TwoStepUNet2D, make_schedules
from losses import esd_loss, lsd_loss, psd_loss


class SpectralAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_compression_preserves_phase_and_channel_order(self):
        transform = ComplexSpectrogram(n_fft=64, hop_length=16)
        x = torch.randn(2, 1, 257)
        raw = torch.stft(x[:, 0], n_fft=64, hop_length=16,
                         window=transform.window, center=True,
                         pad_mode="constant", return_complex=True)
        encoded = transform(x)
        z = torch.complex(encoded[:, 0], encoded[:, 1])
        torch.testing.assert_close(z.abs(), raw.abs().pow(0.3))
        # Compare complex unit phasors without angle wrapping at +/- pi.
        mask = raw.abs() > 1e-5
        torch.testing.assert_close(z[mask] / z[mask].abs(), raw[mask] / raw[mask].abs())

    def test_round_trip_for_short_odd_and_full_length_audio(self):
        transform = ComplexSpectrogram()
        for length in (8, 127, 1025, 16000):
            with self.subTest(length=length):
                x = torch.randn(2, 1, length)
                restored = transform.inverse(transform(x), length=length)
                self.assertEqual(restored.shape, x.shape)
                torch.testing.assert_close(restored, x, atol=3e-6, rtol=1e-5)
        silence = torch.zeros(1, 16000)
        torch.testing.assert_close(transform.inverse(transform(silence), 16000), silence)

    def test_dataset_normalizes_before_stft_and_has_repeatable_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "audio").mkdir()
            (root / "meta").mkdir()
            wave = np.linspace(-0.2, 0.6, 100, dtype=np.float32)
            sf.write(root / "audio/test.wav", wave, 16000, subtype="FLOAT")
            with (root / "meta/esc50.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=["filename", "fold"])
                writer.writeheader()
                writer.writerow({"filename": "test.wav", "fold": 5})
            data = ESC50Dataset(root, [5], clip_samples=128, training=False,
                                n_fft=64, hop_length=16)
            noise, target = data[0]
            self.assertEqual(noise.shape, target.shape)
            self.assertEqual(target.shape[0], 2)
            self.assertTrue(torch.equal(noise, data[0][0]))
            decoded = data.spectrogram.inverse(target, 128)
            torch.testing.assert_close(decoded.mean(), torch.tensor(0.), atol=1e-6, rtol=0)
            torch.testing.assert_close(decoded.var(correction=0), torch.tensor(1.))

    def test_unet_shapes_identity_and_both_time_embeddings(self):
        model = TwoStepUNet2D(base_channels=4, time_dim=8)
        s, t = torch.tensor([0.1, 0.2]), torch.tensor([0.4, 0.6])
        for shape in ((2, 2, 33, 17), (2, 2, 1, 1)):
            x = torch.randn(shape)
            self.assertTrue(torch.equal(model(x, s, s), x))
            self.assertEqual(model(x, s, t).shape, x.shape)
        x = torch.randn(2, 2, 33, 17)
        gradients = torch.autograd.grad(model(x, s.requires_grad_(), t.requires_grad_()).square().mean(), (s, t))
        self.assertTrue(all(g.abs().sum() > 0 and torch.isfinite(g).all() for g in gradients))

    def test_self_distillation_backpropagates_through_2d_unet(self):
        model = TwoStepUNet2D(base_channels=4, time_dim=8)
        x0, x1 = torch.randn(2, 2, 33, 9), torch.randn(2, 2, 33, 9)
        s, t = torch.tensor([0.1, 0.2]), torch.tensor([0.4, 0.6])
        schedules = [fn for pair in make_schedules() for fn in pair]
        for loss_fn in (lsd_loss, esd_loss, psd_loss):
            for mode in (["none", "convex", "full"] if loss_fn is esd_loss else ["none", "convex"]):
                with self.subTest(loss=loss_fn.__name__, stopgrad=mode):
                    model.zero_grad(set_to_none=True)
                    loss = loss_fn(model, x0, x1, s, t, *schedules, stopgrad_type=mode)
                    loss.backward()
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in model.parameters()))
                    self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters()), 0)



if __name__ == "__main__":
    unittest.main()
