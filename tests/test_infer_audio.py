"""Inference evaluation counts and checkpoint-to-WAV integration."""
import json
from pathlib import Path
import tempfile
import unittest

import soundfile as sf
import torch
from torch import nn

from infer_audio import main, sample_flow
from learn_audio import TwoStepModel


class CountingTranslation(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.times: list[tuple[float, float]] = []

    def forward(self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self.times.append((s[0].item(), t[0].item()))
        return x + (t-s)[:, None, None, None]


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_exact_evaluation_count_and_complete_time_interval(self) -> None:
        for K in (1, 3, 7):
            with self.subTest(K=K):
                model = CountingTranslation()
                noise = torch.zeros(2, 2, 17, 9, requires_grad=True)
                output = sample_flow(model, noise, K)
                self.assertEqual(len(model.times), K)
                self.assertEqual(model.times[0][0], 0.)
                self.assertEqual(model.times[-1][1], 1.)
                for previous, current in zip(model.times[:-1], model.times[1:]):
                    self.assertEqual(previous[1], current[0])
                torch.testing.assert_close(output, torch.ones_like(output))
                self.assertFalse(output.requires_grad)
                self.assertTrue(torch.equal(noise, torch.zeros_like(noise)))
        with self.assertRaises(ValueError):
            sample_flow(CountingTranslation(), torch.zeros(1, 2, 17, 9), 0)

    def test_checkpoint_metadata_partial_batch_and_inverse_transform(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root/'model.ckpt'
            model = TwoStepModel(n_fft=64, hop_length=16)
            torch.save({'state_dict': model.state_dict(), 'hyper_parameters': dict(model.hparams),
                        'datamodule_hyper_parameters': {'sample_rate':8000, 'clip_samples':129}}, checkpoint)
            output = root/'samples'
            main(['--checkpoint',str(checkpoint),'--K','3','--num-samples','3',
                  '--batch-size','2','--device','cpu','--output-dir',str(output),'--save-tensors'])
            files = sorted(output.glob('*.wav'))
            self.assertEqual(len(files), 3)
            for path in files:
                audio, rate = sf.read(path)
                self.assertEqual(rate,8000)
                self.assertEqual(audio.shape,(129,))
            first=torch.load(output/'batch_000000.pt',weights_only=True)
            last=torch.load(output/'batch_000002.pt',weights_only=True)
            self.assertEqual(first['waveforms'].shape,(2,1,129))
            self.assertEqual(last['waveforms'].shape,(1,1,129))
            self.assertEqual(last['spectrograms'].shape,(1,2,33,9))
            restored=model.spectrogram.inverse(first['spectrograms'],129)
            torch.testing.assert_close(restored,first['waveforms'])
            metadata=json.loads((output/'sampling.json').read_text())
            self.assertEqual(metadata['K'],3)
            self.assertEqual(metadata['delta'],1/3)
            self.assertEqual(metadata['n_fft'],64)
            with self.assertRaises(SystemExit):
                main(['--checkpoint',str(checkpoint),'--K','1','--output-dir',str(output)])


if __name__ == '__main__':
    unittest.main()
