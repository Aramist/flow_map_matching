"""Capacity presets and checkpoint compatibility."""
from pathlib import Path
import tempfile
import unittest

import torch

from infer_audio import load_model
from learn_audio import MODEL_SIZES, TwoStepModel, TwoStepUNet2D


class ModelSizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_presets_increase_parameters_and_preserve_shapes(self) -> None:
        previous = 0
        x = torch.randn(1, 2, 17, 9)  # [B, real/imag, frequency, frames].
        s, t = torch.tensor([.1]), torch.tensor([.8])  # [B].
        for size in MODEL_SIZES:
            with self.subTest(size=size), torch.no_grad():
                model = TwoStepModel(model_size=size).eval()
                count = sum(p.numel() for p in model.parameters())
                self.assertGreater(count, previous)
                self.assertEqual(model(x,s,t).shape,x.shape)
                torch.testing.assert_close(model(x,s,s),x,rtol=0,atol=0)
                self.assertEqual(model.hparams.model_size,size)
                previous = count
                del model

    def test_default_tiny_matches_original_architecture(self) -> None:
        torch.manual_seed(42)
        old = TwoStepUNet2D()
        torch.manual_seed(42)
        tiny = TwoStepModel().model
        for name, value in old.state_dict().items():
            torch.testing.assert_close(tiny.state_dict()[name],value,rtol=0,atol=0)

    def test_inference_loads_selected_size_and_legacy_tiny_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for size in ('small','tiny'):
                model=TwoStepModel(model_size=size,n_fft=64,hop_length=16)
                hparams=dict(model.hparams)
                if size=='tiny':
                    hparams.pop('model_size')  # Old checkpoints predate the preset option.
                path=Path(directory)/f'{size}.ckpt'
                torch.save({'hyper_parameters':hparams,'state_dict':model.state_dict()},path)
                restored,_=load_model(path,torch.device('cpu'))
                self.assertEqual(restored.hparams.model_size,size)
                self.assertEqual(restored.model.input_proj.out_channels,MODEL_SIZES[size][0])
                for name,value in model.state_dict().items():
                    torch.testing.assert_close(restored.state_dict()[name],value,rtol=0,atol=0)

    def test_invalid_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TwoStepModel(model_size='unknown')


if __name__=='__main__':
    unittest.main()
