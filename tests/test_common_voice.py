"""CommonVoice paths, preprocessing, deterministic splits, and training integration."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch

from dataloading import CommonVoiceDataModule, CommonVoiceDataset
from learn_audio import main


class CommonVoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'voice'
        (self.root / 'clips').mkdir(parents=True)
        with (self.root / 'clip_durations.tsv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['clip', 'duration[ms]'], delimiter='\t')
            writer.writeheader()
            for i in range(20):
                name = f'{i}.wav'
                wave = .2 * np.sin(2*np.pi*(220+i*10)*np.arange(320)/8000)
                sf.write(self.root/'clips'/name, np.stack([wave,wave],axis=1), 8000)
                writer.writerow({'clip':name,'duration[ms]':40})

    def test_string_root_resampling_and_validation_repeatability(self) -> None:
        data = CommonVoiceDataset(str(self.root), sample_rate=16000, clip_samples=128,
                                  n_fft=64, hop_length=16, training=False)
        noise, target = data[0]  # Each [2, frequency, frames].
        self.assertIsInstance(data.root, Path)
        self.assertEqual(target.shape, (2,33,9))
        self.assertTrue(torch.equal(noise,data[0][0]))
        self.assertTrue(torch.equal(target,data[0][1]))
        waveform = data.spectrogram.inverse(target,128)  # [1,L].
        torch.testing.assert_close(waveform.mean(),torch.tensor(0.),atol=1e-6,rtol=0)
        torch.testing.assert_close(waveform.var(correction=0),torch.tensor(1.))

    def test_splits_are_complementary_stable_and_independent_of_global_rng(self) -> None:
        kwargs = dict(root=str(self.root), batch_size=2, clip_samples=128,
                      n_fft=64, hop_length=16, split_seed=42)
        data = CommonVoiceDataModule(**kwargs)
        before = torch.get_rng_state()
        data.setup('fit')
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        train_indices, val_indices = data.train_dataset.indices, data.val_dataset.indices
        self.assertEqual(len(train_indices),18)
        self.assertEqual(len(val_indices),2)
        self.assertFalse(set(train_indices)&set(val_indices))
        self.assertEqual(set(train_indices)|set(val_indices),set(range(20)))
        self.assertTrue(data.train_dataset.dataset.training)
        self.assertFalse(data.val_dataset.dataset.training)
        torch.rand(100)
        data.setup('validate')
        self.assertEqual(data.train_dataset.indices,train_indices)
        self.assertEqual(data.val_dataset.indices,val_indices)
        other = CommonVoiceDataModule(**kwargs)
        other.setup('fit')
        self.assertEqual(other.train_dataset.indices,train_indices)
        self.assertEqual(other.val_dataset.indices,val_indices)
        self.assertEqual(next(iter(data.train_dataloader()))[1].shape,(2,2,33,9))
        self.assertEqual(next(iter(data.val_dataloader()))[1].shape,(2,2,33,9))

    def test_invalid_audio_settings_and_too_few_clips(self) -> None:
        for constructor in (CommonVoiceDataset,CommonVoiceDataModule):
            for kwargs in ({'sample_rate':0},{'sample_rate':16000.0},
                           {'clip_samples':0},{'clip_samples':128.5}):
                with self.subTest(constructor=constructor.__name__,kwargs=kwargs), self.assertRaises(ValueError):
                    constructor(self.root,**kwargs)
        (self.root/'clip_durations.tsv').write_text('clip\tduration[ms]\n0.wav\t40\n')
        with self.assertRaisesRegex(ValueError,'at least two clips'):
            CommonVoiceDataModule(self.root).setup('fit')

    def test_training_cli_and_reference_audio_with_subset(self) -> None:
        output = Path(self.temp.name)/'run'
        main(['--dataset','commonvoice','--data-dir',str(self.root),
              '--accelerator','cpu','--devices','1','--batch-size','2',
              '--sample-rate','8000','--clip-seconds','.016','--n-fft','64',
              '--hop-length','16','--max-steps','1','--num-samples','1',
              '--seed','17','--output-dir',str(output)])
        self.assertTrue((output/'audio_flow.ckpt').is_file())
        self.assertTrue((output/'generated_01.wav').is_file())
        waveform,rate=sf.read(output/'reference_01.wav')
        self.assertEqual((waveform.shape,rate),((128,),8000))
        checkpoint=torch.load(output/'audio_flow.ckpt',map_location='cpu',weights_only=True)
        self.assertEqual(checkpoint['datamodule_hyper_parameters']['split_seed'],17)


if __name__=='__main__':
    unittest.main()
