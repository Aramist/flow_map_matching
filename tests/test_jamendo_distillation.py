"""Jamendo manifest/crop integration against the upstream implementation.

Set FLOW_BITRATE_REPO to run these tests against a prepared source checkout.
Only the actual manifest/crop definitions are loaded; no teacher weights or
optional codec dependencies are needed for these 48-kHz audio fixtures.
"""
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import get_worker_info

from distill_teacher import TeacherAudioDataModule, EpochTrackSampler, main, FrozenTeacher
from test_distill_teacher import ToyPostfilter


REPO = os.environ.get('FLOW_BITRATE_REPO')


def reference_definitions(repo: Path) -> dict:
    namespace = dict(torch=torch, csv=csv, json=json, hashlib=hashlib, math=math,
                     Path=Path, sf=sf, SAMPLE_RATE=48000,
                     Dataset=torch.utils.data.Dataset, get_worker_info=get_worker_info)
    for filename,names in [('data.py',{'matched_seed','read_manifest'}),
                           ('train_postfilter.py',{'AudioCrops','JamendoCrops'})]:
        tree=ast.parse((repo/'flow_bitrate'/filename).read_text())
        nodes=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names]
        exec(compile(ast.Module(nodes,type_ignores=[]),filename,'exec'),namespace)
    return namespace


@unittest.skipUnless(REPO,'Set FLOW_BITRATE_REPO for upstream Jamendo integration tests')
class JamendoIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        cls.reference=reference_definitions(Path(REPO))

    def setUp(self) -> None:
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.manifest=self.root/'postfilter.csv'
        rows=[]
        for i,(split,seconds) in enumerate([('train',3.)]*4+[('val',12.),('val',3.)]):
            frames=round(seconds*48000)
            waveform=.15*np.sin(2*np.pi*223*np.arange(frames)/48000)+.1
            path=self.root/f'{i}.wav'
            sf.write(path,waveform,48000,subtype='FLOAT')
            rows.append(dict(path=path.name,split=split,group=f'artist_{i}',dataset='jamendo',
                             source_id=f'track_{i}',frames=frames,sample_rate=48000,start_seconds=''))
        with self.manifest.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        original_import=__import__('importlib').import_module
        def imports(name: str) -> SimpleNamespace:
            if name=='flow_bitrate.data':
                return SimpleNamespace(read_manifest=self.reference['read_manifest'],
                                       matched_seed=self.reference['matched_seed'])
            if name=='flow_bitrate.train_postfilter':
                return SimpleNamespace(AudioCrops=self.reference['AudioCrops'],
                                       JamendoCrops=self.reference['JamendoCrops'])
            return original_import(name)
        self.patcher=patch('distill_teacher.importlib.import_module',side_effect=imports)
        self.patcher.start(); self.addCleanup(self.patcher.stop)

    def test_upstream_manifest_epoch_crops_validation_and_seeds(self) -> None:
        data=TeacherAudioDataModule(REPO,str(self.manifest),dataset='jamendo',batch_size=2,
                                   samples_per_epoch=999,validation_per_domain=2)
        data.setup('fit')
        self.assertEqual(len(data.train_dataset),4)  # One crop per training track.
        self.assertEqual(len(data.val_dataset),1)  # Short validation track filtered upstream.
        train=data.train_dataloader(); val=data.val_dataloader()
        self.assertEqual(val.batch_size,1)
        self.assertIsInstance(train.sampler,EpochTrackSampler)
        audio,seeds=next(iter(train))
        self.assertEqual(audio.shape,(2,1,96000))
        self.assertEqual(seeds.dtype,torch.int64)
        waveform0,seed0=data.train_dataset[(0,0)]
        waveform1,seed1=data.train_dataset[(0,1)]
        self.assertFalse(torch.equal(waveform0,waveform1))
        self.assertNotEqual(seed0.item(),seed1.item())
        self.assertEqual(seed0.item(),self.reference['matched_seed']('training',42,0,'track_0'))
        train.sampler.set_epoch(3)
        self.assertTrue(all(epoch==3 for _,epoch in train.sampler))
        heldout,val_seed=next(iter(val))
        self.assertEqual(heldout.shape,(1,1,480000))
        self.assertAlmostEqual(heldout.mean().item(),.1,places=4)  # No variance normalization.
        self.assertEqual(val_seed.item(),self.reference['matched_seed']('evaluation','track_4',42))
        torch.testing.assert_close(heldout,next(iter(val))[0])
        a=EpochTrackSampler(data.train_dataset,num_replicas=2,rank=0,seed=42)
        b=EpochTrackSampler(data.train_dataset,num_replicas=2,rank=1,seed=42)
        self.assertFalse({i for i,_ in a}&{i for i,_ in b})
        self.assertEqual({i for i,_ in a}|{i for i,_ in b},set(range(4)))

    def test_checkpoint_selects_jamendo_pipeline_in_training_cli(self) -> None:
        teacher=FrozenTeacher(ToyPostfilter(affine=True))
        teacher.postfilter.hparams=SimpleNamespace(config={
            'manifest':str(self.manifest),'dataset':'jamendo','evaluation_seconds':10.})
        output=self.root/'run'
        with patch('distill_teacher.load_teacher',return_value=teacher):
            main(['--teacher-repo',REPO,'--teacher-checkpoint','unused','--accelerator','cpu',
                  '--devices','1','--batch-size','2','--teacher-steps','1',
                  '--max-steps','1','--val-every','1','--output-dir',str(output),'--wandb-mode','disabled'])
        checkpoint=torch.load(output/'distilled_flow.ckpt',weights_only=False)
        metadata=checkpoint['datamodule_hyper_parameters']
        self.assertEqual(metadata['dataset'],'jamendo')
        self.assertEqual(metadata['validation_seconds'],10.)
        self.assertTrue(any('val_loss' in key for key in checkpoint['callbacks']))


if __name__=='__main__':
    unittest.main()
