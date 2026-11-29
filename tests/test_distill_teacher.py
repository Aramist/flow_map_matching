"""Prototype tests independent of codec assets or external teacher dependencies."""
from pathlib import Path
from importlib import import_module
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import lightning as L
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from distill_teacher import ConditionalFlowMap, FrozenTeacher, TeacherAudioDataModule, TeacherDistillation, lmd_loss, pack_complex, unpack_complex, load_teacher, main


class ToyPostfilter(nn.Module):
    def __init__(self, polar: bool = False, affine: bool = False) -> None:
        super().__init__()
        self.polar_state, self.affine, self.jamendo = polar, affine, False
        self.gain = nn.Parameter(torch.tensor(.2))
        self.calls = 0

    def coordinates(self, z: torch.Tensor) -> torch.Tensor:
        return torch.cat((z.abs(),z.angle()),1) if self.polar_state else pack_complex(z)

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((x[:,:1],x[:,1:].cos(),x[:,1:].sin()),1) if self.polar_state else x

    def velocity(self, x: torch.Tensor, condition: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        if self.affine:
            return self.gain*x
        return torch.cat((torch.ones_like(x[:,:1])*.3,torch.ones_like(x[:,1:])*(-.4)),1)

    def start(self, condition: torch.Tensor, seed: int) -> tuple[torch.Tensor, None]:
        return self.coordinates(condition), None

    def prepare(self, audio: torch.Tensor) -> tuple:
        c=(audio.mean(-1,keepdim=True)+1).unsqueeze(-1).expand(-1,-1,17,9)
        condition=torch.complex(c,torch.zeros_like(c))
        return audio,condition,None,(torch.ones_like(audio[:,:,:1]),9,audio.shape[-1])


class LinearStudent(nn.Module):
    def __init__(self, value: float = .3) -> None:
        super().__init__()
        self.slope=nn.Parameter(torch.tensor(value,dtype=torch.float64))

    def evaluate_velocity(self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.slope*x

    def forward(self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return x+(t-s)[:,None,None,None]*self.evaluate_velocity(x,s,t,c)


class ToyCrops(Dataset):
    def __init__(self, rows: list, split: str, samples: int = 4, per_domain: int = 2,
                 seed: int = 0, seconds: float = 2.0) -> None:
        self.count = samples if split == "train" else per_domain
        self.seed = seed

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.zeros(1,128)


class CountingStudent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor,
                c: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x+(t-s)[:,None,None,None]


class DistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_cylindrical_velocity_matches_coordinate_derivative(self) -> None:
        teacher=FrozenTeacher(ToyPostfilter(polar=True)).double()
        radius=torch.full((2,1,3,4),2.,dtype=torch.float64)
        phase=torch.full_like(radius,.4)
        z=torch.polar(radius,phase)
        eps=1e-5
        expected=(torch.polar(radius+eps*.3,phase-eps*.4)
                  -torch.polar(radius-eps*.3,phase+eps*.4))/(2*eps)
        actual=teacher.velocity(pack_complex(z),z,torch.zeros(2,dtype=torch.float64))
        torch.testing.assert_close(actual,pack_complex(expected),atol=1e-9,rtol=1e-8)

    def test_teacher_rollout_projection_and_cartesian_translation(self) -> None:
        c=torch.polar(torch.ones(2,1,3,4),torch.ones(2,1,3,4)*3.1)
        s=torch.tensor([.4,.8])
        for polar in (False,True):
            teacher=FrozenTeacher(ToyPostfilter(polar=polar))
            actual=unpack_complex(teacher.states_at(c,s,[1,2],8))
            if polar:
                expected=torch.polar(c.abs()+.3*s[:,None,None,None],c.angle()-.4*s[:,None,None,None])
            else:
                expected=c+torch.complex(.3*s,-.4*s)[:,None,None,None]
            torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-5)
        teacher=FrozenTeacher(ToyPostfilter(polar=True))
        projected=teacher.project(torch.tensor([[[[-1.]],[[7.]]]]))
        self.assertEqual(projected[0,0,0,0],0.)
        self.assertLessEqual(abs(projected[0,1,0,0]),torch.pi)

    def test_lmd_parameter_gradients_and_teacher_evaluation_at_mapped_state(self) -> None:
        teacher=FrozenTeacher(ToyPostfilter(affine=True)).double()
        x=torch.randn(2,2,3,4,dtype=torch.float64)
        condition=unpack_complex(torch.randn_like(x))
        s=torch.tensor([.1,.2],dtype=torch.float64); t=torch.tensor([.7,.9],dtype=torch.float64)
        for mode in ('none','convex'):
            student=LinearStudent()
            h=(t-s)[:,None,None,None]; a=teacher.postfilter.gain
            target=a*(x+h*student.slope*x)
            if mode=='convex': target=target.detach()
            expected=(student.slope*x-target).square().mean()
            expected_gradient=torch.autograd.grad(expected,student.slope)[0]
            loss=lmd_loss(student,teacher,x,s,t,condition,mode)
            gradient=torch.autograd.grad(loss,student.slope)[0]
            torch.testing.assert_close(loss,expected)
            torch.testing.assert_close(gradient,expected_gradient)
            self.assertIsNone(teacher.postfilter.gain.grad)

    def test_conditional_student_boundary_and_condition_gradients(self) -> None:
        student=ConditionalFlowMap()
        x=torch.randn(2,2,17,9); c=torch.randn_like(x,requires_grad=True)
        s,t=torch.rand(2),torch.rand(2)
        self.assertTrue(torch.equal(student(x,s,s,c),x))
        loss=student(x,s,t,c).square().mean()
        loss.backward()
        self.assertGreater(c.grad.abs().sum(),0)

    def test_student_sampling_needs_no_teacher_velocity_evaluations(self) -> None:
        teacher=FrozenTeacher(ToyPostfilter())
        model=TeacherDistillation('unused','unused',teacher=teacher)
        model.student=CountingStudent()
        audio=torch.zeros(2,1,128)
        condition,info=teacher.prepare(audio)
        initial=teacher.cartesian(teacher.initial_state(condition,[42,43]))
        with patch.object(teacher,'decode',side_effect=lambda x,info:x):
            result=model.sample(audio,K=3)
        torch.testing.assert_close(result,initial+1)
        self.assertEqual(model.student.calls,3)
        self.assertEqual(teacher.postfilter.calls,0)

    def test_exported_ema_teacher_requires_metadata_and_loads_network(self) -> None:
        class ExportTeacher(ToyPostfilter):
            def __init__(self, config: dict, geometry: str, seed: int = 0) -> None:
                super().__init__(polar=geometry == 'cylindrical')
                self.network = nn.Linear(2, 2)
                self.config = config
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'ema.pt'
            metadata = Path(directory) / 'teacher.json'
            network = nn.Linear(2, 2)
            torch.save({'state_dict': network.state_dict(), 'model_kwargs': {
                'base_channels': 64, 'time_embedding_dim': 256,
                'in_channels': 6, 'out_channels': 2}}, checkpoint)
            metadata.write_text(json.dumps({'config': {'ema': True},
                                            'geometry': 'cylindrical', 'seed': 42}))
            with patch('distill_teacher.importlib.import_module',
                       return_value=SimpleNamespace(Postfilter=ExportTeacher)):
                with self.assertRaisesRegex(ValueError, '--teacher-config'):
                    load_teacher(directory, str(checkpoint))
                teacher = load_teacher(directory, str(checkpoint), directory, str(metadata))
            self.assertTrue(teacher.postfilter.polar_state)
            self.assertFalse(teacher.postfilter.config['ema'])
            self.assertEqual(teacher.postfilter.config['width'], 64)
            self.assertEqual(teacher.postfilter.config['checkpoints'], str(Path(directory).resolve()))
            self.assertFalse(teacher.training)
            for name, value in network.state_dict().items():
                torch.testing.assert_close(value, teacher.postfilter.network.state_dict()[name])
            self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
            configs = Path(directory) / 'configs'
            configs.mkdir()
            (configs / 'jamendo.json').write_text(json.dumps({
                'dataset': 'jamendo', 'codebooks': 6, 'checkpoints': '/old/assets'}))
            with patch('distill_teacher.importlib.import_module',
                       return_value=SimpleNamespace(Postfilter=ExportTeacher)):
                preset_teacher = load_teacher(directory, str(checkpoint), directory,
                                              teacher_preset='small-disk-loss')
            self.assertTrue(preset_teacher.postfilter.polar_state)
            self.assertEqual(preset_teacher.postfilter.config['phase_loss'], 'disk')
            self.assertEqual(preset_teacher.postfilter.config['start_noise'], 'original')
            self.assertEqual(preset_teacher.postfilter.config['codebooks'], 6)
            self.assertEqual(preset_teacher.postfilter.config['dataset'], 'jamendo')
            for name, value in network.state_dict().items():
                torch.testing.assert_close(value, preset_teacher.postfilter.network.state_dict()[name])

    def test_upstream_loader_and_audio_crop_imports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'teacher.ckpt'
            torch.save({'hyper_parameters':{'config':{'checkpoints':'/old/assets'}}},path)
            class Loader:
                @staticmethod
                def load_from_checkpoint(checkpoint: str, **kwargs: object) -> nn.Module:
                    self.assertEqual(kwargs['config']['checkpoints'],str(Path(directory).resolve()))
                    return ToyPostfilter(polar=True)
            with patch('distill_teacher.importlib.import_module',return_value=SimpleNamespace(Postfilter=Loader)):
                loaded=load_teacher(directory,str(path),directory)
                self.assertTrue(loaded.postfilter.polar_state)
            def imports(name: str) -> SimpleNamespace:
                if name=='flow_bitrate.data':
                    return SimpleNamespace(read_manifest=lambda path,dataset:[])
                if name=='flow_bitrate.train_postfilter':
                    return SimpleNamespace(AudioCrops=ToyCrops)
                return import_module(name)
            with patch('distill_teacher.importlib.import_module',side_effect=imports):
                data=TeacherAudioDataModule(directory,'manifest.csv',batch_size=2,samples_per_epoch=4)
                data.setup('fit')
                self.assertEqual(next(iter(data.train_dataloader()))[0].shape,(2,1,128))
                self.assertEqual(next(iter(data.val_dataloader()))[0].shape,(2,1,128))
                data.trainer=SimpleNamespace(global_rank=1)
                self.assertEqual(data.train_dataloader().generator.initial_seed(),43)

    def test_training_entry_point_with_upstream_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            teacher=FrozenTeacher(ToyPostfilter(affine=True))
            teacher.postfilter.hparams=SimpleNamespace(config={'manifest':'unused','dataset':None})
            def imports(name: str) -> SimpleNamespace:
                if name=='flow_bitrate.data':
                    return SimpleNamespace(read_manifest=lambda path,dataset:[])
                if name=='flow_bitrate.train_postfilter':
                    return SimpleNamespace(AudioCrops=ToyCrops)
                return import_module(name)
            with patch('distill_teacher.load_teacher',return_value=teacher), patch(
                    'distill_teacher.importlib.import_module',side_effect=imports):
                main(['--teacher-repo',directory,'--teacher-checkpoint','unused',
                      '--accelerator','cpu','--devices','1','--batch-size','2',
                      '--samples-per-epoch','2','--validation-per-domain','2',
                      '--teacher-steps','1','--max-steps','1','--val-every','1',
                      '--output-dir',directory,'--wandb-mode','disabled'])
            saved=torch.load(Path(directory)/'distilled_flow.ckpt',weights_only=False)
            self.assertFalse(any(k.startswith('teacher.') for k in saved['state_dict']))
            self.assertTrue(any('val_loss' in k for k in saved['callbacks']))

    def test_supplied_jamendo_track_seeds_reach_teacher_rollout(self) -> None:
        teacher=FrozenTeacher(ToyPostfilter(affine=True))
        model=TeacherDistillation('unused','unused',teacher=teacher,teacher_steps=1)
        batch=(torch.zeros(2,1,128),torch.tensor([12345,67890],dtype=torch.long))
        with patch.object(teacher,'states_at',wraps=teacher.states_at) as states, patch(
                'distill_teacher.torch.randint',side_effect=AssertionError('replaced track seeds')):
            loss=model._compute_loss(batch)
        self.assertEqual(states.call_args.args[2],[12345,67890])
        self.assertTrue(torch.isfinite(loss))

    def test_lightning_validation_freezing_and_student_only_checkpoint(self) -> None:
        teacher=FrozenTeacher(ToyPostfilter(affine=True))
        model=TeacherDistillation('unused','unused',teacher=teacher,teacher_steps=2)
        original=teacher.postfilter.gain.clone()
        model.train()
        self.assertFalse(teacher.training)
        self.assertFalse(teacher.postfilter.training)
        loader=DataLoader(TensorDataset(torch.randn(4,1,128)),batch_size=2)
        trainer=L.Trainer(accelerator='cpu',devices=1,max_epochs=1,logger=False,
                          enable_checkpointing=False,enable_progress_bar=False,
                          enable_model_summary=False,num_sanity_val_steps=0,inference_mode=False)
        trainer.fit(model,train_dataloaders=loader,val_dataloaders=loader)
        self.assertIn('val_loss',trainer.callback_metrics)
        torch.testing.assert_close(teacher.postfilter.gain,original)
        self.assertIsNone(teacher.postfilter.gain.grad)
        batch=next(iter(loader))
        with patch.object(model,'log'):
            before=torch.get_rng_state()
            one=model.validation_step(batch,0)
            two=model.validation_step(batch,0)
            torch.testing.assert_close(one,two)
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'student.ckpt'
            trainer.save_checkpoint(path)
            state=torch.load(path,map_location='cpu',weights_only=False)
            self.assertFalse(any(key.startswith('teacher.') for key in state['state_dict']))
            restored=TeacherDistillation.load_from_checkpoint(
                path,teacher=FrozenTeacher(ToyPostfilter(affine=True)),weights_only=False)
            for key,value in model.student.state_dict().items():
                torch.testing.assert_close(restored.student.state_dict()[key],value)


if __name__=='__main__':
    unittest.main()
