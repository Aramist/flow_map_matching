"""Smoke mode performs real updates and validation, then reloads its checkpoint."""
from importlib import import_module
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from distill_teacher import AllocationTimer, FrozenTeacher, SmokeCheck, main
from test_distill_teacher import ToyPostfilter, ToyCrops


class SmokeTests(unittest.TestCase):
    def test_allocation_timer_resets_elapsed_time_on_resume(self) -> None:
        timer = AllocationTimer(duration="00:23:30:00")
        timer.load_state_dict({"time_elapsed": {"train": 23.5 * 3600}})
        self.assertEqual(timer.time_elapsed("train"), 0)
        self.assertEqual(timer.time_remaining("train"), 23.5 * 3600)

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_smoke_entrypoint_runs_three_updates_and_checks_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            teacher=FrozenTeacher(ToyPostfilter(affine=True))
            teacher.postfilter.hparams=SimpleNamespace(config={'manifest':'unused','dataset':None})
            reader=Mock(return_value=[])
            def imports(name: str) -> object:
                if name=='flow_bitrate.data':
                    return SimpleNamespace(read_manifest=reader)
                if name=='flow_bitrate.train_postfilter':
                    return SimpleNamespace(AudioCrops=ToyCrops)
                return import_module(name)
            with patch('distill_teacher.load_teacher',return_value=teacher), patch(
                    'distill_teacher.importlib.import_module',side_effect=imports):
                main(['--teacher-repo',directory,'--teacher-checkpoint','unused',
                      '--accelerator','cpu','--devices','1','--batch-size','2',
                      '--teacher-steps','1','--max-steps','99','--val-every','50',
                      '--samples-per-epoch','999','--validation-per-domain','99',
                      '--wandb-mode','disabled','--output-dir',directory,'--smoke'])
            output=Path(directory)/'smoke'
            report=json.loads((output/'smoke_success.json').read_text())
            self.assertTrue(report['passed'])
            self.assertEqual(report['optimizer_steps_per_rank'],3)
            self.assertEqual(report['validation_cycles'],1)
            self.assertTrue(torch.isfinite(torch.tensor(report['validation_loss'])))
            checkpoint=torch.load(output/'distilled_flow.ckpt',weights_only=False)
            self.assertEqual(checkpoint['global_step'],3)
            self.assertTrue(checkpoint['datamodule_hyper_parameters']['smoke'])
            self.assertEqual(checkpoint['datamodule_hyper_parameters']['samples_per_epoch'],6)
            self.assertEqual(checkpoint['datamodule_hyper_parameters']['validation_per_domain'],2)
            self.assertEqual(checkpoint['hyper_parameters']['teacher_steps'],1)
            self.assertEqual(reader.call_args.kwargs['check_files'],False)
            self.assertFalse((Path(directory)/'distilled_flow.ckpt').exists())

    def test_resume_is_rejected_before_teacher_loading(self) -> None:
        with patch('distill_teacher.load_teacher') as loader, self.assertRaises(SystemExit):
            main(['--teacher-repo','unused','--teacher-checkpoint','unused',
                  '--smoke','--resume','unused'])
        loader.assert_not_called()

    def test_smoke_rejects_missing_nonfinite_and_zero_gradients(self) -> None:
        model=SimpleNamespace(student=nn.Linear(1,1),teacher=nn.Linear(1,1).requires_grad_(False),log=Mock())
        for value in (None,0.,float('nan'),float('inf'),1e38):
            for p in model.student.parameters():
                p.grad=None if value is None else torch.full_like(p,value)
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                SmokeCheck().on_before_optimizer_step(SimpleNamespace(),model,None)

    def test_smoke_rejects_missing_validation_or_no_weight_update(self) -> None:
        model=SimpleNamespace(student=nn.Linear(1,1),device='cpu')
        trainer=SimpleNamespace(global_rank=0,global_step=3,callback_metrics={})
        check=SmokeCheck();check.on_train_start(trainer,model)
        check.gradient_steps=3;check.validations=1
        with self.assertRaisesRegex(RuntimeError,'finite validation'):
            check.on_train_end(trainer,model)
        trainer.callback_metrics={'val_loss':torch.tensor(1.)}
        with self.assertRaisesRegex(RuntimeError,'did not update'):
            check.on_train_end(trainer,model)


if __name__=='__main__':
    unittest.main()
