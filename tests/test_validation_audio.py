"""Paired W&B audio, per-epoch caps, and shared teacher/student initial states."""
import os
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import soundfile as sf
import torch
from lightning.pytorch.loggers import WandbLogger

from distill_teacher import FrozenTeacher, TeacherDistillation, ValidationAudioLogger
from test_distill_teacher import CountingStudent, ToyPostfilter


class ValidationAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_comparison_uses_one_shared_initial_state_and_expected_nfe(self) -> None:
        teacher=FrozenTeacher(ToyPostfilter())
        model=TeacherDistillation('unused','unused',teacher=teacher,teacher_steps=2)
        model.student=CountingStudent()
        def decode(state: torch.Tensor, info: tuple) -> torch.Tensor:
            return state[:,:1].mean((2,3),keepdim=False)[:,:,None].expand(-1,-1,info[2])
        with patch.object(teacher,'initial_state',wraps=teacher.initial_state) as initial, patch.object(
                teacher,'decode',side_effect=decode):
            student,reference=model.comparison_samples(torch.zeros(2,1,128),[11,12],K=3)
        self.assertEqual(initial.call_count,1)
        self.assertEqual(initial.call_args.args[1],[11,12])
        self.assertEqual(model.student.calls,3)
        self.assertEqual(teacher.postfilter.calls,4)  # Two midpoint steps.
        torch.testing.assert_close(student,torch.full_like(student,2.))
        torch.testing.assert_close(reference,torch.full_like(reference,1.3))
        self.assertFalse(student.requires_grad or reference.requires_grad)

    def module(self) -> SimpleNamespace:
        def comparison(audio: torch.Tensor, seeds: list[int], K: int, steps: int | None) -> tuple:
            return torch.ones_like(audio)*2,torch.ones_like(audio)*.5
        return SimpleNamespace(hparams=SimpleNamespace(seed=42,teacher_steps=5,teacher_solver='midpoint'),
                               comparison_samples=Mock(side_effect=comparison))

    def test_sample_cap_epoch_gating_and_shared_audio_gain(self) -> None:
        logger=Mock()
        callback=ValidationAudioLogger(logger,num_samples=3,student_nfe=4)
        trainer=SimpleNamespace(is_global_zero=True,sanity_checking=False,current_epoch=0,global_step=100)
        model=self.module()
        first=(torch.zeros(2,1,128),torch.tensor([11,12]))
        second=(torch.zeros(2,1,128),torch.tensor([13,14]))
        callback.on_validation_epoch_start(trainer,model)
        callback.on_validation_batch_end(trainer,model,None,first,0)
        callback.on_validation_batch_end(trainer,model,None,second,1)
        callback.on_validation_epoch_end(trainer,model)
        rows=logger.log_table.call_args.kwargs['data']
        self.assertEqual(len(rows),3)
        self.assertEqual([row[2] for row in rows],['11','12','13'])
        self.assertEqual(rows[0][3:5],[4,10])
        student,rate=sf.read(rows[0][5]._path)
        teacher,teacher_rate=sf.read(rows[0][6]._path)
        self.assertEqual((rate,teacher_rate),(48000,48000))
        self.assertAlmostEqual(student.max(),1.,places=4)
        self.assertAlmostEqual(teacher.max(),.25,places=4)
        self.assertEqual(model.comparison_samples.call_count,2)
        # Multiple validation passes in one epoch do not duplicate media.
        callback.on_validation_epoch_start(trainer,model)
        callback.on_validation_batch_end(trainer,model,None,first,0)
        callback.on_validation_epoch_end(trainer,model)
        self.assertEqual(logger.log_table.call_count,1)
        trainer.current_epoch=1
        callback.on_validation_epoch_start(trainer,model)
        callback.on_validation_batch_end(trainer,model,None,first,0)
        callback.on_validation_epoch_end(trainer,model)
        self.assertEqual(logger.log_table.call_count,2)

    def test_nonzero_ranks_and_sanity_passes_skip_generation(self) -> None:
        for rank_zero,sanity in [(False,False),(True,True)]:
            logger=Mock();callback=ValidationAudioLogger(logger)
            trainer=SimpleNamespace(is_global_zero=rank_zero,sanity_checking=sanity,current_epoch=0,global_step=0)
            model=self.module()
            callback.on_validation_epoch_start(trainer,model)
            callback.on_validation_batch_end(trainer,model,None,(torch.zeros(1,1,128),),0)
            callback.on_validation_epoch_end(trainer,model)
            model.comparison_samples.assert_not_called()
            logger.log_table.assert_not_called()

    @unittest.skipUnless(os.environ.get('RUN_WANDB_OFFLINE_TEST'), 'Set RUN_WANDB_OFFLINE_TEST=1 to start the local W&B service')
    def test_real_wandb_offline_table(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,{
                'WANDB_CONFIG_DIR':directory,'WANDB_CACHE_DIR':directory,'WANDB_DATA_DIR':directory,'WANDB_MODE':'offline'}):
            logger=WandbLogger(project='distillation-audio-test',save_dir=directory,offline=True)
            callback=ValidationAudioLogger(logger,num_samples=1)
            trainer=SimpleNamespace(is_global_zero=True,sanity_checking=False,current_epoch=0,global_step=1)
            model=self.module()
            run=None
            try:
                callback.on_validation_epoch_start(trainer,model)
                callback.on_validation_batch_end(trainer,model,None,(torch.zeros(1,1,128),),0)
                callback.on_validation_epoch_end(trainer,model)
                run=logger.experiment
                self.assertIn(run.settings.mode,('offline','dryrun'))
                tables=list(Path(run.dir).rglob('*.table.json'))
                self.assertTrue(tables)
                table=json.loads(tables[0].read_text())
                self.assertEqual(table['columns'][-2:],['student','teacher'])
                self.assertEqual(len(table['data']),1)
            finally:
                if run is not None:
                    run.finish()


if __name__=='__main__':
    unittest.main()
