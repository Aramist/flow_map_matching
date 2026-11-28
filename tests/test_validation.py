"""Validation derivatives and distinct early-stopping/LR monitors."""
from unittest.mock import patch
import unittest

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from learn_audio import TwoStepModel, TwoStepUNet2D


class PlateauModel(TwoStepModel):
    def _compute_loss(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        # Different constant epoch metrics make monitor mixups visible.
        return next(self.parameters()).sum()*0 + (1. if self.training else 2.)


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_validation_matches_objective_even_under_inference_mode(self) -> None:
        batch=(torch.randn(2,2,17,9),torch.randn(2,2,17,9))
        for objective in ('lsd','esd','psd'):
            for mode in (('none','convex','full') if objective=='esd' else ('none','convex')):
                with self.subTest(objective=objective,mode=mode):
                    model=TwoStepModel(loss_type=objective,stopgrad_type=mode).eval()
                    model.model=TwoStepUNet2D(base_channels=4,time_dim=8)
                    torch.manual_seed(123)
                    expected=model._compute_loss(batch).detach()
                    torch.manual_seed(123)
                    with patch.object(model,'log') as log, torch.inference_mode():
                        inference_batch=tuple(x.clone() for x in batch)
                        actual=model.validation_step(inference_batch,0)
                    torch.testing.assert_close(actual,expected)
                    self.assertFalse(actual.requires_grad)
                    self.assertTrue(all(p.grad is None for p in model.parameters()))
                    self.assertEqual(log.call_args.args[0],'val_loss')
                    self.assertTrue(log.call_args.kwargs['sync_dist'])
                    self.assertTrue(log.call_args.kwargs['on_epoch'])

    def test_early_stopping_uses_validation_and_scheduler_uses_training(self) -> None:
        model=PlateauModel()
        model.model=nn.Linear(1,1)
        loader=DataLoader(TensorDataset(torch.zeros(4,1),torch.zeros(4,1)),batch_size=2)
        stop=EarlyStopping(monitor='val_loss',mode='min',patience=1,
                           check_on_train_epoch_end=False)
        trainer=L.Trainer(accelerator='cpu',devices=1,max_epochs=5,logger=False,
                          enable_checkpointing=False,enable_progress_bar=False,
                          enable_model_summary=False,num_sanity_val_steps=0,
                          callbacks=[stop])
        trainer.fit(model,train_dataloaders=loader,val_dataloaders=loader)
        self.assertEqual(stop.stopped_epoch,1)
        self.assertEqual(trainer.lr_scheduler_configs[0].monitor,'train_loss')
        self.assertEqual(trainer.callback_metrics['train_loss'],1.)
        self.assertEqual(trainer.callback_metrics['val_loss'],2.)


if __name__=='__main__':
    unittest.main()
