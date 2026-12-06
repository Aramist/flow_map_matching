"""Conditional two-time flow-map distillation from a frozen flow-bitrate Postfilter.

Uses Lagrangian Map Distillation (arXiv:2505.18825, Appendix B.1). The teacher
repository and its codec assets must already be installed/prepared. Imports of
teacher code are lazy, so tests and --help do not require that dependency tree.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, Timer
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from dataloading import CommonVoiceDataModule
from infer_audio import sample_flow
from learn_audio import (
    MODEL_SIZES,
    TrainingLossPlot,
    TwoStepModel,
    TwoStepUNet2D,
    parse_devices,
    sample_s_t,
)


def teacher_imports(repo: str | Path) -> None:
    """Make an existing cylindrical-flow checkout importable; no downloads occur."""
    location = str(Path(repo).resolve())
    if location not in sys.path:
        sys.path.insert(0, location)


def pack_complex(value: torch.Tensor) -> torch.Tensor:
    # Complex [B,1,F,T] -> real [B,2,F,T], channels ordered real then imaginary.
    return torch.cat((value.real, value.imag), dim=1)


def unpack_complex(value: torch.Tensor) -> torch.Tensor:
    # Real [B,2,F,T] -> complex [B,1,F,T].
    return torch.complex(value[:, :1], value[:, 1:])


class FrozenTeacher(nn.Module):
    """Cartesian interface to either a Cartesian or cylindrical Postfilter."""

    def __init__(self, postfilter: nn.Module) -> None:
        super().__init__()
        self.postfilter = postfilter.requires_grad_(False)
        self.train(False)

    def train(self, mode: bool = True) -> FrozenTeacher:
        # Parent LightningModule.train() must never switch the teacher to raw
        # training weights; Postfilter.velocity selects its EMA in eval mode.
        super().train(False)
        return self

    def velocity(
        self, state: torch.Tensor, condition: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        # state/output: real [B,2,F,T]; condition: complex [B,1,F,T]; t: [B].
        # Do not apply no_grad here: optional full LMD gradients need D_x b_T.
        spectrum = unpack_complex(state)
        native = self.postfilter.coordinates(spectrum)
        embedded = self.postfilter.embedding(self.postfilter.coordinates(condition))
        velocity = self.postfilter.velocity(native, embedded, t)
        if not self.postfilter.polar_state:
            return velocity
        # Push forward cylindrical (r_dot, phi_dot) to complex z_dot.
        # At r=0, angle(0)=0 defines the adapter's radial direction; angular speed
        # has no Cartesian contribution. Match this convention in rollout tests.
        radial, angular = velocity[:, :1], velocity[:, 1:]
        radial = torch.where(spectrum.abs() == 0, radial.clamp_min(0), radial)
        unit = torch.polar(torch.ones_like(spectrum.real), spectrum.angle())
        return pack_complex(unit * torch.complex(radial, spectrum.abs() * angular))

    def project(self, state: torch.Tensor) -> torch.Tensor:
        # Native states: [B,2,F,T], either real/imag or amplitude/phase.
        if not self.postfilter.polar_state:
            return state
        phase = state[:, 1:]
        return torch.cat(
            (state[:, :1].clamp_min(0), torch.atan2(phase.sin(), phase.cos())), dim=1
        )

    @torch.no_grad()
    def initial_state(self, condition: torch.Tensor, seeds: list[int]) -> torch.Tensor:
        # Return native coordinates [B,2,F,T] using the checkpoint's exact prior.
        if self.postfilter.jamendo:
            return self.postfilter.matched_start(condition, seeds)[0]
        return torch.cat(
            [
                self.postfilter.start(condition[i : i + 1], seed)[0]
                for i, seed in enumerate(seeds)
            ],
            dim=0,
        )

    @torch.no_grad()
    def states_at(
        self,
        condition: torch.Tensor,
        s: torch.Tensor,
        seeds: list[int],
        steps: int,
        solver: str = "midpoint",
    ) -> torch.Tensor:
        """Integrate the teacher from its conditional prior to each example's s.

        Native teacher integration preserves its amplitude projection and phase
        wrapping; convert to Cartesian only after the rollout. With midpoint,
        steps counts integration steps, each costing two teacher evaluations.
        """
        return self.integrate(
            self.initial_state(condition, seeds), condition, s, steps, solver
        )

    @torch.no_grad()
    def integrate(
        self,
        state: torch.Tensor,
        condition: torch.Tensor,
        s: torch.Tensor,
        steps: int,
        solver: str = "midpoint",
    ) -> torch.Tensor:
        """Advance supplied native states [B,2,F,T] from time zero to s [B]."""
        embedded = self.postfilter.embedding(self.postfilter.coordinates(condition))
        dt = s / steps  # [B], supports distinct end times in one batch.
        for index in range(steps):
            t = index * dt
            velocity = self.postfilter.velocity(state, embedded, t)
            if solver == "midpoint":
                middle = state + 0.5 * dt[:, None, None, None] * velocity
                # The reference clamps midpoint amplitudes but only wraps phase
                # after the completed step. Its phase embedding is periodic.
                if self.postfilter.polar_state:
                    middle = torch.cat(
                        (middle[:, :1].clamp_min(0), middle[:, 1:]), dim=1
                    )
                velocity = self.postfilter.velocity(middle, embedded, t + 0.5 * dt)
            state = self.project(state + dt[:, None, None, None] * velocity)
        return self.cartesian(state)

    def cartesian(self, state: torch.Tensor) -> torch.Tensor:
        # Native [B,2,F,T] -> Cartesian [B,2,F,T].
        if self.postfilter.polar_state:
            return pack_complex(torch.polar(state[:, :1], state[:, 1:]))
        return state

    @torch.no_grad()
    def prepare(self, audio: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        # audio: [B,1,L] at 48 kHz, not variance-normalized by our dataloader.
        # Reuse NDAC, shared coarse-peak normalization, STFT scale/window/padding.
        _, condition, _, info = self.postfilter.prepare(audio)
        return condition, info  # complex [B,1,F,T]; info=(scale, frames, length).

    @torch.no_grad()
    def decode(self, state: torch.Tensor, info: tuple) -> torch.Tensor:
        scale, frames, length = info
        return (
            self.postfilter.codec.features.invert(
                unpack_complex(state)[..., :frames], orig_length=length
            )
            * scale
        )  # [B,1,L], restored waveform amplitude.


def load_teacher(
    repo: str,
    checkpoint_path: str,
    model_dir: str | None = None,
    teacher_config: str | None = None,
    teacher_preset: str | None = None,
) -> FrozenTeacher:
    teacher_imports(repo)
    Postfilter = importlib.import_module("flow_bitrate.postfilter").Postfilter
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    exported = "model_kwargs" in saved and "hyper_parameters" not in saved
    if exported:
        if teacher_preset in {"small-disk-loss", "large-disk-loss"}:
            config = json.loads((Path(repo) / "configs/jamendo.json").read_text())
            config.update(
                backbone="cyfm",
                architecture="unet",
                width=64,
                time_embedding_dim=256,
                phase_loss="disk",
                start_noise="original",
                ema=True,
                optimizer_recipe="flowdec",
                max_updates=20_000,
                batch_size=4,
                accumulate=8,
            )
            parameters = dict(config=config, geometry="cylindrical", seed=0)
            if teacher_preset == "large-disk-loss":
                config.update(width=160, time_embedding_dim=910)
        elif teacher_config is not None:
            parameters = json.loads(Path(teacher_config).read_text())
        else:
            raise ValueError(
                "This is an exported EMA U-net, not a Lightning checkpoint. "
                "Supply --teacher-config with the original teacher hyperparameters "
                "(config, geometry, seed, and provenance) as JSON, select "
                "--teacher-preset small-disk-loss, or use the full .ckpt."
            )
    else:
        parameters = dict(saved["hyper_parameters"])
    overrides = {}
    if model_dir is not None:
        # Trusted project checkpoints may contain their original cluster asset paths.
        config = dict(parameters["config"])
        config["checkpoints"] = str(Path(model_dir).resolve())
        parameters["config"] = config
        overrides["config"] = config
    if exported:
        architecture = saved["model_kwargs"]
        parameters["config"] = dict(
            parameters["config"],
            ema=False,
            width=architecture["base_channels"],
            time_embedding_dim=architecture["time_embedding_dim"],
        )
        postfilter = Postfilter(**parameters)
        # Export state_dict contains only EMA network tensors, not codec weights.
        postfilter.network.load_state_dict(saved["state_dict"], strict=True)
        return FrozenTeacher(postfilter)
    del saved
    postfilter = Postfilter.load_from_checkpoint(
        checkpoint_path, map_location="cpu", weights_only=False, **overrides
    )
    return FrozenTeacher(postfilter)


class ConditionalFlowMap(nn.Module):
    """Reuse the existing U-net with two state and two condition channels."""

    def __init__(self, model_size: str = "tiny") -> None:
        super().__init__()
        base_channels, time_dim = MODEL_SIZES[model_size]
        self.network = TwoStepUNet2D(base_channels, time_dim, in_channels=4)

    def evaluate_velocity(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        # x/condition/output: real [B,2,F,T]; s/t: [B]. Condition stays fixed.
        return self.network.evaluate_velocity(torch.cat((x, condition), dim=1), s, t)

    def forward(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(torch.cat((x, condition), dim=1), s, t)


def lmd_loss(
    student: nn.Module,
    teacher: FrozenTeacher,
    state: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    condition: torch.Tensor,
    stopgrad_type: str = "convex",
    diag_weight: float = 0.0,
) -> torch.Tensor:
    """LMD Eq. 26 (none) or Eq. 27 (convex), plus optional diagonal fitting.

    state: real [B,2,F,T], sampled from the teacher marginal at s;
    condition: complex [B,1,F,T]; s/t: [B]; output: scalar mean squared error.
    Only the outer t is differentiated; hold state, s, and condition fixed.
    """
    s, t = s.detach(), t.detach()
    mapped, derivative = torch.func.jvp(
        lambda end: student(state, s, end, pack_complex(condition)),
        (t,),
        (torch.ones_like(t),),
    )
    if stopgrad_type == "convex":
        with torch.no_grad():
            target = teacher.velocity(mapped.detach(), condition, t)
    else:
        target = teacher.velocity(mapped, condition, t)
    loss = (derivative - target).square().mean()
    if diag_weight:
        with torch.no_grad():
            diagonal_target = teacher.velocity(state, condition, s)
        diagonal = student.evaluate_velocity(state, s, s, pack_complex(condition))
        loss = loss + diag_weight * (diagonal - diagonal_target).square().mean()
    return loss


class WaveformBatch(Dataset):
    """Wrap upstream audio crops in the batch tuple expected by existing step hooks."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor]:
        return (self.dataset[index],)  # One mono waveform [1,L].


class JamendoWaveformBatch(WaveformBatch):
    """Preserve upstream per-track seeds alongside raw audio for teacher sampling."""

    def __init__(self, dataset: Dataset, matched_seed: Callable[..., int]) -> None:
        super().__init__(dataset)
        self.matched_seed = matched_seed

    def __getitem__(
        self, key: int | tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        audio, identity = self.dataset[key]
        seed = (
            identity
            if self.dataset.training
            else self.matched_seed("evaluation", identity, self.dataset.seed)
        )
        # Mono waveform [1,L], and scalar int64 seed; collated as [B,1,L], [B].
        return audio, torch.tensor(seed, dtype=torch.long)


class EpochTrackSampler(DistributedSampler):
    """Send epoch with each index, including to persistent DataLoader workers."""

    def __iter__(self) -> Iterator[tuple[int, int]]:
        epoch = self.epoch
        return ((index, epoch) for index in super().__iter__())


class TeacherAudioDataModule(L.LightningDataModule):
    def __init__(
        self,
        repo: str,
        manifest: str,
        dataset: str | None = None,
        batch_size: int = 4,
        num_workers: int = 0,
        samples_per_epoch: int = 8192,
        validation_per_domain: int = 32,
        seconds: float = 2.0,
        seed: int = 42,
        validation_seconds: float | None = None,
        validation_batch_size: int | None = None,
        smoke: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage: str | None = None) -> None:
        teacher_imports(self.hparams.repo)
        upstream_data = importlib.import_module("flow_bitrate.data")
        crops = importlib.import_module("flow_bitrate.train_postfilter")
        rows = upstream_data.read_manifest(
            self.hparams.manifest,
            dataset=self.hparams.dataset,
            **({"check_files": False} if self.hparams.smoke else {}),
        )
        if self.hparams.dataset == "jamendo":
            validation_seconds = self.hparams.validation_seconds or 10.0
            self.train_dataset = JamendoWaveformBatch(
                crops.JamendoCrops(
                    rows, "train", self.hparams.seed, seconds=self.hparams.seconds
                ),
                upstream_data.matched_seed,
            )
            self.val_dataset = JamendoWaveformBatch(
                crops.JamendoCrops(
                    rows,
                    "val",
                    self.hparams.seed,
                    per_domain=self.hparams.validation_per_domain,
                    seconds=validation_seconds,
                ),
                upstream_data.matched_seed,
            )
        else:
            rank = self.trainer.global_rank if self.trainer is not None else 0
            self.train_dataset = WaveformBatch(
                crops.AudioCrops(
                    rows,
                    "train",
                    samples=self.hparams.samples_per_epoch,
                    seed=self.hparams.seed + rank,
                    seconds=self.hparams.seconds,
                )
            )
            self.val_dataset = WaveformBatch(
                crops.AudioCrops(
                    rows,
                    "val",
                    per_domain=self.hparams.validation_per_domain,
                    seed=self.hparams.seed,
                    seconds=self.hparams.validation_seconds or self.hparams.seconds,
                )
            )

    def _jamendo_dataloader(self, training: bool) -> DataLoader:
        dataset = self.train_dataset if training else self.val_dataset
        rank = self.trainer.global_rank if self.trainer is not None else 0
        world_size = self.trainer.world_size if self.trainer is not None else 1
        sampler = EpochTrackSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=training,
            seed=self.hparams.seed,
        )
        batch_size = (
            self.hparams.batch_size
            if training
            else self.hparams.validation_batch_size or 1
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=self.hparams.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.hparams.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        if self.hparams.dataset == "jamendo":
            return self._jamendo_dataloader(training=True)
        loader = CommonVoiceDataModule.train_dataloader(self)
        rank = self.trainer.global_rank if self.trainer is not None else 0
        # Upstream AudioCrops uses worker_info.seed. Give each rank a distinct
        # worker generator as well as a distinct no-worker crop seed above.
        loader.generator = torch.Generator().manual_seed(self.hparams.seed + rank)
        return loader

    def val_dataloader(self) -> DataLoader:
        if self.hparams.dataset == "jamendo":
            return self._jamendo_dataloader(training=False)
        return CommonVoiceDataModule.val_dataloader(self)


class TeacherDistillation(L.LightningModule):
    def __init__(
        self,
        teacher_repo: str,
        teacher_checkpoint: str,
        teacher_model_dir: str | None = None,
        model_size: str = "tiny",
        learning_rate: float = 2e-4,
        teacher_steps: int = 24,
        teacher_solver: str = "midpoint",
        stopgrad_type: str = "convex",
        diag_weight: float = 0.0,
        seed: int = 42,
        teacher: FrozenTeacher | None = None,
        teacher_config: str | None = None,
        teacher_preset: str | None = None,
    ) -> None:
        super().__init__()
        teacher_repo = str(Path(teacher_repo).resolve())
        teacher_checkpoint = str(Path(teacher_checkpoint).resolve())
        teacher_config = str(Path(teacher_config).resolve()) if teacher_config else None
        teacher_model_dir = (
            str(Path(teacher_model_dir).resolve())
            if teacher_model_dir is not None
            else None
        )
        self.save_hyperparameters(ignore=["teacher"])
        self.teacher = (
            teacher
            if teacher is not None
            else load_teacher(
                teacher_repo,
                teacher_checkpoint,
                teacher_model_dir,
                teacher_config=teacher_config,
                teacher_preset=teacher_preset,
            )
        )
        self.student = ConditionalFlowMap(model_size)

    def forward(
        self,
        x: torch.Tensor,
        s: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        return self.student(x, s, t, condition)

    def _compute_loss(self, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
        audio = batch[0]  # [B,1,L], raw teacher-domain waveform at 48 kHz.
        condition, _ = self.teacher.prepare(audio)
        s, t = sample_s_t(len(audio), delta=1.0)
        s, t = s.to(audio), t.to(audio)
        # Jamendo batches carry stable per-track/epoch seeds from the upstream loader.
        seeds = (
            batch[1].tolist()
            if len(batch) > 1
            else torch.randint(0, 2**31 - 1, (len(audio),)).tolist()
        )
        state = self.teacher.states_at(
            condition, s, seeds, self.hparams.teacher_steps, self.hparams.teacher_solver
        )
        return lmd_loss(
            self.student,
            self.teacher,
            state,
            s,
            t,
            condition,
            self.hparams.stopgrad_type,
            self.hparams.diag_weight,
        )

    # Reuse logging, batch weighting, forward-AD-safe validation, and LR scheduling.
    training_step = TwoStepModel.training_step
    configure_optimizers = TwoStepModel.configure_optimizers

    def validation_step(
        self, batch: tuple[torch.Tensor, ...], batch_idx: int
    ) -> torch.Tensor:
        # Fixed validation times/noise without changing subsequent training RNG draws.
        audio = batch[0]
        devices = [audio.device.index] if audio.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.hparams.seed + 1_000_000 + batch_idx)
            return TwoStepModel.validation_step(self, batch, batch_idx)

    @torch.no_grad()
    def _student_state(
        self,
        condition: torch.Tensor,
        native_state: torch.Tensor,
        K: int,
    ) -> torch.Tensor:
        # condition: complex [B,1,F,T]; native_state/result: real [B,2,F,T].
        packed = pack_complex(condition)
        return sample_flow(
            lambda x, s, t: self(x, s, t, packed),
            self.teacher.cartesian(native_state),
            K,
        )

    @torch.no_grad()
    def _sample_condition(
        self,
        condition: torch.Tensor,
        info: tuple,
        K: int,
        seed: int,
    ) -> torch.Tensor:
        native = self.teacher.initial_state(
            condition, [seed + i for i in range(len(condition))]
        )
        return self.teacher.decode(self._student_state(condition, native, K), info)

    @torch.no_grad()
    def comparison_samples(
        self,
        audio: torch.Tensor,
        seeds: list[int],
        K: int = 4,
        teacher_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Paired student/teacher waveforms [B,1,L] from identical initial states."""
        condition, info = self.teacher.prepare(audio)
        initial = self.teacher.initial_state(condition, seeds)
        student = self._student_state(condition, initial.clone(), K)
        teacher = self.teacher.integrate(
            initial.clone(),
            condition,
            audio.new_ones(len(audio)),
            teacher_steps if teacher_steps is not None else self.hparams.teacher_steps,
            self.hparams.teacher_solver,
        )
        return self.teacher.decode(student, info), self.teacher.decode(teacher, info)

    @torch.no_grad()
    def sample(self, audio: torch.Tensor, K: int = 4, seed: int = 42) -> torch.Tensor:
        """Full codec + student pipeline from original audio [B,1,L]."""
        condition, info = self.teacher.prepare(audio)
        return self._sample_condition(condition, info, K, seed)

    @torch.no_grad()
    def enhance(self, coarse: torch.Tensor, K: int = 4, seed: int = 42) -> torch.Tensor:
        """Student-only postfilter for an already decoded codec waveform [B,1,L]."""
        condition, _, info = self.teacher.postfilter.codec.preprocess(coarse.float())
        return self._sample_condition(condition, info, K, seed)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        # Frozen NDAC/teacher weights are reloaded from the source checkpoint, not duplicated.
        checkpoint["state_dict"] = {
            key: value
            for key, value in checkpoint["state_dict"].items()
            if not key.startswith("teacher.")
        }

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["state_dict"].update(
            {
                f"teacher.{key}": value
                for key, value in self.teacher.state_dict().items()
            }
        )


class AllocationTimer(Timer):
    """Give each resumed allocation a fresh wall-clock budget."""

    def load_state_dict(self, state_dict: dict) -> None:
        # Lightning's default Timer accumulates time across resumed fits.
        super().load_state_dict({})


class SmokeCheck(L.Callback):
    """Check actual gradients, optimizer updates, and validation during a short fit."""

    def __init__(self, steps: int = 3) -> None:
        self.steps = steps
        self.gradient_steps = 0
        self.validations = 0

    def on_train_start(self, trainer: L.Trainer, model: TeacherDistillation) -> None:
        self.initial_weight = next(model.student.parameters()).detach().clone()
        print(f"Smoke rank={trainer.global_rank}, device={model.device}", flush=True)

    def on_before_optimizer_step(
        self,
        trainer: L.Trainer,
        model: TeacherDistillation,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        gradients = [p.grad for p in model.student.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise RuntimeError("Smoke check: missing or nonfinite student gradients")
        norm = (
            torch.stack([g.detach().float().square().sum() for g in gradients])
            .sum()
            .sqrt()
        )
        if not torch.isfinite(norm) or norm <= 0:
            raise RuntimeError("Smoke check: nonfinite or zero student gradient norm")
        if any(p.grad is not None for p in model.teacher.parameters()):
            raise RuntimeError("Smoke check: frozen teacher received gradients")
        model.log(
            "smoke/gradient_norm", norm, on_step=True, on_epoch=False, sync_dist=True
        )
        self.gradient_steps += 1

    def on_validation_epoch_end(
        self, trainer: L.Trainer, model: TeacherDistillation
    ) -> None:
        if not trainer.sanity_checking:
            self.validations += 1

    def on_train_end(self, trainer: L.Trainer, model: TeacherDistillation) -> None:
        loss = trainer.callback_metrics.get("val_loss")
        if (
            trainer.global_step != self.steps
            or self.gradient_steps != self.steps
            or self.validations < 1
            or loss is None
            or not torch.isfinite(loss)
        ):
            raise RuntimeError(
                "Smoke check: expected three updates and finite validation loss"
            )
        if torch.equal(self.initial_weight, next(model.student.parameters()).detach()):
            raise RuntimeError("Smoke check: student weights did not update")


def finish_smoke(
    trainer: L.Trainer,
    model: TeacherDistillation,
    check: SmokeCheck,
    checkpoint: Path,
) -> None:
    """Reload the saved student, and mark success only after the complete check."""
    trainer.strategy.barrier()
    if not trainer.is_global_zero:
        return
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    restored = ConditionalFlowMap(model.hparams.model_size)
    restored.load_state_dict(
        {
            key.removeprefix("student."): value
            for key, value in saved["state_dict"].items()
            if key.startswith("student.")
        }
    )
    for name, value in model.student.state_dict().items():
        if not torch.equal(value.cpu(), restored.state_dict()[name]):
            raise RuntimeError(f"Smoke check: checkpoint mismatch in {name}")
    report = dict(
        passed=True,
        world_size=trainer.world_size,
        optimizer_steps_per_rank=check.gradient_steps,
        validation_cycles=check.validations,
        validation_loss=float(trainer.callback_metrics["val_loss"]),
        checkpoint_reloaded=str(checkpoint.resolve()),
    )
    marker = checkpoint.parent / "smoke_success.json"
    marker.write_text(json.dumps(report, indent=2) + "\n")
    for logger in trainer.loggers:
        logger.log_metrics({"smoke/passed": 1}, step=trainer.global_step)
        logger.save()
    print(f"SMOKE PASSED: {marker}", flush=True)


class ValidationAudioLogger(L.Callback):
    """Log a capped, paired listening table during the first validation pass per epoch."""

    def __init__(
        self,
        logger: WandbLogger,
        num_samples: int = 2,
        student_nfe: int = 4,
        teacher_steps: int | None = None,
        sample_rate: int = 48_000,
    ) -> None:
        self.logger = logger
        self.num_samples = num_samples
        self.student_nfe = student_nfe
        self.teacher_steps = teacher_steps
        self.sample_rate = sample_rate
        self._epoch: int | None = None
        self._rows: list[list] = []
        self._remaining = 0

    def on_validation_epoch_start(
        self, trainer: L.Trainer, pl_module: TeacherDistillation
    ) -> None:
        self._rows = []
        self._remaining = 0
        if (
            not trainer.is_global_zero
            or trainer.sanity_checking
            or self._epoch == trainer.current_epoch
        ):
            return
        self._epoch = trainer.current_epoch
        self._remaining = self.num_samples

    @torch.no_grad()
    def on_validation_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: TeacherDistillation,
        outputs: torch.Tensor,
        batch: tuple[torch.Tensor, ...],
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if (
            not trainer.is_global_zero
            or trainer.sanity_checking
            or self._remaining <= 0
        ):
            return
        import wandb

        count = min(self._remaining, len(batch[0]))
        audio = batch[0][:count]  # [B,1,L]; preserve unnormalized teacher-domain audio.
        seeds = (
            batch[1][:count].tolist()
            if len(batch) > 1
            else [
                pl_module.hparams.seed + i
                for i in range(len(self._rows), len(self._rows) + count)
            ]
        )
        student, teacher = pl_module.comparison_samples(
            audio, seeds, self.student_nfe, self.teacher_steps
        )
        steps = (
            self.teacher_steps
            if self.teacher_steps is not None
            else pl_module.hparams.teacher_steps
        )
        teacher_nfe = steps * (
            2 if pl_module.hparams.teacher_solver == "midpoint" else 1
        )
        for index in range(count):
            # Use a shared gain per pair: relative amplitudes remain comparable.
            peak = torch.maximum(
                student[index].abs().amax(), teacher[index].abs().amax()
            ).clamp_min(1)
            student_audio = (student[index, 0] / peak).float().cpu().numpy()  # [L].
            teacher_audio = (teacher[index, 0] / peak).float().cpu().numpy()  # [L].
            self._rows.append(
                [
                    trainer.current_epoch,
                    len(self._rows),
                    str(seeds[index]),
                    self.student_nfe,
                    teacher_nfe,
                    wandb.Audio(
                        student_audio,
                        sample_rate=self.sample_rate,
                        caption="Student postfilter",
                    ),
                    wandb.Audio(
                        teacher_audio,
                        sample_rate=self.sample_rate,
                        caption="Frozen teacher postfilter",
                    ),
                ]
            )
        self._remaining -= count

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: TeacherDistillation
    ) -> None:
        if trainer.is_global_zero and self._rows:
            self.logger.log_table(
                key="validation/audio",
                columns=[
                    "epoch",
                    "sample",
                    "seed",
                    "student_nfe",
                    "teacher_nfe",
                    "student",
                    "teacher",
                ],
                data=self._rows,
                step=trainer.global_step,
            )
        self._rows = []
        self._remaining = 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-repo", type=str, required=True)
    parser.add_argument("--teacher-checkpoint", type=str, required=True)
    teacher_settings = parser.add_mutually_exclusive_group()
    teacher_settings.add_argument(
        "--teacher-config",
        help="Original Postfilter hyperparameters JSON for EMA-only exports",
    )
    teacher_settings.add_argument(
        "--teacher-preset",
        choices=["small-disk-loss", "large-disk-loss"],
        help="Assumed upstream training recipe for EMA-only exports",
    )
    parser.add_argument(
        "--teacher-model-dir", help="Relocated NDAC/FlowDec asset directory"
    )
    parser.add_argument(
        "--manifest", help="Override the teacher config's audio manifest"
    )
    parser.add_argument(
        "--dataset", help="Optional manifest dataset filter (default: teacher config)"
    )
    parser.add_argument("--model-size", choices=list(MODEL_SIZES), default="tiny")
    parser.add_argument(
        "--teacher-steps", type=int, default=24, help="Teacher ODE steps to sample x_s"
    )
    parser.add_argument(
        "--teacher-solver", choices=["euler", "midpoint"], default="midpoint"
    )
    parser.add_argument("--stopgrad-type", choices=["none", "convex"], default="convex")
    parser.add_argument("--diag-weight", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--clip-seconds", type=float, default=2.0)
    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=8192,
        help="Generic crops only; Jamendo uses one crop per track per epoch",
    )
    parser.add_argument(
        "--validation-seconds",
        type=float,
        help="Validation crop duration (Jamendo: teacher config or 10 seconds)",
    )
    parser.add_argument(
        "--validation-batch-size",
        type=int,
        help="Jamendo validation batch size (default: 1)",
    )
    parser.add_argument("--validation-per-domain", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument(
        "--max-time", help="Per-launch graceful training time budget as DD:HH:MM:SS"
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1000,
        help="Save a resumable last checkpoint every N training steps",
    )
    parser.add_argument(
        "--val-every",
        type=int,
        default=100,
        help="Validate every N training batches across epochs",
    )
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--devices", type=parse_devices, default="auto")
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/distillation"))
    parser.add_argument("--resume", type=str)
    parser.add_argument("--wandb-project", default="flow-map-distillation")
    parser.add_argument("--wandb-run-name")
    parser.add_argument(
        "--wandb-mode", choices=["online", "offline", "disabled"], default="online"
    )
    parser.add_argument("--validation-audio-samples", type=int, default=2)
    parser.add_argument("--validation-student-nfe", type=int, default=4)
    parser.add_argument(
        "--validation-teacher-steps",
        type=int,
        help="Teacher comparison steps (default: --teacher-steps)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Three optimizer updates, small validation, and checkpoint reload check",
    )
    args = parser.parse_args(argv)
    if args.smoke:
        if args.resume is not None:
            parser.error("Start --smoke from fresh weights; omit --resume")
        args.max_steps = args.val_every = 3
        args.samples_per_epoch = 3 * args.batch_size
        args.validation_per_domain = min(args.validation_per_domain, 2)
        args.validation_audio_samples = min(args.validation_audio_samples, 2)
        args.output_dir = args.output_dir / "smoke"
    L.seed_everything(args.seed, workers=True)
    module = TeacherDistillation(
        args.teacher_repo,
        args.teacher_checkpoint,
        args.teacher_model_dir,
        args.model_size,
        args.learning_rate,
        args.teacher_steps,
        args.teacher_solver,
        args.stopgrad_type,
        args.diag_weight,
        args.seed,
        teacher_config=args.teacher_config,
        teacher_preset=args.teacher_preset,
    )
    config = module.teacher.postfilter.hparams.config
    dataset = args.dataset or config.get("dataset")
    validation_seconds = args.validation_seconds
    if validation_seconds is None and dataset == "jamendo":
        validation_seconds = config.get("evaluation_seconds", 10.0)
    data = TeacherAudioDataModule(
        str(Path(args.teacher_repo).resolve()),
        args.manifest or config["manifest"],
        dataset,
        args.batch_size,
        args.num_workers,
        args.samples_per_epoch,
        args.validation_per_domain,
        args.clip_seconds,
        args.seed,
        validation_seconds,
        args.validation_batch_size,
        smoke=args.smoke,
    )
    accelerator = args.accelerator
    if accelerator == "auto":
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    devices = args.devices
    if devices == "auto":
        devices = torch.cuda.device_count() if accelerator in {"gpu", "cuda"} else 1
    count = len(devices) if isinstance(devices, list) else devices
    strategy = (
        DDPStrategy(find_unused_parameters=False)
        if count * args.num_nodes > 1
        else "auto"
    )
    loggers = [CSVLogger(str(args.output_dir), name="logs")]
    callbacks = [
        TrainingLossPlot("LMD"),
        ModelCheckpoint(
            dirpath=args.output_dir / "checkpoints",
            save_last=True,
            save_top_k=1,
            every_n_train_steps=args.checkpoint_every,
            save_on_train_epoch_end=False,
        ),
        EarlyStopping(
            monitor="val_loss", mode="min", patience=100, check_on_train_epoch_end=False
        ),
    ]
    smoke_check = SmokeCheck() if args.smoke else None
    if args.max_time is not None:
        callbacks.append(AllocationTimer(duration=args.max_time))
    if smoke_check is not None:
        callbacks.append(smoke_check)
    if args.wandb_mode != "disabled":
        wandb_logger = WandbLogger(
            project=args.wandb_project,
            name=args.wandb_run_name,
            save_dir=str(args.output_dir),
            offline=args.wandb_mode == "offline",
        )
        loggers.append(wandb_logger)
        callbacks.append(
            ValidationAudioLogger(
                wandb_logger,
                args.validation_audio_samples,
                args.validation_student_nfe,
                args.validation_teacher_steps,
            )
        )
    trainer = L.Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=args.num_nodes,
        strategy=strategy,
        max_steps=args.max_steps,
        precision="32-true",
        inference_mode=False,
        num_sanity_val_steps=0,
        gradient_clip_val=1.0,
        default_root_dir=args.output_dir,
        check_val_every_n_epoch=None,
        val_check_interval=args.val_every,
        limit_val_batches=2 if args.smoke else 1.0,
        log_every_n_steps=1 if args.smoke else 50,
        logger=loggers,
        callbacks=callbacks,
    )
    trainer.fit(module, datamodule=data, ckpt_path=args.resume)
    checkpoint = args.output_dir / "distilled_flow.ckpt"
    trainer.save_checkpoint(checkpoint)
    if smoke_check is not None:
        finish_smoke(trainer, module, smoke_check, checkpoint)


if __name__ == "__main__":
    main()
