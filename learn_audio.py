"""ESC-50 self-distillation training on amplitude-compressed complex spectrograms.

Train on all visible CUDA GPUs:
    python learn_audio.py --accelerator gpu --devices auto
Train on two GPUs:
    python learn_audio.py --accelerator gpu --devices 2

Lightning DDP launches one process per device and shards training data. Batch
size is per process. All ranks participate in training, metric reductions, and
checkpoint saving; only global rank zero writes plots and audio. A main guard
keeps imports safe for subprocess launches and DataLoader workers.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from pathlib import Path

import lightning as L
import matplotlib
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import DDPStrategy

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn

from dataloading import (
    CLIP_SECONDS,
    DATA_DIR,
    HOP_LENGTH,
    N_FFT,
    SAMPLE_RATE,
    ComplexSpectrogram,
    CommonVoiceDataModule,
    ESC50DataModule,
)
from losses import esd_loss, lsd_loss, psd_loss

torch.set_float32_matmul_precision("medium")


# Presets specify (base convolution channels, time embedding width).
# Encoder widths are base_channels * (1, 2, 4, 8) for every size.
MODEL_SIZES: dict[str, tuple[int, int]] = {
    "tiny": (16, 64),
    "small": (32, 128),
    "medium": (64, 256),
    "large": (128, 512),
}


def make_schedules() -> tuple[
    tuple[
        Callable[[torch.Tensor], torch.Tensor],
        Callable[[torch.Tensor], torch.Tensor],
    ],
    tuple[
        Callable[[torch.Tensor], torch.Tensor],
        Callable[[torch.Tensor], torch.Tensor],
    ],
    tuple[
        Callable[[torch.Tensor], torch.Tensor],
        Callable[[torch.Tensor], torch.Tensor],
    ],
]:
    # Returns (alpha(t), d/dt alpha(t)), (beta(t), d/dt beta(t))), and (gamma(t), d/dt gamma(t)) for the stochastic interpolant.
    alpha = lambda t: 1.0 - t
    alpha_dot = lambda t: -torch.ones_like(t)
    beta = lambda t: t
    beta_dot = lambda t: torch.ones_like(t)
    gamma = lambda t: torch.zeros_like(t)
    return (alpha, alpha_dot), (beta, beta_dot), (gamma, gamma)


def sample_s_t(num_samples: int, delta: float) -> tuple[torch.Tensor, torch.Tensor]:
    # t ~ U[0,1]; s | t ~ U[max(0,t-delta), t], so s <= t and t-s <= delta.
    t_seed, s_seed = torch.rand(num_samples * 2).chunk(2, dim=0)
    s, t = torch.minimum(t_seed, s_seed), torch.maximum(t_seed, s_seed)
    return s, t


def make_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 4 or dim % 2:
        raise ValueError("Embedding dimension must be even and at least 4")
    frequencies = torch.exp(
        torch.linspace(0, math.log(100), dim // 2, device=t.device, dtype=t.dtype)
    )
    angles = t[:, None] * frequencies[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class AudioResBlock(nn.Module):
    """Residual Conv2d block with independent per-example normalization and time FiLM."""

    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(math.gcd(8, in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(math.gcd(8, out_channels), out_channels)
        self.time_proj = nn.Linear(time_dim, 2 * out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x, time_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(F.silu(time_emb)).chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(h))


class TwoStepUNet2D(nn.Module):
    """Complex spectrogram U-net: [B, 2, F, T] -> [B, 2, F, T], conditioned on s/t.

    Separate sinusoidal embeddings are concatenated in (s, t) order and injected
    through scale/shift projections in every encoder, bottleneck, and decoder block.
    Padding supports arbitrary positive frequency/frame counts; both axes are resampled.
    The first two input channels are the state; optional extra channels condition velocity.
    """

    def __init__(self, base_channels: int = 16, time_dim: int = 64, in_channels: int = 2):
        super().__init__()
        if base_channels < 1 or time_dim < 4 or time_dim % 2:
            raise ValueError("Invalid channel count or time embedding dimension")
        self.time_dim = time_dim
        self.in_channels = in_channels
        self.time_mlp = nn.Sequential(
            nn.Linear(2 * time_dim, 2 * time_dim),
            nn.SiLU(),
            nn.Linear(2 * time_dim, time_dim),
        )
        channels = [base_channels * m for m in (1, 2, 4, 8)]
        self.input_proj = nn.Conv2d(in_channels, channels[0], 3, padding=1)
        self.encoder = nn.ModuleList(
            [AudioResBlock(c, c, time_dim) for c in channels[:-1]]
        )
        self.down = nn.ModuleList(
            [
                nn.Conv2d(a, b, 4, stride=2, padding=1)
                for a, b in zip(channels[:-1], channels[1:])
            ]
        )
        self.middle = AudioResBlock(channels[-1], channels[-1], time_dim)
        self.up = nn.ModuleList(
            [
                nn.Conv2d(b, a, 3, padding=1)
                for a, b in reversed(list(zip(channels[:-1], channels[1:])))
            ]
        )
        self.decoder = nn.ModuleList(
            [AudioResBlock(2 * c, c, time_dim) for c in reversed(channels[:-1])]
        )
        self.output_proj = nn.Sequential(
            nn.GroupNorm(math.gcd(8, channels[0]), channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], 2, 3, padding=1),
        )

    def evaluate_velocity(
        self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate v directly: x/output [B, 2, F, T], s/t [B], without the skip connection."""
        if x.ndim != 4 or x.shape[1] != self.in_channels or min(x.shape[-2:]) < 1:
            raise ValueError(
                f"Expected spectrograms [batch, {self.in_channels}, frequency, frames]"
            )
        if s.shape != (x.shape[0],) or t.shape != s.shape:
            raise ValueError("s and t must each have shape [batch]")
        time_emb = self.time_mlp(
            torch.cat(
                [
                    make_time_embedding(s, self.time_dim),
                    make_time_embedding(t, self.time_dim),
                ],
                dim=-1,
            )
        )
        frequencies, frames = x.shape[-2:]
        h = self.input_proj(F.pad(x, (0, (-frames) % 8, 0, (-frequencies) % 8)))
        skips = []
        for block, down in zip(self.encoder, self.down):
            h = block(h, time_emb)
            skips.append(h)
            h = down(h)
        h = self.middle(h, time_emb)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            h = up(F.interpolate(h, size=skip.shape[-2:], mode="nearest"))
            h = block(torch.cat([h, skip], dim=1), time_emb)
        velocity = self.output_proj(h)[..., :frequencies, :frames]  # (B, 2, F, T)
        return velocity

    def forward(
        self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        return x[:, :2] + (t - s)[:, None, None, None] * self.evaluate_velocity(x, s, t)


class TwoStepModel(L.LightningModule):
    def __init__(
        self,
        learning_rate: float = 2e-4,
        delta: float = 0.25,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        loss_type: str = "lsd",
        stopgrad_type: str = "none",
        diag_fraction: float = 0.75,
        model_size: str = "tiny",
    ):
        super().__init__()
        self.save_hyperparameters()
        if loss_type not in {"lsd", "esd", "psd"}:
            raise ValueError("Choose loss_type from lsd, esd, psd")
        if stopgrad_type not in {"none", "convex", "full"} or (
            stopgrad_type == "full" and loss_type != "esd"
        ):
            raise ValueError("Choose stopgrad_type none/convex, or full for ESD only")
        if not 0 <= diag_fraction <= 1:
            raise ValueError("diag_fraction must be between 0 and 1")
        if not 0 < delta <= 1:
            raise ValueError("Choose delta in (0, 1]")
        if model_size not in MODEL_SIZES:
            raise ValueError(f"Choose model_size from {tuple(MODEL_SIZES)}")
        base_channels, time_dim = MODEL_SIZES[model_size]
        self.model = TwoStepUNet2D(base_channels=base_channels, time_dim=time_dim)
        self.spectrogram = ComplexSpectrogram(n_fft, hop_length)
        (
            (self.alpha, self.alpha_dot),
            (self.beta, self.beta_dot),
            (self.gamma, self.gamma_dot),
        ) = make_schedules()

    def forward(
        self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        return self.model(x, s, t)

    def evaluate_velocity(
        self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        # x/output: [B, 2, frequency, frames]; s, t: [B].
        return self.model.evaluate_velocity(x, s, t)

    def _compute_loss(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x_0, x_1 = batch  # Each [B, 2, frequency, frames].
        s, t = sample_s_t(x_0.shape[0], delta=self.hparams.delta)
        s = s.to(x_0)
        t = t.to(x_0)
        loss_fn = {"lsd": lsd_loss, "esd": esd_loss, "psd": psd_loss}[
            self.hparams.loss_type
        ]
        return loss_fn(
            model=self.model,
            x_0=x_0,
            x_1=x_1,
            s=s,
            t=t,
            alpha=self.alpha,
            alpha_dot=self.alpha_dot,
            beta=self.beta,
            beta_dot=self.beta_dot,
            gamma=self.gamma,
            gamma_dot=self.gamma_dot,
            stopgrad_type=self.hparams.stopgrad_type,
            diag_fraction=self.hparams.diag_fraction,
        )

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        loss = self._compute_loss(batch)
        self.log(
            "train_loss", loss, on_step=False, on_epoch=True, prog_bar=True,
            batch_size=batch[0].shape[0], sync_dist=True,
        )
        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        # Forward-mode AD (LSD/ESD JVPs) must stay enabled during validation.
        # Unlike no_grad, inference_mode disables it. Also handle trainers using
        # the default inference mode by converting their batch tensors here.
        with torch.inference_mode(False), torch.no_grad():
            batch = tuple(x.clone() if torch.is_inference(x) else x for x in batch)
            loss = self._compute_loss(batch)
        self.log(
            "val_loss", loss, on_step=False, on_epoch=True, prog_bar=True,
            batch_size=batch[0].shape[0], sync_dist=True,
        )
        return loss

    def predict_step(self, batch, batch_idx):
        # Include a final partial step when delta does not divide one.
        x_pred, _ = batch
        for step in range(math.ceil(1 / self.hparams.delta)):
            start = step * self.hparams.delta
            end = min((step + 1) * self.hparams.delta, 1.0)
            s = x_pred.new_full((x_pred.shape[0],), start)
            t = x_pred.new_full((x_pred.shape[0],), end)
            x_pred = self.model(x_pred, s, t)
        return x_pred

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.1, patience=50
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
                "monitor": "train_loss",
            },
        }


class TrainingLossPlot(L.Callback):
    """Record batch losses and plot their trajectory after each fit."""

    def __init__(self, label: str):
        super().__init__()
        self.label = label
        self.steps = []
        self.losses = []

    def on_train_start(self, trainer, pl_module):
        self.steps.clear()
        self.losses.clear()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if outputs is None:
            return
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        if loss is None:
            return
        # Every rank must enter this collective before rank-zero-only output.
        mean_loss = trainer.strategy.reduce(loss.detach(), reduce_op="mean")
        if trainer.is_global_zero:
            self.steps.append(trainer.global_step)
            self.losses.append(mean_loss.cpu().item())


def write_audio(path, waveform, sample_rate):
    """Peak-normalize only the listening copy, retaining raw tensors separately."""
    audio = waveform.detach().cpu().numpy()
    peak = np.max(np.abs(audio))
    sf.write(path, audio / peak if peak > 0 else audio, sample_rate)


def save_visualizations(
    model, data, history, output_dir, sample_rate, clip_samples, num_samples
):
    """Save the notebook figures and listening examples on global rank zero."""
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        steps, losses = np.asarray(history.steps), np.asarray(history.losses)
        valid = (steps > 0) & np.isfinite(losses) & (losses > 0)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(steps[valid], losses[valid], label=history.label, alpha=0.8)
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="Training step",
            ylabel="Training loss",
            title="Training loss trajectory",
        )
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "training_loss.png")
        plt.close(fig)
        np.savez(output_dir / "training_loss.npz", steps=steps, losses=losses)
    except Exception as exc:
        print(f"Failed to save training loss plot: {exc}")

    try:
        s, t = sample_s_t(1000, delta=model.hparams.delta)
        fig, ax = plt.subplots()
        ax.scatter(s.numpy(), t.numpy(), alpha=0.5)
        ax.plot([0, 1], [0, 1], "k--")
        ax.set(xlabel="s", ylabel="t", aspect="equal", title="Sampled time pairs")
        fig.savefig(output_dir / "time_pairs.png")
        plt.close(fig)
    except Exception as exc:
        print(f"Failed to save time pair plot: {exc}")

    if num_samples == 0:
        return

    model.eval()
    with torch.no_grad():
        # Match the dataset's Gaussian source in compressed STFT coordinates.
        template = model.spectrogram(
            torch.zeros(1, 1, clip_samples, device=model.device)
        )
        noise = torch.randn(num_samples, *template.shape[1:], device=model.device)
        generated_spectrograms = model.predict_step((noise, None), 0)
        generated = model.spectrogram.inverse(
            generated_spectrograms, length=clip_samples
        ).cpu()
    torch.save(generated_spectrograms.cpu(), output_dir / "generated_spectrograms.pt")
    torch.save(generated, output_dir / "generated_audio.pt")
    seconds = np.arange(clip_samples) / sample_rate
    fig, axes = plt.subplots(
        num_samples, 2, figsize=(12, 2.5 * num_samples), squeeze=False
    )
    for i, waveform in enumerate(generated[:, 0]):
        axes[i, 0].plot(seconds, waveform.numpy(), linewidth=0.5)
        axes[i, 0].set(
            xlabel="Seconds", ylabel="Amplitude", title=f"Generated audio {i + 1}"
        )
        nfft = min(512, clip_samples)
        axes[i, 1].specgram(
            waveform.numpy(), NFFT=nfft, Fs=sample_rate, noverlap=nfft // 2
        )
        axes[i, 1].set(xlabel="Seconds", ylabel="Hz", title="Spectrogram")
        write_audio(output_dir / f"generated_{i + 1:02d}.wav", waveform, sample_rate)
    fig.tight_layout()
    fig.savefig(output_dir / "generated_audio.png")
    plt.close(fig)
    # Use the dataset directly: the distributed validation sampler could omit examples.
    for i in range(min(num_samples, len(data.val_dataset))):
        _, spectrogram = data.val_dataset[i]
        # The validation dataset may be wrapped in a Subset. Use the model's
        # matching transform on its device instead of assuming dataset attributes.
        waveform = model.spectrogram.inverse(
            spectrogram.to(model.device), length=clip_samples
        ).cpu()
        write_audio(output_dir / f"reference_{i + 1:02d}.wav", waveform[0], sample_rate)


def parse_devices(value):
    if value == "auto":
        return value
    try:
        if "," in value:
            devices = [int(part) for part in value.split(",")]
            if min(devices) < 0 or len(set(devices)) != len(devices):
                raise ValueError
            return devices
        count = int(value)
        if count < 1:
            raise ValueError
        return count
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Use auto, a positive count, or GPU IDs such as 0,2"
        ) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=["esc50", "commonvoice"], default="esc50")
    parser.add_argument("--data-dir", type=Path,
                        help="Extracted dataset root; defaults to data/ESC-50-master or data/common_voice/fr")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/audio"))
    parser.add_argument(
        "--accelerator", choices=["auto", "cpu", "gpu", "cuda", "mps"], default="auto"
    )
    parser.add_argument(
        "--devices",
        type=parse_devices,
        default="auto",
        help="auto, device count, or GPU IDs (e.g. 0,2)",
    )
    parser.add_argument(
        "--num-nodes",
        type=int,
        default=1,
        help="Nodes with shared dataset/output storage",
    )
    parser.add_argument(
        "--batch-size", type=int, default=8, help="Batch size per device"
    )
    parser.add_argument(
        "--num-workers", type=int, default=0, help="DataLoader workers per process"
    )
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    parser.add_argument("--clip-seconds", type=float, default=CLIP_SECONDS)
    parser.add_argument(
        "--n-fft", type=int, default=N_FFT, help="Even STFT window/FFT size"
    )
    parser.add_argument(
        "--hop-length",
        type=int,
        default=HOP_LENGTH,
        help="STFT frame stride in samples",
    )
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--delta", type=float, default=0.25)
    parser.add_argument("--loss-type", choices=["lsd", "esd", "psd"], default="lsd")
    parser.add_argument("--model-size", choices=list(MODEL_SIZES), default="tiny",
                        help="U-net capacity preset (tiny preserves the original architecture)")
    parser.add_argument("--diag-fraction", type=float, default=0.75,
                        help="Fraction of each local batch reserved for diagonal fitting")
    parser.add_argument(
        "--stopgrad-type",
        choices=["none", "convex", "full"],
        default="none",
        help="none: full gradients; convex: detached self-targets; full: ESD advective stop-gradient",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-samples",
        type=int,
        default=3,
        help="Generated and reference WAV count; 0 skips audio generation",
    )
    parser.add_argument(
        "--resume", type=Path, help="Resume from a Lightning checkpoint"
    )
    args = parser.parse_args(argv)
    if args.stopgrad_type == "full" and args.loss_type != "esd":
        parser.error("--stopgrad-type full is only defined for ESD")
    if (
        args.sample_rate <= 0
        or not math.isfinite(args.clip_seconds)
        or args.clip_seconds <= 0
        or args.max_steps <= 0
        or args.num_nodes <= 0
        or args.num_samples < 0
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        parser.error(
            "Sample rate, clip duration, steps, nodes, and learning rate must be positive; samples must be nonnegative"
        )
    clip_samples = round(args.sample_rate * args.clip_seconds)
    if clip_samples < 8:
        parser.error("Clips must contain at least 8 audio samples")

    if args.n_fft < 4 or args.n_fft % 2 or not 0 < args.hop_length <= args.n_fft // 2:
        parser.error(
            "--n-fft must be even and >= 4; --hop-length must be in [1, n_fft/2]"
        )

    # Explicitly select CUDA when available; auto uses every visible CUDA GPU.
    accelerator = args.accelerator
    if accelerator == "auto":
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    devices = args.devices
    if devices == "auto":
        devices = torch.cuda.device_count() if accelerator in {"gpu", "cuda"} else 1
    world_devices = len(devices) if isinstance(devices, list) else devices
    if world_devices < 1:
        parser.error(
            "No CUDA GPUs are visible; select --accelerator cpu for CPU training"
        )
    strategy = (
        DDPStrategy(find_unused_parameters=False)
        if world_devices * args.num_nodes > 1
        else "auto"
    )

    L.seed_everything(args.seed, workers=True)
    data_class = ESC50DataModule if args.dataset == "esc50" else CommonVoiceDataModule
    data_dir = args.data_dir or (
        DATA_DIR / "ESC-50-master"
        if args.dataset == "esc50"
        else DATA_DIR / "common_voice" / "fr"
    )
    data = data_class(
        data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        sample_rate=args.sample_rate,
        clip_samples=clip_samples,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        **({"split_seed": args.seed} if args.dataset == "commonvoice" else {}),
    )
    model = TwoStepModel(
        learning_rate=args.learning_rate,
        delta=args.delta,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        loss_type=args.loss_type,
        stopgrad_type=args.stopgrad_type,
        diag_fraction=args.diag_fraction,
        model_size=args.model_size,
    )
    history = TrainingLossPlot(args.loss_type.upper())
    trainer = L.Trainer(
        accelerator=accelerator,
        devices=devices,
        num_nodes=args.num_nodes,
        strategy=strategy,
        use_distributed_sampler=True,
        max_steps=args.max_steps,
        precision="32-true",
        gradient_clip_val=1.0,
        inference_mode=False,  # Validation losses use forward-mode time/spatial derivatives.
        num_sanity_val_steps=0,
        callbacks=[
            history,
            EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=100,
                check_on_train_epoch_end=False,
            ),
        ],
        default_root_dir=args.output_dir,
        logger=CSVLogger(save_dir=str(args.output_dir), name="logs", version="train"),
    )
    # Notebook checkpoints may contain a pathlib dataset root in their hyperparameters.
    with torch.serialization.safe_globals([type(Path())]):
        trainer.fit(model, datamodule=data, ckpt_path=args.resume)
    # All ranks enter Lightning's checkpoint API; Lightning writes on rank zero.
    trainer.save_checkpoint(args.output_dir / "audio_flow.ckpt")
    if trainer.is_global_zero:
        save_visualizations(
            model,
            data,
            history,
            args.output_dir,
            args.sample_rate,
            clip_samples,
            args.num_samples,
        )
        print(
            f"Saved checkpoint, loss plots, and listening artifacts to {args.output_dir}"
        )
    trainer.strategy.barrier()


if __name__ == "__main__":
    main()
