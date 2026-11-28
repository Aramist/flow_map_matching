"""ESC-50 and CommonVoice audio preprocessing and Lightning data loaders.

Audio clips are normalized before conversion to amplitude-compressed complex
spectrograms. This module is shared by training, inference, and data workers.
"""

from __future__ import annotations

import csv
import math
import urllib.request
import zipfile
from numbers import Integral
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

DATA_DIR = Path("data/")
SAMPLE_RATE = 16_000
CLIP_SECONDS = 5.0
CLIP_SAMPLES = round(SAMPLE_RATE * CLIP_SECONDS)
N_FFT = 512
HOP_LENGTH = 128
MAGNITUDE_EXPONENT = 0.3


class ComplexSpectrogram(nn.Module):
    """Mono waveform [..., 1, L] <-> real/imag channels [..., 2, F, T].

    Preserve phase and compress magnitude to |X|**0.3, following the transform
    convention in FlowDec's feature_extractors.py (with unit scale factor):
    https://github.com/facebookresearch/FlowDec/blob/main/flowdec/data/feature_extractors.py
    Use identical centered, one-sided Hann STFT/iSTFT settings in both directions.
    Constant boundary padding also supports clips shorter than the FFT window.
    """

    def __init__(self, n_fft=N_FFT, hop_length=HOP_LENGTH):
        super().__init__()
        if n_fft < 4 or n_fft % 2 or not 0 < hop_length <= n_fft // 2:
            raise ValueError(
                "n_fft must be even and >= 4; hop_length must be in [1, n_fft/2]"
            )
        self.n_fft, self.hop_length = n_fft, hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, waveform):
        if waveform.ndim < 2 or waveform.shape[-2] != 1 or waveform.shape[-1] < 1:
            raise ValueError("Expected mono waveforms [..., 1, samples]")
        batch_shape = waveform.shape[:-2]
        spectrum = torch.stft(
            waveform.reshape(-1, waveform.shape[-1]),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window.to(waveform),
            center=True,
            pad_mode="constant",
            onesided=True,
            return_complex=True,
        )
        compressed = torch.polar(
            spectrum.abs().pow(MAGNITUDE_EXPONENT), spectrum.angle()
        )
        channels = torch.stack((compressed.real, compressed.imag), dim=1)
        return channels.reshape(*batch_shape, *channels.shape[-3:])

    def inverse(self, channels, length):
        if (
            channels.ndim < 3
            or channels.shape[-3] != 2
            or channels.shape[-2] != self.n_fft // 2 + 1
        ):
            raise ValueError("Expected real/imag channels [..., 2, n_fft/2+1, frames]")
        if length < 1:
            raise ValueError("Waveform length must be positive")
        batch_shape = channels.shape[:-3]
        compressed = torch.complex(channels[..., 0, :, :], channels[..., 1, :, :])
        spectrum = torch.polar(
            compressed.abs().pow(1 / MAGNITUDE_EXPONENT), compressed.angle()
        )
        waveform = torch.istft(
            spectrum.reshape(-1, *spectrum.shape[-2:]),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window.to(channels),
            center=True,
            onesided=True,
            length=length,
        )
        return waveform.reshape(*batch_shape, 1, length)


def download_esc50(root=DATA_DIR):
    root = Path(root)
    if (root / "meta/esc50.csv").is_file() and (root / "audio").is_dir():
        return root
    root.parent.mkdir(parents=True, exist_ok=True)
    archive = root.parent / "esc50-master.zip"
    partial = archive.with_suffix(".zip.part")
    if not archive.exists():
        print("Downloading ESC-50 (~600 MB)...")
        urllib.request.urlretrieve(
            "https://github.com/karoldvl/ESC-50/archive/master.zip", partial
        )
        partial.replace(archive)
    with zipfile.ZipFile(archive) as zf:
        # Extract only the dataset files, rejecting any path outside the dataset.
        for member in zf.infolist():
            parts = Path(member.filename).parts
            if len(parts) < 3 or parts[0] != "ESC-50-master":
                continue
            relative = Path(*parts[1:])
            if ".." in relative.parts or relative.parts[0] not in {"audio", "meta"}:
                continue
            target = root / relative
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as source, target.open("wb") as dest:
                    import shutil

                    shutil.copyfileobj(source, dest)
    if not (root / "meta/esc50.csv").is_file():
        raise RuntimeError("Archive did not contain ESC-50 metadata")
    return root


class ESC50Dataset(Dataset):
    """Pairs of Gaussian noise and compressed complex STFTs shaped [2, F, T]."""

    def __init__(
        self,
        root,
        folds,
        sample_rate=SAMPLE_RATE,
        clip_samples=CLIP_SAMPLES,
        training=True,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    ):
        if sample_rate <= 0 or clip_samples <= 0:
            raise ValueError("Sample rate and clip length must be positive")
        self.root = Path(root)
        self.sample_rate, self.clip_samples = sample_rate, clip_samples
        self.training = training
        self.spectrogram = ComplexSpectrogram(n_fft, hop_length)
        with (self.root / "meta/esc50.csv").open(newline="") as stream:
            self.rows = [
                row for row in csv.DictReader(stream) if int(row["fold"]) in folds
            ]
        if not self.rows:
            raise ValueError(f"No ESC-50 recordings for folds {folds}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        audio, rate = sf.read(
            self.root / "audio" / row["filename"], dtype="float32", always_2d=True
        )
        audio = audio.mean(axis=1)  # Downmix to mono if needed.
        if rate != self.sample_rate:
            divisor = math.gcd(rate, self.sample_rate)
            audio = resample_poly(audio, self.sample_rate // divisor, rate // divisor)
        waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32).copy())
        if not torch.isfinite(waveform).all():
            raise ValueError(f"Nonfinite audio in {row['filename']}")
        extra = waveform.numel() - self.clip_samples
        if extra > 0:
            start = int(torch.randint(extra + 1, ())) if self.training else extra // 2
            waveform = waveform[start : start + self.clip_samples]
        elif extra < 0:
            waveform = F.pad(waveform, (0, -extra))
        # Normalize the final clip, including padding, using population variance.
        waveform = waveform - waveform.mean()
        std = waveform.std(correction=0)
        waveform = waveform / std.clamp_min(1e-8)
        target = self.spectrogram(waveform.unsqueeze(0))  # [2, frequency, frames]
        # Source is IID N(0,1) in each spectral channel, not an STFT of waveform noise.
        # Fixed validation source noise, independent of training RNG state.
        noise = (
            torch.randn_like(target)
            if self.training
            else torch.randn(
                target.shape, generator=torch.Generator().manual_seed(index)
            )
        )
        return noise, target


def _validate_audio_settings(sample_rate: int, clip_samples: int) -> None:
    if (
        not isinstance(sample_rate, Integral)
        or isinstance(sample_rate, bool)
        or sample_rate <= 0
    ):
        raise ValueError("sample_rate must be a positive integer")
    if (
        not isinstance(clip_samples, Integral)
        or isinstance(clip_samples, bool)
        or clip_samples <= 0
    ):
        raise ValueError("clip_samples must be a positive integer")


class CommonVoiceDataset(Dataset):
    """Gaussian source/target spectrogram pairs [2, frequency, frames] from local clips."""

    def __init__(
        self,
        root: Path | str,
        sample_rate: int = SAMPLE_RATE,
        clip_samples: int = CLIP_SAMPLES,
        training: bool = True,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
    ):
        _validate_audio_settings(sample_rate, clip_samples)
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.clip_samples = clip_samples
        self.training = training
        self.spectrogram = ComplexSpectrogram(n_fft, hop_length)
        meta_path = self.root / "clip_durations.tsv"
        df = pd.read_csv(meta_path, sep="\t")
        clip_names = df["clip"].tolist()
        # Paths to mp3 files
        self.clip_paths = [self.root / "clips" / name for name in clip_names]

    def __len__(self) -> int:
        return len(self.clip_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        clip_path = self.clip_paths[index]
        audio, rate = sf.read(clip_path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)  # Downmix to mono if needed.
        if rate != self.sample_rate:
            divisor = math.gcd(rate, self.sample_rate)
            audio = resample_poly(audio, self.sample_rate // divisor, rate // divisor)
        waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32).copy())
        if not torch.isfinite(waveform).all():
            raise ValueError(f"Nonfinite audio in {clip_path}")
        extra = waveform.numel() - self.clip_samples
        if extra > 0:
            start = int(torch.randint(extra + 1, ())) if self.training else extra // 2
            waveform = waveform[start : start + self.clip_samples]
        elif extra < 0:
            waveform = F.pad(waveform, (0, -extra))
        # Normalize the final clip, including padding, using population variance.
        waveform = waveform - waveform.mean()
        std = waveform.std(correction=0)
        waveform = waveform / std.clamp_min(1e-8)
        target = self.spectrogram(waveform.unsqueeze(0))  # [2, frequency, frames]
        noise = (
            torch.randn_like(target)
            if self.training
            else torch.randn(
                target.shape, generator=torch.Generator().manual_seed(index)
            )
        )
        return noise, target


class CommonVoiceDataModule(L.LightningDataModule):
    def __init__(
        self,
        root: Path | str = DATA_DIR / "common_voice" / "fr",
        batch_size: int = 8,
        num_workers: int = 0,
        sample_rate: int = SAMPLE_RATE,
        clip_samples: int = CLIP_SAMPLES,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        split_seed: int = 42,
    ):
        super().__init__()
        _validate_audio_settings(sample_rate, clip_samples)
        if batch_size <= 0 or num_workers < 0:
            raise ValueError("Invalid batch size or worker count")
        root = str(
            root
        )  # Keep checkpoint hyperparameters compatible with weights-only loading.
        self.save_hyperparameters()
        self.train_dataset = self.val_dataset = None

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "fit", "validate"):
            kwargs = dict(
                root=self.hparams.root,
                sample_rate=self.hparams.sample_rate,
                clip_samples=self.hparams.clip_samples,
                n_fft=self.hparams.n_fft,
                hop_length=self.hparams.hop_length,
            )
            self.train_dataset = CommonVoiceDataset(training=True, **kwargs)
            self.val_dataset = CommonVoiceDataset(training=False, **kwargs)
            total = len(self.train_dataset)
            if total < 2:
                raise ValueError(
                    "CommonVoice needs at least two clips for a train/validation split"
                )
            num_train = int(total * 0.9)
            # One reproducible permutation, independent of global RNG and distributed rank.
            generator = torch.Generator().manual_seed(self.hparams.split_seed)
            indices = torch.randperm(total, generator=generator).tolist()
            # Different dataset instances preserve random training vs. center validation crops.
            self.train_dataset = Subset(self.train_dataset, indices[:num_train])
            self.val_dataset = Subset(self.val_dataset, indices[num_train:])

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("Call setup('fit') first")
        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.hparams.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("Call setup('fit') first")
        return DataLoader(
            self.val_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.hparams.num_workers > 0,
        )


class ESC50DataModule(L.LightningDataModule):
    def __init__(
        self,
        root: Path | str = DATA_DIR / "ESC-50-master",
        batch_size: int = 8,
        num_workers: int = 0,
        sample_rate: float = SAMPLE_RATE,
        clip_samples: int = CLIP_SAMPLES,
        val_fold: int = 5,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
    ):
        super().__init__()
        if batch_size <= 0 or num_workers < 0 or val_fold not in range(1, 6):
            raise ValueError("Invalid batch size, worker count, or validation fold")
        root = str(
            root
        )  # Keep checkpoint hyperparameters compatible with weights-only loading.
        self.save_hyperparameters()
        # Dataset storage must be shared across nodes; download only on global rank zero.
        self.prepare_data_per_node = False
        self.train_dataset = self.val_dataset = None

    def prepare_data(self):
        download_esc50(self.hparams.root)

    def setup(self, stage=None):
        if stage in (None, "fit", "validate"):
            kwargs = dict(
                root=self.hparams.root,
                sample_rate=self.hparams.sample_rate,
                clip_samples=self.hparams.clip_samples,
                n_fft=self.hparams.n_fft,
                hop_length=self.hparams.hop_length,
            )
            self.train_dataset = ESC50Dataset(
                folds=[f for f in range(1, 6) if f != self.hparams.val_fold],
                training=True,
                **kwargs,
            )
            self.val_dataset = ESC50Dataset(
                folds=[self.hparams.val_fold], training=False, **kwargs
            )

    def train_dataloader(self):
        if self.train_dataset is None:
            raise RuntimeError("Call setup('fit') first")
        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            num_workers=self.hparams.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.hparams.num_workers > 0,
        )

    def val_dataloader(self):
        if self.val_dataset is None:
            raise RuntimeError("Call setup('fit') first")
        return DataLoader(
            self.val_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
