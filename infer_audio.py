"""Draw audio from a trained spectral flow map using exactly K evaluations.

Example:
    python infer_audio.py --checkpoint outputs/audio/audio_flow.ckpt --K 4 --num-samples 8

K is independent of the checkpoint's training delta. Each step maps from i/K
 to (i+1)/K. WAV files are peak-normalized listening copies; --save-tensors also
preserves the unnormalized waveforms and compressed complex spectrograms.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from dataloading import CLIP_SAMPLES, SAMPLE_RATE
from learn_audio import TwoStepModel, write_audio


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[TwoStepModel, dict]:
    """Load a Lightning checkpoint on CPU before moving its model to the device."""
    # Older checkpoints may store their dataset root as a pathlib object.
    with torch.serialization.safe_globals([type(Path())]):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = TwoStepModel(**checkpoint.get("hyper_parameters", {}))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    # Dataset configuration includes sample_rate and clip_samples, separate from model hparams.
    data_config = checkpoint.get("datamodule_hyper_parameters", {})
    return model, data_config


@torch.inference_mode()
def sample_flow(model: nn.Module, noise: torch.Tensor, K: int) -> torch.Tensor:
    """Push noise [B, 2, frequency, frames] from 0 to 1 in exactly K model calls.

    The output has the same shape as noise. One call to forward is one velocity
    network evaluation because forward already applies x + (t-s)*v(x,s,t).
    """
    if K < 1:
        raise ValueError("K must be a positive integer")
    x = noise
    for step in range(K):
        s = x.new_full((x.shape[0],), step / K)  # [B].
        t = x.new_full((x.shape[0],), (step + 1) / K)  # [B]; final endpoint is exactly 1.
        x = model(x, s, t)  # [B, 2, frequency, frames].
    return x


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        # CPU is the fallback; MPS can be requested explicitly if supported by the local STFT build.
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


@torch.inference_mode()
def generate_samples(
    model: TwoStepModel, output_dir: Path, num_samples: int, K: int,
    batch_size: int, clip_samples: int, sample_rate: int, seed: int,
    save_tensors: bool = False,
) -> None:
    """Write batches of generated audio, without loading or downloading ESC-50."""
    if min(num_samples, K, batch_size, clip_samples, sample_rate) < 1:
        raise ValueError("Sample count, K, batch size, clip length, and sample rate must be positive")
    # A zero waveform defines the same [2,F,T] shape as training, including STFT padding.
    template = model.spectrogram(torch.zeros(1, 1, clip_samples, device=model.device))
    spectral_shape = tuple(template.shape[1:])
    for start in range(0, num_samples, batch_size):
        count = min(batch_size, num_samples - start)
        # Independent per-sample CPU seeds keep the source reproducible across batch sizes.
        noise = torch.stack([
            torch.randn(spectral_shape, generator=torch.Generator().manual_seed(seed + index))
            for index in range(start, start + count)
        ]).to(model.device)  # [B, 2, frequency, frames], IID Gaussian in both channels.
        spectra = sample_flow(model, noise, K)
        waveforms = model.spectrogram.inverse(spectra, length=clip_samples).cpu()  # [B,1,L].
        if not torch.isfinite(waveforms).all() or not torch.isfinite(spectra).all():
            raise RuntimeError("Sampling produced nonfinite values")
        for offset, waveform in enumerate(waveforms[:, 0]):
            write_audio(output_dir / f"sample_{start + offset:06d}.wav", waveform, sample_rate)
        if save_tensors:
            torch.save({"spectrograms": spectra.cpu(), "waveforms": waveforms},
                       output_dir / f"batch_{start:06d}.pt")
        print(f"Generated {start + count}/{num_samples} samples ({K} evaluations per sample)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--K", "-K", "--steps", dest="K", type=int, required=True,
                        help="Function evaluations per sample; inference delta = 1/K")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inference"))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-rate", type=int, help="Override checkpoint sample rate")
    parser.add_argument("--clip-seconds", type=float, help="Override checkpoint clip duration")
    parser.add_argument("--save-tensors", action="store_true", help="Also save raw waveform/spectrogram batches")
    args = parser.parse_args(argv)
    if min(args.K, args.num_samples, args.batch_size) < 1:
        parser.error("K, num-samples, and batch-size must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    model, data_config = load_model(args.checkpoint, resolve_device(args.device))
    sample_rate = args.sample_rate if args.sample_rate is not None else data_config.get("sample_rate", SAMPLE_RATE)
    if sample_rate < 1:
        parser.error("Sample rate must be positive")
    if args.clip_seconds is not None:
        if not 0 < args.clip_seconds < float("inf"):
            parser.error("Clip duration must be finite and positive")
        clip_samples = round(args.clip_seconds * sample_rate)
    else:
        clip_samples = data_config.get("clip_samples", CLIP_SAMPLES)
    if clip_samples < 1:
        parser.error("Clip duration must contain at least one sample")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error("Output directory must be empty; select a new --output-dir")
    generate_samples(model, args.output_dir, args.num_samples, args.K, args.batch_size,
                     clip_samples, sample_rate, args.seed, args.save_tensors)
    metadata = dict(checkpoint=str(args.checkpoint.resolve()), K=args.K, delta=1 / args.K,
                    num_samples=args.num_samples, seed=args.seed, sample_rate=sample_rate,
                    clip_samples=clip_samples, n_fft=model.hparams.n_fft,
                    hop_length=model.hparams.hop_length, wav_peak_normalized=True)
    (args.output_dir / "sampling.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
