# Audio flow map matching

`audio_flow.ipynb` adapts the FMM experiment to unconditional ESC-50 waveform generation. `1109_Boffi_Hacker_Tanelus.ipynb` retains the original checkerboard experiment.

Install into the local environment:

```sh
uv venv
uv pip install -r pyproject.toml
```

Select `.venv/bin/python` as the notebook kernel and run the audio notebook in order. ESC-50 downloads automatically on first training (roughly 600 MB); an existing extracted dataset can be selected with `DATA_DIR`. The download remains in `data/` for reuse.

The configurable defaults are mono audio, 16 kHz, 1-second random training crops, batch size 8, and 2,000 training steps. Folds 1–4 train the model; fold 5 supplies held-out listening examples. Set `CLIP_SECONDS` to `5.0` for full recordings before executing the data definitions. The small Conv1d U-net injects separate `s` and `t` embeddings throughout its residual blocks. FMM uses a differentiable time JVP to avoid iterating over waveform coordinates.

Generated waveforms, spectrograms, audio playback, loss plots, and Lightning checkpoints are produced by the notebook. Float32 training is used for the derivative-based objective. Training speed and perceptual quality must be assessed on your hardware; the original checkerboard conclusions do not apply to this experiment.

`learn_audio.py` adapts the audio notebook to compressed complex spectrograms with a 2D U-net and standalone distributed training. Run on two CUDA GPUs with:

```sh
.venv/bin/python learn_audio.py --accelerator gpu --devices 2 --batch-size 8
```

Use `--devices auto` (the default) for all visible CUDA GPUs, or GPU IDs such as `--devices 0,2`. With no CUDA GPUs, the default runs on one CPU; `--accelerator mps --devices 1` selects Apple Silicon acceleration. The script uses [Lightning DDP](https://lightning.ai/docs/pytorch/stable/reference/accelerators/gpu_intermediate) for multiple devices and automatically shards the training dataset. Batch size and worker count are **per process**, so two GPUs at batch size 8 give a global batch of 16.

Arguments include `--data-dir`, `--sample-rate`, `--clip-seconds`, `--max-steps`, `--num-workers`, `--output-dir`, and `--resume /path/to/audio_flow.ckpt`. For example, run a short CPU check against an existing ESC-50 copy:

```sh
.venv/bin/python learn_audio.py --accelerator cpu --devices 1 --max-steps 2 --num-samples 0
```

The default output directory is `outputs/audio/`. The script saves a final checkpoint, CSV metrics, loss/time-pair plots, generated waveform/spectrogram plots, raw generated waveforms (`generated_audio.pt`) and compressed spectrograms (`generated_spectrograms.pt`), and peak-normalized generated/reference WAV files. Only global rank zero writes visualizations and audio; losses are averaged across ranks. Use `--num-samples 0` to skip generation. Waveforms are normalized to zero mean and unit population variance before spectral conversion; training uses float32.

Lightning can launch subprocesses directly, or the script can be launched with `torchrun --standalone --nproc_per_node=2 learn_audio.py --accelerator gpu --devices 2`. For multiple nodes, pass `--num-nodes` and configure the distributed launcher environment; dataset and output directories must be shared across nodes, since only global rank zero downloads ESC-50.

The script uses a centered, one-sided Hann STFT (default `--n-fft 512 --hop-length 128`) and represents each bin as `|X|**0.3 * exp(i * angle(X))`, with real and imaginary parts in separate channels: `[batch, 2, frequency, frames]`. This phase-preserving compression and inverse follow the convention in [FlowDec's feature extractors](https://github.com/facebookresearch/FlowDec/blob/main/flowdec/data/feature_extractors.py), using a unit scale factor. The exponent is fixed at 0.3. Gaussian source noise is sampled independently in both spectral channels, and the self-distillation objectives operate entirely in these spectral coordinates.

The Conv2d U-net conditions every residual block on both `s` and `t`, pads frequency/frame axes to multiples of eight, and restores their original sizes. For plots and listening, it recombines real/imaginary channels, raises magnitude to `1/0.3`, and applies matching iSTFT settings with the original clip length. Generated spectra need not be STFT-consistent; iSTFT performs overlap-add reconstruction. The notebook remains the waveform experiment. Old 1D U-net checkpoints are incompatible with the 2D architecture; start a new training run and use a new output directory. When resuming a spectral checkpoint, use the same FFT and hop settings as the original run.

Run spectral regression checks with:

```sh
.venv/bin/python -m unittest discover -s tests
```

`learn_audio.py` now trains with LSD (the default), ESD, or PSD via `--loss-type lsd|esd|psd`. The implementations in `losses.py` follow the residual equations specified there, with the common diagonal velocity-fitting term, and no teacher-model or EMA inputs. `evaluate_velocity(x,s,t)` returns the learned `v`; `forward(x,s,t)` remains `x + (t-s)*v`. Each component averages squared errors over examples and event coordinates. For training, `t` is uniform on `[0,1]` and `s` is conditionally uniform on `[max(0,t-delta),t]`; PSD additionally samples `u` uniformly between `s` and `t`. Loss functions accept caller-supplied times, including an optional explicit `u` for PSD.

Use `--stopgrad-type none` for full residual gradients, or `--stopgrad-type convex` for the [reference's stop-gradient convention](https://github.com/nmboffi/flow-maps/blob/main/py/common/losses.py) applied to the current model. For LSD, convex detaches the velocity target evaluated at the mapped state; for PSD, it detaches the two-step composition; for ESD, it detaches the diagonal velocity used as the spatial JVP direction. ESD also supports `--stopgrad-type full`, which detaches the entire advective term. The diagonal data-fitting term always retains gradients. The default is `none`; losses use the unweighted map residuals requested here, without learned loss weights or the reference's optional velocity-normalized PSD residual.

```sh
.venv/bin/python learn_audio.py --accelerator gpu --devices 2 --loss-type lsd --stopgrad-type convex
```

Checkpoints now use the name `audio_flow.ckpt`; loss and stop-gradient settings are saved as hyperparameters. Learning-rate reduction monitors epoch `train_loss`; early stopping monitors epoch `val_loss`.

Draw samples from a spectral checkpoint using exactly `K` flow-map evaluations per sample:

```sh
.venv/bin/python infer_audio.py \
  --checkpoint outputs/audio/audio_flow.ckpt \
  --K 4 --num-samples 16 --batch-size 8 \
  --output-dir outputs/inference/run_01 --save-tensors
```

The inference schedule is `0, 1/K, ..., 1`, independently of the training `delta`; `K=1` performs one direct jump. FFT/hop settings come from the model checkpoint, and sample rate and clip length come from its datamodule metadata (falling back to 16 kHz and 16,000 samples if absent). `--sample-rate` and `--clip-seconds` override those audio settings. `--device auto` uses CUDA if available and CPU otherwise; an explicit device such as `cuda:1` is also supported. No dataset is loaded or downloaded.

Each sample starts from IID Gaussian real/imaginary spectrogram channels, follows the learned flow map, and is reconstructed by inverse magnitude compression and iSTFT. The script writes peak-normalized listening WAVs and `sampling.json`. With `--save-tensors`, it additionally writes batches containing the raw waveforms `[B,1,L]` and compressed spectrograms `[B,2,F,T]`. `--seed` defaults to 42; each sample receives seed `seed + index`, so its source noise is independent of batch size. Choose an empty output directory to avoid overwriting previous samples.

LSD, ESD, and PSD all split each local training batch into disjoint subsets. `--diag-fraction` (default `0.75`) assigns the first `floor(diag_fraction * batch_size)` examples to diagonal velocity fitting and the remaining examples to the off-diagonal residual. The two component means are added without batch-size reweighting. PSD slices a supplied full-batch `u` alongside the off-diagonal examples; otherwise it samples `u` for that subset. Empty components are skipped, so fractions 0/1 and single-example batches remain finite. A single-example batch at the default fraction has no diagonal examples; use a larger batch when both terms are needed on each step.

Select U-net capacity with `--model-size tiny|small|medium|large` (default `tiny`). Presets retain the same depth, skip connections, two-channel spectrogram input/output, and `s`/`t` conditioning while increasing convolution and time-embedding widths:

| Size | Base channels | Time embedding width | Parameters |
| --- | ---: | ---: | ---: |
| tiny | 16 | 64 | 890,322 |
| small | 32 | 128 | 3,552,674 |
| medium | 64 | 256 | 14,193,474 |
| large | 128 | 512 | 56,739,458 |

```sh
.venv/bin/python learn_audio.py --model-size medium --accelerator gpu --devices 2
```

The model size is stored in checkpoint hyperparameters, so `infer_audio.py` reconstructs the selected architecture automatically. Checkpoints predating this option load as `tiny`. When resuming training, select the same `--model-size` as the checkpoint.

ESC-50 downloading, preprocessing, STFT transforms, `ESC50Dataset`, and `ESC50DataModule` live in `dataloading.py`. Training imports the shared data module, and inference uses the same spectrogram transform and audio defaults.

Use `--dataset commonvoice --data-dir /path/to/language` for an extracted CommonVoice language directory containing `clip_durations.tsv` and `clips/`. With no `--data-dir`, CommonVoice defaults to `data/common_voice/fr`; ESC-50 remains the default dataset and uses `data/ESC-50-master`. For the local Danish dataset directory:

```sh
.venv/bin/python learn_audio.py --dataset commonvoice --data-dir data/comon_voice/da
```

CommonVoice uses a clip-disjoint 90/10 training/validation split with a dedicated generator seeded by `--seed`. The split is stable across repeated setup calls, global RNG changes, and distributed ranks. Separate underlying datasets retain random training crops and deterministic validation crops/noise. Sample rate and clip length must be positive integers. Reference-audio reconstruction uses the model's spectrogram transform, including when validation data is wrapped in `Subset`. Pandas is included in the project dependencies for CommonVoice metadata loading.

Training now evaluates the selected self-distillation objective on validation batches and logs a batch-size-weighted epoch `val_loss`, synchronized across devices. Early stopping checks this validation metric after validation; `ReduceLROnPlateau` continues to monitor `train_loss`. Both steps share the same loss computation, including diagonal splitting and stop-gradient settings. Validation retains forward-mode AD for LSD/ESD derivatives while disabling reverse-mode gradient tracking. Existing patience values are preserved.
