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

## Frozen-teacher distillation prototype

`distill_teacher.py` trains a conditional two-time flow map using Lagrangian Map Distillation (LMD; Appendix B.1 of [How to build a consistency model](https://arxiv.org/html/2505.18825v2)). It imports the existing U-net, size presets, training/validation hooks, LR scheduling, and loader methods from this framework. Teacher-related imports come from an existing checkout of `mariosgly/flow-bitrate`, branch `cylindrical-flow` (reference inspected at `ee80a95eb31d7dfdc8e0a3ed8e6363a03ea635b9`). No teacher code or weights are downloaded during training.

Teacher inputs may be full Lightning checkpoints or EMA-only exports with `state_dict` and `model_kwargs` (such as `cyfm-disk-loss-small-ema.pt`). For an EMA export, also supply `--teacher-config /path/to/teacher-hparams.json`: a JSON object containing the original Postfilter constructor arguments `config`, `geometry`, `seed`, and, if recorded, `provenance`. These are the original checkpoint's `hyper_parameters`, not just its nested `config`. They preserve the codec, codebook count, dataset, and noise calibration settings absent from the export. Network width and time embedding size come from the export; its EMA weights are used directly in evaluation mode. `--teacher-model-dir` still relocates codec assets. A filename alone does not establish the missing preprocessing or prior configuration.

For the agreed assumption that `cyfm-disk-loss-small-ema.pt` was trained with upstream `jamendo_matched.slurm small-disk-loss`, use `--teacher-preset small-disk-loss` instead of `--teacher-config`. This reads the upstream `configs/jamendo.json` and applies the cylindrical CyFM, disk phase loss, original FlowDec noise, and seed-zero recipe. The exported EMA weights are installed directly as the frozen evaluation network. Codec assets and the manifest still need local paths:

```sh
python distill_teacher.py \
  --teacher-repo /path/to/flow-bitrate \
  --teacher-checkpoint cyfm-disk-loss-small-ema.pt \
  --teacher-preset small-disk-loss \
  --teacher-model-dir /path/to/models \
  --manifest /path/to/postfilter.csv \
  --smoke --wandb-mode disabled
```

Use Python 3.12 and a prepared teacher environment: install the teacher repository and run its setup for the pinned `external/FlowDec` source, NDAC assets, and any FlowDec/noise assets required by the checkpoint. This worktree uses Python 3.12 and permits NumPy 1.26/SciPy 1.12 to overlap the teacher's requirements. Install this framework's dependencies into that same environment with `uv pip install -r pyproject.toml`; keep the teacher's Torch/torchaudio versions paired. The local tests use Torch 2.7.1, NumPy 1.26.4, and SciPy 1.12.0.

```sh
python distill_teacher.py \
  --teacher-repo /path/to/flow-bitrate \
  --teacher-checkpoint /path/to/teacher/last.ckpt \
  --teacher-model-dir /path/to/teacher/models \
  --manifest /path/to/postfilter.csv \
  --model-size small --stopgrad-type convex \
  --teacher-steps 24 --teacher-solver midpoint \
  --batch-size 4 --devices 2 --output-dir outputs/distillation
```

`--teacher-model-dir` relocates the checkpoint's codec/FlowDec asset directory; omit it if its saved paths are valid. `--manifest` defaults to the teacher checkpoint's config; it uses the upstream manifest format (`path,split,group`, plus optional dataset metadata), and upstream `read_manifest` enforces recording/group split separation. Generic audio crops use upstream `AudioCrops`; Jamendo uses upstream `JamendoCrops`. Both load 48-kHz audio without this project's per-clip variance normalization. Default crops are two seconds, as required by non-Jamendo teacher checkpoints. `--dataset` optionally overrides the manifest's dataset filter; otherwise the checkpoint's filter is used.

The teacher is frozen and stays in evaluation mode even when the student trains. Geometry, backbone, prior noise, and EMA behavior come from the teacher checkpoint. Preprocessing, NDAC conditioning, complex STFT scaling/padding, and waveform inversion reuse `Postfilter`/`FlowCodec`. Both Cartesian and cylindrical teachers feed a Cartesian student: real/imaginary state and condition channels enter the existing U-net, and it predicts two real/imaginary velocity channels. Cylindrical radial/angular velocities are converted using `z_dot = exp(i*phase)*(r_dot + i*r*phase_dot)`. The Cartesian representation is singular at exactly zero magnitude; the prototype uses `angle(0)=0` there. Consequently, exact reproduction of a cylindrical solver's retained phase at zero magnitude requires further geometric treatment before making equivalence claims.

Each batch draws `s <= t`, samples the teacher's conditional initial state, and integrates the frozen teacher to `s`. Midpoint rollouts preserve the upstream midpoint amplitude clamp and completed-step amplitude/phase projection. `--teacher-steps` is the number of integration steps, not NFE: midpoint uses twice as many teacher evaluations, followed by a teacher evaluation at the student's mapped state. Increase this setting to check convergence of teacher-state sampling.

The LMD residual is `partial_t X_student(x_s,s,t;c) - b_teacher(X_student(x_s,s,t;c),t;c)`. `convex` detaches the teacher target at the mapped state (Eq. 27); `none` differentiates through the frozen teacher with respect to its input (Eq. 26), without updating teacher weights. `--diag-weight` optionally adds velocity matching on the diagonal; its default is zero. This mode does not use the self-distillation target or noisy interpolant derivative from `losses.py`.

Training logs `train_loss`; `--val-every` defaults to 100 training batches across epoch boundaries. Validation fixes time/noise draws and logs `val_loss` without perturbing training RNG state. As in the existing framework, LR decay monitors training loss and early stopping monitors validation loss. Training supports Lightning DDP and `--resume`. `distilled_flow.ckpt` stores student weights and configuration; frozen teacher weights are omitted and reloaded from the original source checkpoint when restoring. Keep the original teacher and its codec assets available. These conditional checkpoints are separate from the unconditional checkpoints consumed by `infer_audio.py`.

```python
import torch
from distill_teacher import TeacherDistillation

model = TeacherDistillation.load_from_checkpoint("outputs/distillation/distilled_flow.ckpt")
model = model.eval().cuda()
# audio: [B,1,L] at 48 kHz. It is encoded by frozen NDAC to form the condition.
with torch.no_grad():
    restored_audio = model.sample(audio, K=4, seed=42)
```

`sample` uses exactly `K` student evaluations after codec conditioning and sampling the teacher's prior; it does not integrate the teacher backbone. For a waveform already decoded from the codec, use `model.enhance(coarse, K=4)` to skip re-encoding it through NDAC. Teacher-side crop/noise, geometry conversion, LMD gradients, freezing, validation, and student-only checkpoint handling are tested with lightweight teacher doubles. A real pretrained checkpoint and codec assets are still needed for end-to-end teacher validation and quality evaluation.

## Jamendo teacher-distillation data

Jamendo checkpoints (`config["dataset"] == "jamendo"`) automatically select the Jamendo loader. It can also be selected explicitly:

```sh
python distill_teacher.py \
  --teacher-repo /path/to/flow-bitrate \
  --teacher-checkpoint /path/to/jamendo/last.ckpt \
  --teacher-model-dir /path/to/models \
  --manifest /path/to/postfilter.csv --dataset jamendo \
  --clip-seconds 2 --validation-seconds 10 --validation-batch-size 1 \
  --batch-size 4 --devices 2 --output-dir outputs/jamendo-distillation
```

Use the teacher repository's audited CSV manifest, rather than MTG-Jamendo's raw metadata TSV. The relevant fields are `path,split,group,dataset,source_id,sample_rate,frames`, with optional `start_seconds`. Jamendo rows have `dataset=jamendo`, `split=train|val|test`, an artist-based `group`, and a stable track `source_id`. The upstream `read_manifest` resolves relative audio paths against the CSV directory and preserves its group-disjoint splits.

Append `--smoke` to a distillation command for a short end-to-end check: three optimizer updates, up to two validation batches, and a saved student checkpoint reload. It checks finite, nonzero student gradients, frozen teacher gradients, changed student weights, and finite validation loss. The selected model size, batch size, clip duration, teacher rollout settings, and devices are preserved, so the check exercises the intended training configuration on CPU or GPU. Smoke runs start from fresh student weights (`--resume` is unsupported).

Smoke outputs go under `<output-dir>/smoke/`, including `distilled_flow.ckpt` and a `smoke_success.json` report after all checks pass. The command prints `SMOKE PASSED` on success. Add `--wandb-mode disabled` for a local check without W&B; otherwise the configured validation audio logging also runs. Manifest-wide file existence checks are skipped in smoke mode; sampled audio files are still read normally.

The upstream `JamendoCrops` supplies one random crop per training track per epoch. The sampler passes `(track_index, epoch)` to workers, so crops change reproducibly across epochs even with persistent workers. `--samples-per-epoch` applies only to generic datasets. Validation uses fixed excerpts, filters tracks shorter than the requested excerpt, and honors `--validation-per-domain`. Its duration defaults to the teacher config's `evaluation_seconds` (or 10 seconds); its batch size defaults to 1 to accommodate longer excerpts. `--validation-seconds` and `--validation-batch-size` override those defaults.

Batches contain raw mono audio `[B,1,L]` plus per-track noise seeds `[B]`. Training seeds come from the upstream crop loader; validation seeds are derived from `source_id` and the run seed. These seeds are passed into teacher rollout sampling. The pipeline retains the teacher's codec preprocessing and 48-kHz waveform scale.

Distributed sampling shards track indices and transports epoch keys to every worker. It uses standard PyTorch `DistributedSampler` padding: when a track count is not divisible by the world size, a few tracks are repeated instead of the upstream trainer's empty-slot/masked-loss scheme. No negative-index/empty audio slots enter the distillation loss.

The optional integration tests exercise the actual upstream manifest/crop definitions on generated WAV fixtures, without loading codec weights:

```sh
FLOW_BITRATE_REPO=/path/to/flow-bitrate python -m unittest discover -s tests
```

## Export 10-second Jamendo comparisons

`evaluate_distillation.py` writes fixed 10-second original excerpts and paired teacher/student reconstructions, plus `reconstructions.csv` with exactly `id,original_wav,teacher_wav,student_wav`. IDs are manifest `source_id` values; paths are absolute. Original paths refer to the saved excerpt rather than the full source track. Files are mono 48-kHz float WAVs without peak normalization.

```sh
python evaluate_distillation.py \
  --checkpoint /path/to/distilled_flow.ckpt \
  --manifest /scratch/mg8253/shared/codecs/postfilter.csv \
  --split test --K 4 --teacher-steps 24 --teacher-solver midpoint \
  --batch-size 1 --num-workers 4 \
  --output-dir /scratch/at4219/evaluation/small-teacher
```

The teacher and codec are reconstructed from the student's saved settings. Relocate assets with `--teacher-repo`, `--teacher-checkpoint`, and `--teacher-model-dir` if necessary; `--teacher-config` and `--teacher-preset` overrides are also available. Run separately for each trained student. Teacher solver/steps default to the checkpoint settings; `K` defaults to 4. Both reconstructions share one condition and identical initial noise. Midpoint costs two teacher evaluations per step.

Choose `--split train|val|test|all` (default `test`). Every eligible track is evaluated without a per-domain cap. Upstream crop selection uses `start_seconds` if present, otherwise a centered excerpt. Tracks with less than ten seconds available are excluded. Training-split evaluation also uses fixed excerpts. Seeds depend on track ID and `--seed`; changing batch size does not change assigned seeds. `evaluation.json` records sampling settings and the track count. Numeric filenames keep arbitrary IDs out of filesystem paths. Rerun the same command and output directory to resume: complete original/teacher/student WAV triplets are reused, and missing or malformed excerpts are regenerated. Only unfinished examples are sent through the models, even within mixed batches. Files are written through temporary paths, and the CSV is rebuilt atomically from all completed triplets, so it can recover even if the previous job died before writing its CSV. Keep the same manifest and ordering because filenames use dataset indices; batch size and worker count may change. Sampling settings are recorded before inference and checked on subsequent runs; use a separate output directory when changing models, seeds, splits, or evaluation budgets. Existing completed excerpts still pass through the audio loader during the resume scan.

## Validation audio comparisons in W&B

For the cluster's Apptainer setup, [slurm/distill_teachers.slurm](slurm/distill_teachers.slurm) submits independent small- and large-teacher runs as a two-element job array. Each requests one GPU, 16 CPUs, 48 GB RAM, and 24 hours. The array runs one teacher at a time by default, using only one GPU across both runs. Export `CUDA_IMAGE` on the host, then submit or resubmit with the same command:

```sh
sbatch slurm/distill_teachers.slurm
# Resume only one teacher (0 = small, 1 = large):
sbatch --array=0 slurm/distill_teachers.slurm
```

The script activates `flow-bitrate` through `~/.bashrc` inside the read-only `~/scratch/l2md_project.ext3` overlay. Deploy the current project code into the overlay before submission. Defaults are batch size four, medium student, 24 midpoint teacher steps, and W&B project `l2md`. `STUDENT_MODEL_SIZE` changes the student size for both jobs. `DISTILL_OVERLAY`, `DISTILL_CONDA_ENV`, `TEACHER_REPO`, `TEACHER_MODEL_DIR`, `TEACHER_CHECKPOINT_ROOT`, `DISTILL_MANIFEST`, and `DISTILL_OUTPUT_ROOT` override the corresponding paths/environment.

Runs save under stable directories `/scratch/at4219/distillation/<teacher-size>-<student-size>/`. Each submission automatically resumes whichever is newer: `checkpoints/last.ckpt` or `distilled_flow.ckpt`. A per-run lock prevents concurrent submissions from writing the same directory. Keep the same output root and student size when resubmitting. To start a separate experiment, choose a different `DISTILL_OUTPUT_ROOT`. To adopt an older job's output, move its directory to the corresponding stable path before submitting.

Each allocation stops at 25,000 total updates or a fresh 23-hour-30-minute training budget, leaving time for final saving before the 24-hour limit. Resumption restores weights, optimizer, scheduler, and training progress; it does not add another 25,000 updates to the target. The allocation timer intentionally resets on resume. `checkpoints/last.ckpt` is refreshed every 1,000 training steps; graceful completion also saves `distilled_flow.ckpt`. An abrupt termination can lose work since the last periodic checkpoint. Lightning may restart data iteration within an interrupted epoch; resumption does not promise exact crop-order replay. Completed runs already at the step target do not train further unless `--max-steps` is increased.

Additional script arguments are forwarded to the training CLI. Each allocation creates a new W&B logging session with a job-specific name. Array elements use identical student settings but different frozen teachers; they do not train one student against both teachers.

Teacher distillation now enables W&B logging alongside the local CSV logs. During the first validation pass of each training epoch, global rank zero logs up to two paired listening examples to the `validation/audio` table. Subsequent validation passes in the same epoch and sanity checks do not regenerate media. Epochs with no validation pass do not log audio.

```sh
python distill_teacher.py \
  --teacher-repo /path/to/flow-bitrate --teacher-checkpoint /path/to/teacher.ckpt \
  --manifest /path/to/postfilter.csv --dataset jamendo \
  --wandb-project flow-map-distillation --wandb-run-name jamendo-student \
  --validation-audio-samples 2 --validation-student-nfe 4
```

Authenticate W&B in the training environment for online logging. `--wandb-mode offline` writes a local offline run; `--wandb-mode disabled` keeps only CSV logging. Set `--validation-audio-samples 0` to disable audio while keeping W&B metrics.

Student and teacher outputs use one codec preprocessing pass and exactly the same sampled initial state per clip. The table includes epoch, sample index, noise seed, both evaluation budgets, and student/teacher audio players at 48 kHz. A shared peak gain is applied to each pair for playback, preserving their relative amplitude. Student inference defaults to four evaluations. The teacher uses `--teacher-steps` and `--teacher-solver`; override the comparison step count with `--validation-teacher-steps`. A midpoint step counts as two teacher evaluations. Audio generation is additional validation work and is capped by the configured sample count.

Audio callback tests use local media only. To additionally exercise the real W&B offline service, run:

```sh
RUN_WANDB_OFFLINE_TEST=1 python -m unittest discover -s tests -p test_validation_audio.py
```

The regular suite skips that service test; sample matching, media generation, epoch limits, and rank-zero behavior remain covered without starting a W&B run. Table logging uses Lightning's [WandbLogger media API](https://lightning.ai/docs/pytorch/stable/extensions/generated/lightning.pytorch.loggers.WandbLogger.html).
