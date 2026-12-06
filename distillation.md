# Teacher flow-map distillation

This document describes [distill_teacher.py](distill_teacher.py). The program trains a conditional, two-time student flow map against a frozen teacher velocity field from the `cylindrical-flow` branch of `flow-bitrate`. Real audio supplies the codec condition; teacher rollouts supply intermediate training states. The student operates in Cartesian complex-spectrogram coordinates even when the teacher uses cylindrical coordinates.

## Shape notation

`B` is the local batch size on one process, `L` the waveform length in samples, `F` the number of frequency bins, and `T` the padded spectrogram frame count. Training and validation may have different `B`, `L`, and `T`.

| Value | Shape / representation |
|---|---|
| Audio or coarse codec waveform | Real `[B,1,L]`, mono at 48 kHz |
| Codec condition `condition` | Complex `[B,1,F,T]`, amplitude-compressed STFT |
| Packed condition | Real `[B,2,F,T]`, real channel then imaginary channel |
| Student state, velocity, or mapped state | Real `[B,2,F,T]`, Cartesian real/imaginary channels |
| Student U-net input | Real `[B,4,F,T]`: state followed by packed condition |
| Native teacher state | Real `[B,2,F,T]`: real/imaginary or amplitude/phase |
| Cylindrical teacher network input | Real `[B,6,F,T]`: amplitude/cosine/sine for state and condition |
| Times `s`, `t` | Real `[B]`, broadcast as `[B,1,1,1]` for state updates |
| Collated Jamendo noise seeds | Integer tensor `[B]`; converted to a Python list for sampling |
| Loss | Scalar, averaged over examples, channels, frequency, and frames |
| Decode metadata `info` | Tuple `(scale, frames, length)` holding waveform gain, unpadded STFT frame count, and original sample count |

`F`, STFT scaling, magnitude compression, and inversion come from the teacher's codec feature extractor. This path uses the upstream compressed complex STFT rather than the standalone training script's spectrogram transform. Raw clips are not standardized to unit variance by this dataloader.

## Entry point and control flow

```mermaid
flowchart TD
    A[main: parse arguments and seed RNGs] --> B[TeacherDistillation construction]
    B --> C[load_teacher: frozen Postfilter and codec]
    B --> D[ConditionalFlowMap: trainable student]
    C --> E[Resolve manifest and dataset defaults]
    E --> F[TeacherAudioDataModule]
    F --> G[Configure devices, DDP, loggers, callbacks]
    G --> H[Trainer.fit]
    H --> I[setup and dataloaders]
    I --> J[training_step: _compute_loss]
    J --> K[Backward, gradient clipping, optimizer update]
    K --> J
    K --> V[Scheduled validation_step and audio callbacks]
    V --> J
    H --> S[Save distilled_flow.ckpt]
    S --> Q[If smoke: reload student and write success report]
```

`main(argv)` performs the following setup:

1. Parse teacher, data, student, training, logging, and device options. Apply smoke overrides if requested, then call `L.seed_everything`.
2. Construct `TeacherDistillation`, which loads the teacher and creates the student. Resolve dataset, manifest, and validation duration from the teacher config unless overridden.
3. Construct `TeacherAudioDataModule`. Lightning later calls its `setup` and loader methods during `fit`.
4. Select CPU or CUDA automatically unless specified. Use `DDPStrategy(find_unused_parameters=False)` when the device count times node count exceeds one.
5. Attach CSV logging, `TrainingLossPlot`, and early stopping. Optionally attach W&B and paired validation audio logging.
6. Run `Trainer.fit`, optionally restoring a student training checkpoint through `--resume`, then save `distilled_flow.ckpt`. Smoke mode additionally calls `finish_smoke`.

The Trainer uses float32 precision, gradient clipping at 1.0, no sanity-validation batches, and `inference_mode=False` to preserve forward-mode automatic differentiation. Validation runs every `--val-every` training batches, including across epoch boundaries.

## Teacher loading and coordinate adapter

`teacher_imports(repo)` adds the external checkout to Python's import path. Imports are lazy; the program does not download the teacher repository or its assets.

`load_teacher(...)` supports two checkpoint formats:

| Format | Construction |
|---|---|
| Full Lightning checkpoint | Read saved hyperparameters and call upstream `Postfilter.load_from_checkpoint`. |
| EMA-only export | Obtain constructor settings from `--teacher-config` or `--teacher-preset small-disk-loss`; construct `Postfilter`, then strictly load the exported `state_dict` into its network. Width and time embedding size come from `model_kwargs`. |

`--teacher-model-dir` overrides the codec asset directory in either path. The `small-disk-loss` and `large-disk-loss` presets read upstream `configs/jamendo.json` and apply the corresponding cylindrical disk-loss recipe: six-codebook Jamendo setup, original noise prior, and seed 0. The large recipe uses capacity matching (width 160 and time embedding 910); export metadata ultimately determines the network widths. For exports, EMA is disabled as a separate network because the exported EMA weights are loaded directly into the active network.

`FrozenTeacher` freezes all teacher parameters and overrides `train` to keep the entire teacher in evaluation mode. Full checkpoints with EMA therefore continue to use their EMA network during student training.

| Method / helper | Role |
|---|---|
| `pack_complex` / `unpack_complex` | Convert between complex `[B,1,F,T]` and Cartesian real `[B,2,F,T]`. |
| `prepare(audio)` | Run upstream codec encoding/coarse decoding and preprocessing; retain complex condition and decode metadata. Original-audio target features returned upstream are discarded. |
| `initial_state(condition, seeds)` | Sample the teacher's conditional prior in native coordinates. Jamendo uses upstream `matched_start`; generic audio uses seeded `start` calls per example. |
| `states_at(condition, s, seeds, steps, solver)` | Sample an initial state, then call `integrate` to obtain teacher-marginal states at each example's time `s`. |
| `integrate(state, condition, s, steps, solver)` | Integrate from zero to `s` with Euler or midpoint updates in native teacher coordinates, returning Cartesian states. |
| `project(state)` | Clamp cylindrical amplitudes to nonnegative values and wrap phase after each completed integration step. Cartesian states pass through. |
| `cartesian(state)` | Convert native amplitude/phase to real/imaginary channels; Cartesian states pass through. |
| `velocity(state, condition, t)` | Evaluate the teacher at Cartesian states, adapting its inputs and output to/from native coordinates. |
| `decode(state, info)` | Unpack complex channels, remove frame padding, invert compressed STFT, and restore waveform gain: `[B,2,F,T] → [B,1,L]`. |

For cylindrical velocity, the adapter applies the pushforward

```text
z_dot = exp(i * phase) * (amplitude_dot + i * amplitude * phase_dot).
```

At zero amplitude, the radial component is clamped nonnegative. Midpoint integration clamps midpoint amplitudes but wraps phase only after the completed step, matching the upstream solver. Each midpoint step costs two teacher network evaluations; each Euler step costs one.

Teacher preparation, initial-state sampling, and rollouts run without reverse-mode gradients. `velocity` intentionally remains differentiable with respect to its input state for the unstopped LMD objective; teacher parameters remain frozen.

## Data pipeline

`TeacherAudioDataModule.setup` reads the manifest through upstream `read_manifest`, then selects a crop implementation:

| Component | Role and output |
|---|---|
| Upstream `JamendoCrops` | One random training crop per track per epoch; fixed validation excerpts. Reads audio, mixes to mono, and resamples to 48 kHz. |
| `JamendoWaveformBatch` | Preserve training noise seeds and derive stable validation seeds from track identity. Individual item: waveform `[1,L]` plus scalar integer seed. |
| `EpochTrackSampler` | Extend `DistributedSampler` to yield `(track_index, epoch)`, including to persistent workers. Shard tracks across ranks and shuffle training tracks. |
| `_jamendo_dataloader(training)` | Build loaders with that sampler. Default validation batch size is 1; training uses `--batch-size`. |
| Upstream `AudioCrops` | Generic-dataset fallback, using `--samples-per-epoch` for training. |
| `WaveformBatch` | Wrap a generic waveform as a one-element tuple; collated batch is `([B,1,L],)`. |
| Shared `CommonVoiceDataModule` loader methods | Supply generic train/validation loader construction; generic training also receives rank-specific crop/worker seeds. |

Jamendo batches are `(audio, seeds)` with shapes `([B,1,L], [B])`. Track sharding uses standard distributed-sampler padding, so a few tracks may repeat when the track count is not divisible by the world size. `--samples-per-epoch` does not change Jamendo's track-based epoch length.

## Student and training objective

`ConditionalFlowMap` wraps the existing `TwoStepUNet2D` from [learn_audio.py](learn_audio.py). `MODEL_SIZES` selects the channel width and time embedding size for `tiny`, `small`, `medium`, or `large`. State and condition are concatenated into four channels; the U-net emits two velocity channels. It uses separate embeddings of `s` and `t`, residual blocks with time-conditioned scale/shift, and three downsampling/upsampling stages. Spatial padding and final cropping preserve the input frequency/frame shape.

The public student methods have distinct meanings:

```text
evaluate_velocity(x, s, t, condition) = v(x, s, t; condition)
forward(x, s, t, condition) = x + (t - s) * v(x, s, t; condition)
```

Both return `[B,2,F,T]`. The condition is fixed during a map evaluation, and `forward(x,s,s,condition) = x` by construction. `TeacherDistillation.forward` delegates to the student's `forward`.

For every training batch, the shared `training_step` calls `TeacherDistillation._compute_loss`:

1. `FrozenTeacher.prepare(audio)` obtains the codec condition.
2. `sample_s_t(B, delta=1.0)` draws two independent uniform times and sorts them, giving `0 ≤ s ≤ t ≤ 1`. Each has shape `[B]`.
3. Take per-track seeds from the Jamendo batch, or draw random seeds for generic batches.
4. `FrozenTeacher.states_at` rolls the teacher to `s`, producing detached Cartesian state `x_s` of shape `[B,2,F,T]`.
5. `lmd_loss` evaluates the student map and its derivative, then returns a scalar objective.

Inside `lmd_loss`, `torch.func.jvp` differentiates only the endpoint `t`, holding `x_s`, `s`, and the condition fixed. Its all-ones tangent yields the per-example endpoint derivative:

```text
mapped = X_student(x_s, s, t; condition)          [B,2,F,T]
derivative = d(mapped)/dt                        [B,2,F,T]
target = b_teacher(mapped, t; condition)         [B,2,F,T]
loss = mean((derivative - target)^2)             scalar
```

| Configuration | Gradient behavior |
|---|---|
| `--stopgrad-type convex` (default) | Detach the mapped state for teacher evaluation and stop gradients through the target. |
| `--stopgrad-type none` | Retain gradients through the teacher velocity's dependence on the mapped state during training. Teacher weights remain frozen. |
| `--diag-weight > 0` | Add a weighted MSE between `student.evaluate_velocity(x_s,s,s,condition)` and detached teacher velocity at `(x_s,s)`. Both are `[B,2,F,T]`. Default weight is zero. |

This is teacher-based Lagrangian Map Distillation (LMD), not the LSD/ESD/PSD self-distillation objectives in [losses.py](losses.py).

## Validation, optimization, and logging

`training_step` and `configure_optimizers` are borrowed directly from `TwoStepModel`. Training logs batch-weighted epoch `train_loss`, synchronized across ranks. The optimizer is Adam. `ReduceLROnPlateau` monitors **training loss**, multiplies LR by 0.1, and currently has patience 50 epochs. Early stopping monitors **validation loss**, with patience 100 validation checks and `check_on_train_epoch_end=False`.

`TeacherDistillation.validation_step` temporarily forks RNG state and seeds it from the run seed plus batch index, then delegates to `TwoStepModel.validation_step`. That shared hook computes the same loss under `no_grad` while keeping forward-mode AD available, and logs batch-weighted, distributed `val_loss`. The RNG fork avoids changing subsequent training random draws. Early stopping monitors **validation loss** with patience 100 validation checks in this script.

`TrainingLossPlot` records training losses and writes the shared plot at fit completion. CSV logging is always enabled. With W&B enabled, `ValidationAudioLogger` runs through Lightning's validation callbacks:

1. `on_validation_epoch_start` enables collection only on global rank zero, skips sanity checks, and allows only the first validation pass in each training epoch.
2. `on_validation_batch_end` takes a capped number of examples and calls `comparison_samples`. The teacher and student share one preprocessing pass and identical initial noise states.
3. `on_validation_epoch_end` logs the `validation/audio` table with paired waveform players, seeds, epoch, and evaluation budgets.

Decoded waveforms are `[B,1,L]`; each W&B player receives a CPU NumPy vector `[L]` at 48 kHz. Each pair receives a shared gain to keep peaks within playback range while preserving relative amplitude. Audio generation adds work beyond the validation loss computation.

## Sampling paths

| Method | Flow |
|---|---|
| `_student_state(condition, native_state, K)` | Convert the supplied prior state to Cartesian and call shared `sample_flow` with a fixed packed condition. |
| `_sample_condition(condition, info, K, seed)` | Generate per-example seeds `seed+i`, sample the teacher prior, run the student, and decode. |
| `sample(audio, K, seed)` | Original waveform → full codec preparation → prior → student → waveform. |
| `enhance(coarse, K, seed)` | Already decoded coarse waveform → codec preprocessing → prior → student → waveform; skips codec encoding/coarse decoding. |
| `comparison_samples(audio, seeds, K, teacher_steps)` | Prepare once, clone a common native initial state, run student and teacher separately to time 1, and decode both. Returns two `[B,1,L]` tensors. |

`sample_flow` from [infer_audio.py](infer_audio.py) composes maps over `K` equal intervals from zero to one. Each interval calls student `forward` once, so `K` is exactly the student network evaluation count. Student sampling uses the teacher's codec and prior infrastructure but does not evaluate the teacher velocity network, except when explicitly generating teacher comparisons.

## Checkpoints and smoke mode

`on_save_checkpoint` removes `teacher.*` tensors from the saved state dictionary. `on_load_checkpoint` reinserts the already reconstructed teacher's tensors before state loading. Student checkpoints therefore depend on the original teacher checkpoint, teacher code, configuration/preset, and codec assets remaining available. `--resume` restores the Lightning training state; final saving writes `<output-dir>/distilled_flow.ckpt`. `ModelCheckpoint` also saves a resumable `checkpoints/last.ckpt` every `--checkpoint-every` training steps (default 1,000). `--max-time DD:HH:MM:SS` supplies a per-allocation graceful training time budget, using `AllocationTimer` to reset elapsed time on checkpoint restoration, used by the cluster launcher to leave time before Slurm terminates the allocation.

`--smoke` starts from fresh student weights and changes the run to three optimizer updates with validation after the third batch. It caps validation at two batches, limits validation/audio examples, sets generic training samples to `3 * batch_size`, and writes under `<output-dir>/smoke/`. Model size, clip duration, batch size, teacher solver/steps, and selected devices are preserved. Manifest-wide file existence checks are skipped, but sampled files are read normally.

`SmokeCheck` records the initial first student parameter, checks finite/nonzero student gradients and absent teacher gradients before optimizer steps, counts updates and validation passes, and checks finite validation loss and a changed parameter at training end. `finish_smoke` synchronizes ranks, then on rank zero reloads the saved student, compares all student tensors, writes `smoke_success.json`, logs `smoke/passed`, and prints `SMOKE PASSED`.
