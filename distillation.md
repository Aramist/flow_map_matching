# Teacher flow-map distillation

This document describes [distill_teacher.py](distill_teacher.py). This script is an extension of my class presentation (1109_Boffi_Hacker_Tanelus) which has been made to train larger models on audio and ultimately through distillation of a teacher flow field.

 The program trains a conditional, two-time student flow map against a frozen teacher velocity field from the `main` branch of `cylindrical-audio-postfilter`. Although the teacher learns from a disk-based loss, the student operates in Cartesian complex-spectrogram coordinates as in the _How to build a consistency model_ paper.

Teacher repo: https://github.com/mariosgly/cylindrical-audio-postfilter

# Usage

To replicate conda environment:
```bash
conda create -f environment.yml
```

To distill student flow maps from large and small teacher checkpoints:
```bash
sbatch slurm/distill_teachers.sh
```

To evaluate the student's postfiltering on the test set:
```bash
conda activate flow-bitrate
# Evaluates at 2NFE for the student and 6NFE for the teacher (for comparison)
python evaluate_distillation.py \
    --checkpoint /path/to/student/lightning_checkpoint.ckpt \
    --output-dir ~/scratch/evaluation/student_output \
    --split test \
    --batch-size 4 \
    --num-workers 12 \
    --K 2 \
    --teacher-steps 3
```

# The weeds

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

STFT Amplitude compression is based on the procedure used in [FlowDec](https://arxiv.org/abs/2503.01485), in which STFT amplitudes are compressed by a power of 0.3 and rescaled such that the vast majority of their values lie in [0, 1] across the training dataset.

## Student and training objective

`ConditionalFlowMap` wraps the  `TwoStepUNet2D` from [learn_audio.py](learn_audio.py). The UNet comes in several sizes (tiny - large) which vary the channel count and time embedding dimension.

The student model's public methods reference the velocity field (directly learned by model) and two-time flow map (re-parametrized velocity field) referenced in the consistency model paper.

```text
evaluate_velocity(x, s, t, condition) = v(x, s, t; condition)
forward(x, s, t, condition) = x + (t - s) * v(x, s, t; condition)
```

Both return tensors of shape `[B,2,F,T]`. `forward(x,s,s,condition) = x` by construction.

For every training batch, `training_step` calls `TeacherDistillation._compute_loss`:

1. `FrozenTeacher.prepare(audio)` obtains the coarse reconstructed audio from the NDAC codec.
2. `sample_s_t(B, delta=1.0)` draws two independent uniform times such that `0 ≤ s ≤ t ≤ 1`. Each has shape `[B]`.
3. Take per-track seeds from the Jamendo batch, or draw random seeds for generic batches.
4. `FrozenTeacher.states_at` integrates the teacher to `s` from time 0, producing detached Cartesian state `x_s` of shape `[B,2,F,T]`.
5. `lmd_loss` evaluates the student map and its partial derivative then uses these to compute the lagrangian distillation loss. 

Inside `lmd_loss`, we use `torch.func.jvp` rather than `torch.autograd.grad` to differentiate w.r.t the endpoint `t`, holding `x_s`, `s`, and the condition fixed.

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


## Sampling paths

| Method | Flow |
|---|---|
| `sample(audio, K, seed)` | Original waveform → full codec preparation → prior → student → waveform. |
| `enhance(coarse, K, seed)` | Already decoded coarse waveform → codec preprocessing → prior → student → waveform; skips codec encoding/coarse decoding. |
| `comparison_samples(audio, seeds, K, teacher_steps)` | Clone a common initial state then integrate student and teacher separately to time 1.0. Returns two `[B,1,L]` audio waveforms. |

`sample_flow` from [infer_audio.py](infer_audio.py) composes maps over `K` equal intervals from zero to one. Each interval calls student `forward` once, so `K` is exactly the student network evaluation count. Student sampling uses the teacher's codec and prior infrastructure but does not evaluate the teacher velocity network, except when explicitly generating teacher comparisons.
