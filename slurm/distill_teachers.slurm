#!/bin/bash
#SBATCH --job-name=l2md-distill
#SBATCH --account=torch_pr_529_general
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err
#SBATCH --mail-type=BEGIN
#SBATCH --mail-user="at4219@nyu.edu"

# Submit from the host: sbatch slurm/distill_teachers.slurm
# Each teacher gets one GPU; array elements run sequentially by default.
set -euo pipefail

: "${CUDA_IMAGE:?Export CUDA_IMAGE to your Apptainer CUDA image before submitting}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export DISTILL_CONDA_ENV="${DISTILL_CONDA_ENV:-flow-bitrate}"

teacher_sizes=(small large)
teacher_size="${teacher_sizes[${SLURM_ARRAY_TASK_ID}]}"
overlay="${DISTILL_OVERLAY:-$HOME/scratch/l2md_project.ext3}"
teacher_repo="${TEACHER_REPO:-$HOME/scratch/flow-bitrate}"
model_dir="${TEACHER_MODEL_DIR:-$HOME/scratch/checkpoints}"
checkpoint_root="${TEACHER_CHECKPOINT_ROOT:-/scratch/mg8253/shared/codecs/models}"
manifest="${DISTILL_MANIFEST:-/scratch/mg8253/shared/codecs/postfilter.csv}"
output_root="${DISTILL_OUTPUT_ROOT:-/scratch/at4219/distillation}"
student_size="${STUDENT_MODEL_SIZE:-medium}"
# Keep this path stable across submissions to continue the same training run.
output_dir="$output_root/${teacher_size}-${student_size}"
mkdir -p "$output_dir"

# Prevent simultaneous submissions from writing the same run's checkpoints.
exec 9>"$output_dir/.training.lock"
flock -n 9 || { echo "Another job is using $output_dir" >&2; exit 1; }

# Graceful time limits save distilled_flow.ckpt; interrupted jobs may only have last.ckpt.
resume_checkpoint=""
for candidate in "$output_dir/checkpoints/last.ckpt" "$output_dir/distilled_flow.ckpt"; do
  if [[ -f "$candidate" && ( -z "$resume_checkpoint" || "$candidate" -nt "$resume_checkpoint" ) ]]; then
    resume_checkpoint="$candidate"
  fi
done
if [[ -n "$resume_checkpoint" ]]; then
  echo "Resuming from $resume_checkpoint"
  set -- --resume "$resume_checkpoint" "$@"
fi

echo "Teacher=$teacher_size output=$output_dir job=$SLURM_JOB_ID"
# One Slurm task drives the single GPU; no torchrun or nested process launcher.
srun --kill-on-bad-exit=1 --gpu-bind=none --gres-flags=allow-task-sharing \
  apptainer exec --fakeroot --nv --overlay "${overlay}:ro" \
  --bind /home:/home --bind /scratch:/scratch --bind /projects:/projects \
  "$CUDA_IMAGE" bash --noprofile --norc -c '
    set -eo pipefail
    source ~/.bashrc
    conda activate "$DISTILL_CONDA_ENV"
    set -u
    exec python /ext3/flow_map_matching/distill_teacher.py "$@"
  ' distill-worker \
  --accelerator gpu --devices 1 --num-nodes 1 \
  --num-workers 10 --batch-size 4 --model-size "$student_size" \
  --max-steps 25000 --max-time 00:23:30:00 \
  --val-every 1000 --checkpoint-every 1000 \
  --output-dir "$output_dir" --wandb-project l2md \
  --wandb-run-name "${teacher_size}-teacher-${student_size}-${SLURM_JOB_ID}" \
  --validation-teacher-steps 12 \
  --teacher-repo "$teacher_repo" \
  --teacher-checkpoint "$checkpoint_root/cyfm-disk-loss-${teacher_size}-ema.pt" \
  --teacher-preset "${teacher_size}-disk-loss" \
  --teacher-model-dir "$model_dir" --manifest "$manifest" \
  --teacher-steps 24 --teacher-solver midpoint \
  "$@"
