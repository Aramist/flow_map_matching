"""Save paired student/teacher reconstructions of fixed 10-second Jamendo excerpts."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
from pathlib import Path

import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from distill_teacher import TeacherDistillation, teacher_imports
from infer_audio import resolve_device


def evaluation_dataset(repo: str, manifest: str, split: str, seed: int) -> Dataset:
    """Reuse upstream deterministic crops, with no per-domain evaluation cap."""
    teacher_imports(repo)
    data = importlib.import_module("flow_bitrate.data")
    crops = importlib.import_module("flow_bitrate.train_postfilter")
    rows = data.read_manifest(manifest, dataset="jamendo")
    selected = [
        dict(row, split="val")
        for row in rows
        if split == "all" or row["split"] == split
    ]
    # Use the non-training crop path even when evaluating training tracks.
    # JamendoCrops filters short tracks and uses midpoint crops unless start_seconds is set.
    dataset = crops.JamendoCrops(
        selected, "val", seed, per_domain=len(selected), seconds=10.0
    )
    print(
        f"Selected {len(dataset)}/{len(selected)} tracks with a usable 10-second excerpt"
    )
    return dataset


def complete_wav(path: Path, frames: int) -> bool:
    """A killed write must not count as a completed excerpt."""
    try:
        info = sf.info(path)
        return (
            info.frames == frames and info.samplerate == 48_000 and info.channels == 1
        )
    except (OSError, RuntimeError):
        return False


@torch.no_grad()
def evaluate(
    model: TeacherDistillation,
    loader: DataLoader,
    output_dir: Path,
    K: int,
    teacher_steps: int,
    seed: int,
) -> Path:
    """Reuse complete WAV triplets and atomically rebuild the full CSV."""
    output_dir = output_dir.resolve()
    for name in ("original", "teacher", "student"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    upstream = importlib.import_module("flow_bitrate.data")
    csv_path = output_dir / "reconstructions.csv"
    temporary_csv = output_dir / "reconstructions.csv.tmp"
    count = reused = 0
    with temporary_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["id", "original_wav", "teacher_wav", "student_wav"]
        )
        writer.writeheader()
        for audio, identities in loader:
            # audio: [B,1,480000]; identities: B source_id strings.
            paths = [
                {
                    name: output_dir / name / f"{count + index:08d}.wav"
                    for name in ("original", "teacher", "student")
                }
                for index in range(len(identities))
            ]
            pending = [
                index
                for index, files in enumerate(paths)
                if not all(
                    complete_wav(path, audio.shape[-1]) for path in files.values()
                )
            ]
            reused += len(identities) - len(pending)
            if pending:
                batch = audio[pending].to(model.device)  # [pending_B,1,L].
                seeds = [
                    upstream.matched_seed("evaluation", identities[index], seed)
                    for index in pending
                ]
                student, teacher = model.comparison_samples(
                    batch, seeds, K, teacher_steps
                )
                if not all(
                    torch.isfinite(value).all() for value in (batch, student, teacher)
                ):
                    raise RuntimeError("Evaluation produced nonfinite audio")
                for offset, index in enumerate(pending):
                    # Replace only after closing the entire file; partial triplets are retried.
                    for name, value in (
                        ("original", batch),
                        ("teacher", teacher),
                        ("student", student),
                    ):
                        path = paths[index][name]
                        temporary = path.with_suffix(".wav.tmp")
                        sf.write(
                            temporary,
                            value[offset, 0].float().cpu().numpy(),
                            48_000,
                            subtype="FLOAT",
                            format="WAV",
                        )
                        temporary.replace(path)
            for identity, files in zip(identities, paths):
                writer.writerow(
                    dict(
                        id=identity,
                        **{name + "_wav": str(path) for name, path in files.items()},
                    )
                )
                count += 1
            handle.flush()
            print(
                f"Completed {count}/{len(loader.dataset)} excerpts ({reused} reused)",
                flush=True,
            )
    temporary_csv.replace(csv_path)
    return csv_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Student Lightning checkpoint"
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--split", choices=["train", "val", "test", "all"], default="test"
    )
    parser.add_argument("--K", type=int, default=4, help="Student network evaluations")
    parser.add_argument(
        "--teacher-steps",
        type=int,
        help="Defaults to the student checkpoint's teacher rollout budget",
    )
    parser.add_argument("--teacher-solver", choices=["euler", "midpoint"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    # Relocate assets saved in the training checkpoint without changing the student.
    for option in (
        "teacher-repo",
        "teacher-checkpoint",
        "teacher-model-dir",
        "teacher-config",
        "teacher-preset",
    ):
        parser.add_argument("--" + option)
    args = parser.parse_args(argv)
    overrides = {
        name: getattr(args, name)
        for name in (
            "teacher_repo",
            "teacher_checkpoint",
            "teacher_model_dir",
            "teacher_config",
            "teacher_preset",
            "teacher_solver",
        )
        if getattr(args, name) is not None
    }
    model = (
        TeacherDistillation.load_from_checkpoint(
            args.checkpoint,
            map_location="cpu",
            weights_only=False,
            **overrides,
        )
        .to(resolve_device(args.device))
        .eval()
    )
    dataset = evaluation_dataset(
        model.hparams.teacher_repo, args.manifest, args.split, args.seed
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    steps = (
        args.teacher_steps
        if args.teacher_steps is not None
        else model.hparams.teacher_steps
    )
    metadata = dict(
        checkpoint=str(args.checkpoint.resolve()),
        manifest=str(Path(args.manifest).resolve()),
        split=args.split,
        excerpt_seconds=10,
        sample_rate=48_000,
        seed=args.seed,
        student_nfe=args.K,
        teacher_steps=steps,
        teacher_solver=model.hparams.teacher_solver,
        teacher_nfe=steps * (2 if model.hparams.teacher_solver == "midpoint" else 1),
        tracks=len(dataset),
        selection="start_seconds if set, otherwise midpoint; skip short tracks",
        teacher_checkpoint=model.hparams.teacher_checkpoint,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_dir / "evaluation.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError(
            "Evaluation settings differ from the existing run; use a new output directory"
        )
    temporary_metadata = metadata_path.with_suffix(".json.tmp")
    temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary_metadata.replace(metadata_path)
    csv_path = evaluate(model, loader, args.output_dir, args.K, steps, args.seed)
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
