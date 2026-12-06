"""Check paired export ordering, audio fidelity, and uncapped deterministic crops."""
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import soundfile as sf
import torch
from torch.utils.data import DataLoader

from evaluate_distillation import evaluate, evaluation_dataset


class EvaluationTests(unittest.TestCase):
    def test_resume_skips_complete_triplets_and_repairs_partial_outputs(self) -> None:
        audio = torch.ones(1, 480000)
        dataset = [(audio, str(index)) for index in range(3)]
        model = SimpleNamespace(device=torch.device("cpu"), comparison_samples=Mock(
            side_effect=lambda x, seeds, K, steps: (x * 2, x * 3)))
        with tempfile.TemporaryDirectory() as directory, patch(
            "evaluate_distillation.importlib.import_module",
            return_value=SimpleNamespace(matched_seed=lambda label, identity, seed: int(identity)),
        ):
            output = Path(directory)
            evaluate(model, DataLoader(dataset, batch_size=2), output, 4, 12, 42)
            preserved = output / "student/00000000.wav"
            modified = preserved.stat().st_mtime_ns
            (output / "teacher/00000001.wav").unlink()
            (output / "student/00000002.wav").write_bytes(b"interrupted")
            (output / "reconstructions.csv").unlink()  # WAVs alone are sufficient.
            model.comparison_samples.reset_mock()
            path = evaluate(model, DataLoader(dataset, batch_size=3), output, 4, 12, 42)
            self.assertEqual(model.comparison_samples.call_count, 1)
            self.assertEqual(model.comparison_samples.call_args.args[1], [1, 2])
            self.assertEqual(preserved.stat().st_mtime_ns, modified)
            with path.open() as handle:
                self.assertEqual([row["id"] for row in csv.DictReader(handle)], ["0", "1", "2"])
            model.comparison_samples.reset_mock()
            evaluate(model, DataLoader(dataset, batch_size=1), output, 4, 12, 42)
            model.comparison_samples.assert_not_called()
            self.assertFalse((output / "reconstructions.csv.tmp").exists())

    def test_exports_matching_originals_ids_and_reconstructions(self) -> None:
        audio = torch.full((1, 480000), 1.25)
        loader = DataLoader([(audio, "track/001"), (audio * 2, "track002")], batch_size=1)
        model = SimpleNamespace(device=torch.device("cpu"), comparison_samples=Mock(
            side_effect=lambda x, seeds, K, steps: (x * 2, x * 3)))
        with tempfile.TemporaryDirectory() as directory, patch(
            "evaluate_distillation.importlib.import_module",
            return_value=SimpleNamespace(matched_seed=lambda *parts: 123),
        ):
            path = evaluate(model, loader, Path(directory), K=2, teacher_steps=12, seed=42)
            with path.open() as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, ["id", "original_wav", "teacher_wav", "student_wav"])
                rows = list(reader)
            self.assertEqual([row["id"] for row in rows], ["track/001", "track002"])
            for index, row in enumerate(rows):
                for name, scale in (("original", 1), ("teacher", 3), ("student", 2)):
                    value, rate = sf.read(row[name + "_wav"], dtype="float32")
                    self.assertEqual(rate, 48000)
                    self.assertEqual(value.shape, (480000,))
                    self.assertAlmostEqual(float(value[0]), 1.25 * (index + 1) * scale)
            self.assertEqual(model.comparison_samples.call_args.args[1:], ([123], 2, 12))

    def test_training_split_uses_fixed_crops_without_domain_cap(self) -> None:
        rows = [dict(split="train", source_id=str(i)) for i in range(40)]
        rows.append(dict(split="test", source_id="other"))
        constructor = Mock(return_value=list(range(40)))
        def imports(name: str) -> SimpleNamespace:
            if name == "flow_bitrate.data":
                return SimpleNamespace(read_manifest=Mock(return_value=rows))
            return SimpleNamespace(JamendoCrops=constructor)
        with patch("evaluate_distillation.teacher_imports"), patch(
            "evaluate_distillation.importlib.import_module", side_effect=imports,
        ):
            dataset = evaluation_dataset("unused", "unused", "train", 42)
        self.assertEqual(len(dataset), 40)
        selected, split, seed = constructor.call_args.args
        self.assertTrue(all(row["split"] == "val" for row in selected))
        self.assertEqual((split, seed), ("val", 42))
        self.assertEqual(constructor.call_args.kwargs, dict(per_domain=40, seconds=10.0))
        self.assertEqual(rows[0]["split"], "train")


if __name__ == "__main__":
    unittest.main()
