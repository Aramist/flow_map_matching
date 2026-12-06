"""Exercise resume selection without submitting jobs or entering a container."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class SlurmResumeTests(unittest.TestCase):
    def test_resubmission_uses_stable_directory_and_newest_checkpoint(self) -> None:
        script = Path(__file__).resolve().parents[1] / "slurm/distill_teachers.slurm"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tools = root / "bin"
            tools.mkdir()
            # Mock only the cluster boundary; the actual shell selection runs.
            for name, body in {
                "srun": '#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n',
                "flock": '#!/bin/bash\nexit 0\n',
            }.items():
                executable = tools / name
                executable.write_text(body)
                executable.chmod(0o755)
            env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"],
                       CUDA_IMAGE="/test/image.sif", SLURM_ARRAY_TASK_ID="0",
                       SLURM_JOB_ID="100", SLURM_ARRAY_JOB_ID="100",
                       DISTILL_OUTPUT_ROOT=str(root / "runs"), STUDENT_MODEL_SIZE="medium")

            def launch() -> list[str]:
                output = subprocess.check_output(["bash", str(script)], env=env, text=True)
                return json.loads(output.splitlines()[-1])

            first = launch()
            self.assertNotIn("--resume", first)
            run_dir = Path(first[first.index("--output-dir") + 1])
            periodic = run_dir / "checkpoints/last.ckpt"
            periodic.parent.mkdir()
            periodic.touch()
            os.utime(periodic, (100, 100))
            final = run_dir / "distilled_flow.ckpt"
            final.touch()
            os.utime(final, (200, 200))
            env.update(SLURM_JOB_ID="200", SLURM_ARRAY_JOB_ID="200")
            second = launch()
            self.assertEqual(second[second.index("--output-dir") + 1], str(run_dir))
            self.assertEqual(second[second.index("--resume") + 1], str(final))
            os.utime(periodic, (300, 300))
            third = launch()
            self.assertEqual(third[third.index("--resume") + 1], str(periodic))
            env["SLURM_ARRAY_TASK_ID"] = "1"
            other_teacher = launch()
            self.assertNotIn("--resume", other_teacher)
            self.assertNotEqual(other_teacher[other_teacher.index("--output-dir") + 1], str(run_dir))


if __name__ == "__main__":
    unittest.main()
