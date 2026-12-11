import contextlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import checkpoint_pin as cp
import launch


def source_fixture(root):
    source, prod = root / "source", root / "prod"
    source.mkdir()
    for name in ("candidate_model.py", "runtime_python.sh"):
        (source / name).write_text("fixture")
    code = {p.name: cp.sha(p) for p in source.iterdir()}
    checkpoint = prod / "train/checkpoints/update_000000042.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic checkpoint")
    plan = {"stages": [{"steps": 100}], "source": {}}
    plan["identity"] = cp.object_id(plan, "identity")
    cp.write(prod / "finite_plan.json", plan)
    rel = dict(schema="ct2-production-release-v1", plan_identity=plan["identity"], code_hashes=code,
               updates=[100], clip_value=1.0)
    rel["release_id"] = cp.object_id(rel, "release_id")
    cp.write(prod / "release.json", rel)
    receipt = dict(format="ct2-production-v1", mode="production", plan_identity=plan["identity"],
                   stage=0, stage_step=42, completed_updates=42, clip_value=1.0, release_id=rel["release_id"],
                   full_dataset_verified=False, stage_complete=False, path=str(checkpoint),
                   bytes=checkpoint.stat().st_size, sha256=cp.sha(checkpoint))
    cp.write(str(checkpoint) + ".sha256.json", receipt)
    cp.write(prod / "train/last.json", receipt)
    return source, prod, checkpoint


class TestScheduler(unittest.TestCase):
    def test_prior_pin_after_production_pruning(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            src, prod, checkpoint = source_fixture(root)
            prior = root / "existing_pilot"
            prior.mkdir()
            cp.pin(prod, src, prior)
            # Model the trainer's normal removal of an earlier numbered snapshot.
            checkpoint.unlink()
            Path(str(checkpoint) + ".sha256.json").unlink()
            run = root / "new_run"
            run.mkdir()
            result = cp.pin_previous(prior, prod, src, run)
            self.assertEqual(result["completed_updates"], 42)
            self.assertEqual(result["sha256"], cp.sha(run / "checkpoint/current.ckpt"))
            self.assertEqual(cp.read(run / "checkpoint/current.ckpt.sha256.json")["path"], str(run / "checkpoint/current.ckpt"))
            receipt = cp.read(prior / "pin.json")
            receipt["completed_updates"] += 1
            cp.write(prior / "pin.json", receipt)
            with self.assertRaisesRegex(ValueError, "disagree"):
                cp.pin_previous(prior, prod, src, root / "bad_pin")

    def test_expected_three_arm_mapping_and_dependencies(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d).resolve()
            cfg = launch.run_config([11, 22, 33], 3)
            cp.write(run / "config.json", cfg)
            cp.write(run / "pin.json", {"production": "release"})
            cp.write(run / "source_hashes.json", {})
            cp.write(run / "run_identity.json", {n: cp.sha(run / n) for n in ("config.json", "pin.json", "source_hashes.json")})
            calls = []
            def fake(cmd, **kwargs):
                self.assertEqual(cmd[0], "sbatch")
                calls.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout=str(100 + len(calls)) + ";local\n", stderr="")
            with patch.dict(launch.os.environ, CT2_GPU_ACCOUNT="study_gpu"), patch.object(launch, "locked", lambda p: contextlib.nullcontext()), patch.object(launch.subprocess, "run", fake):
                launch.submit_from(run, "panel")
            self.assertEqual(len(calls), 4)
            self.assertIn("--array=0-8%3", calls[1])
            self.assertIn("--array=0-9%3", calls[2])
            for i in range(1, 4):
                self.assertIn("--dependency=afterok:%d" % (100 + i), calls[i])
            for i in (1, 2):
                self.assertIn("--account=study_gpu", calls[i])
                self.assertIn("--gres=gpu:1", calls[i])
            self.assertEqual([j["id"] for j in cp.read(run / "jobs.json")], ["101", "102", "103", "104"])
            for i in range(9):
                self.assertEqual(launch.worker_argv("train", run, cfg, i)[1:],
                                 launch.worker_argv("score", run, cfg, i + 1)[2:])
            self.assertIn("frozen", launch.worker_argv("score", run, cfg, 0))
            self.assertEqual(launch.worker_argv("train", run, cfg, 8)[-3:], ["contrastive", "--seed", "33"])
            with self.assertRaisesRegex(ValueError, "invalid array"):
                launch.worker_argv("score", run, cfg, -1)
            # Fail closed if an old config is edited after the allocation is submitted.
            modified = dict(cfg, parallel=5)
            cp.write(run / "config.json", modified)
            with self.assertRaisesRegex(ValueError, "Run metadata changed"):
                launch.check_identity(run)


if __name__ == "__main__":
    unittest.main()
