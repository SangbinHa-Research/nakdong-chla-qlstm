"""Bounded validation of the exact Stage9 runner before long training.

Uses Stage7's real 513-row diagnostic subset only in explicit drill mode.
Production always consumes all rows. No Test and no scientific convergence claim.
"""
import argparse
import copy
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import unittest
from unittest.mock import patch
import uuid
import zlib

import M2_Confirm as runner
import M2_Confirm_Data as d
from Nakdong_DL_RunState import CHECKPOINT_MAGIC, CHUNK_MAGIC, _unpack


def diagnostic_data():
    data = d.Data()
    pointer = d.read(d.HERE/"pilot_outputs/prepared.json")
    sample = d.HERE/"pilot_outputs"/pointer["relative_directory"]
    m = d.read(sample/"manifest.json")
    if d.sha256_file(sample/"manifest.json") != pointer["sha256"] or d.sha256_file(sample/"windows.npz") != m["windows_sha256"]:
        raise RuntimeError("Diagnostic reference changed")
    with d.np.load(sample/"windows.npz", allow_pickle=False) as z:
        for split in ("Training", "Validation"):
            x = z[f"h1_{split}_x"]
            data.indices[1][split] = d.np.asarray([(data.stations.index(r["Station"]),
                int((datetime.fromisoformat(r["Origin_Time"])-d.FIRST).total_seconds()/3600), )
                for i, r in enumerate(m["metadata"]["1"][split])], d.np.int32)
    return data


def checkpoint(directory, kind):
    envelope = runner.torch.load(io.BytesIO(_unpack(CHECKPOINT_MAGIC, (directory/f"{kind}.checkpoint").read_bytes())),
                                 map_location="cpu", weights_only=False)
    if envelope["kind"] != kind or envelope["manifest_sha256"] != d.sha256_file(directory/"run_manifest.json"):
        raise ValueError("Checkpoint ownership")
    return envelope["state"]


def equal(a, b):
    if runner.torch.is_tensor(a):
        if not runner.torch.is_tensor(b) or a.dtype != b.dtype or not runner.torch.equal(a.cpu(), b.cpu()):
            raise AssertionError("Tensor mismatch")
    elif isinstance(a, d.np.ndarray): d.np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        if a.keys() != b.keys(): raise AssertionError("Dict mismatch")
        for k in a: equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b): raise AssertionError("Sequence mismatch")
        for x, y in zip(a, b): equal(x, y)
    elif a != b: raise AssertionError(f"Value mismatch: {a!r} != {b!r}")


def predictions(directory, epoch):
    path = directory/f"validation_e{epoch:04d}"
    rows = []
    for i, file in enumerate(sorted((path/"chunks/Validation").glob("chunk_*.bin"))):
        envelope = json.loads(zlib.decompress(_unpack(CHUNK_MAGIC, file.read_bytes())))
        if envelope["manifest_sha256"] != d.sha256_file(path/"run_manifest.json") or envelope["index"] != i:
            raise ValueError("Chunk ownership")
        rows.extend(envelope["records"])
    if len(rows) != 513 or len({tuple(r["key"]) for r in rows}) != 513: raise ValueError("Chunk coverage")
    return rows


class Rules(unittest.TestCase):
    def test_approved_config(self):
        c = d.config()
        self.assertTrue(c["confirm_training_enabled"])
        self.assertEqual(c["test"], "SEALED")
        self.assertIsNone(c["max_epochs"])

    def test_reject_config_changes(self):
        for key, value in (("shuffle", True), ("test", "RELEASED"), ("model", "unsupported"), ("max_epochs", 20), ("batch_size", 64)):
            c = d.config(); c[key] = value
            original = d.read
            with self.subTest(key=key), patch.object(d, "read", side_effect=lambda p: c if Path(p) == d.CONFIG else original(p)):
                with self.assertRaises(RuntimeError): d.config()

    def test_flat_epoch_rule(self):
        stop = d.rt.EpochStop()
        for epoch in range(1, 21): self.assertFalse(stop.update(epoch, 1.)["stop"])
        self.assertTrue(stop.update(21, 1.)["stop"])
        self.assertEqual(stop.best_epoch, 1)

    def test_stop_state_restore(self):
        stop = d.rt.EpochStop()
        for epoch in range(1, 10): stop.update(epoch, 2.)
        restored = d.rt.EpochStop(**stop.state_dict())
        self.assertEqual(stop.update(10, 1.5), restored.update(10, 1.5))

    def test_test_and_write_boundary(self):
        with self.assertRaises(ValueError): d.rt.require_split("Test")
        with self.assertRaises(ValueError): runner.inside(d.COMMON/"outside")

    def test_save_interval(self):
        clock = runner.SaveClock()
        self.assertFalse(clock.advance(299)); self.assertTrue(clock.advance(1))

    def test_validation_epoch_and_model_identity(self):
        data = d.Data()
        with self.assertRaises(ValueError): runner.spec_for(data, 1, 20261012, phase="validation")
        a = runner.spec_for(data, 1, 20261012, phase="validation", validation_epoch=1, validation_model="weights_a")
        b = runner.spec_for(data, 1, 20261012, phase="validation", validation_epoch=2, validation_model="weights_a")
        c = runner.spec_for(data, 1, 20261012, phase="validation", validation_epoch=1, validation_model="weights_b")
        self.assertNotEqual(d.canonical_bytes(a.as_dict()), d.canonical_bytes(b.as_dict()))
        self.assertNotEqual(d.canonical_bytes(a.as_dict()), d.canonical_bytes(c.as_dict()))


def suite():
    d.verify_prerequisites()
    data = d.Data()
    if data.manifest["pilot_windows_bitwise_equal"] != 4104: raise RuntimeError("Independent input comparison incomplete")
    unit = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Rules))
    if not unit.wasSuccessful(): raise RuntimeError("Rule tests failed")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
    dest = d.OUT/"checks"/run_id
    events = []
    def invoke(name, fault, expected):
        dest.mkdir(parents=True, exist_ok=True)
        log = dest/f"{name}_{fault}.log"
        cmd = [sys.executable, "-B", str(Path(__file__)), "worker", "--directory", str(dest/name), "--fault", fault]
        with log.open("w", encoding="utf-8") as f: proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        events.append({"name": name, "fault": fault, "exit": proc.returncode})
        d.write(dest/"events.json", events)
        if proc.returncode != expected: raise RuntimeError(log.read_text(encoding="utf-8")[-6000:])
        print(f"CHECK_PROCESS {name} {fault} exit={proc.returncode}", flush=True)
    invoke("reference", "none", 0)
    ref = checkpoint(dest/"reference", "last")
    ref_best = checkpoint(dest/"reference", "best")
    comparisons = []
    for fault in ("after_step", "validation_chunk", "last_before_best"):
        invoke(fault, fault, -signal.SIGKILL)
        chunks_before = {p: d.sha256_file(p) for p in (dest/fault).glob("validation_e*/chunks/Validation/chunk_*.bin")}
        invoke(fault, "none", 0)
        actual = checkpoint(dest/fault, "last")
        for k in ("model", "optimizer", "rng_state", "early_stop", "epoch_order", "next_batch_cursor", "epoch",
                  "global_step", "loss_sum", "loss_count", "best_model", "best_epoch", "best_rmse", "patience", "phase", "history"):
            equal(ref[k], actual[k])
        equal(ref_best, checkpoint(dest/fault, "best"))
        for epoch in (1, 2): equal(predictions(dest/"reference", epoch), predictions(dest/fault, epoch))
        if any(d.sha256_file(p) != sha for p, sha in chunks_before.items()): raise AssertionError("Rewrote completed chunk")
        comparisons.append({"fault": fault, "bitwise_equal": True, "prediction_records_compared": 1026})
    # Completed job re-invocation must not retrain or overwrite checkpoint/predictions.
    kept = {p: d.sha256_file(p) for p in (dest/"reference").rglob("*.checkpoint")}
    invoke("reference", "none", 0)
    if any(d.sha256_file(p) != sha for p, sha in kept.items()): raise AssertionError("Completed job retrained")
    record = {"status": "PASS", "unit_tests": unit.testsRun, "cuda_recovery": comparisons,
        "completed_rerun_unchanged": True, "code_sha256": d.sha256_bytes(d.canonical_bytes(d.code_hashes())),
        "data_manifest_sha256": d.sha256_file(d.OUT/"data/manifest.json"), "test": "SEALED",
        "scope": "Exact Confirm runner, bounded h1/seed20261012, 513 Train and Validation, two diagnostic cycles",
        "environment": runner.environment(), "directory": dest.relative_to(d.OUT).as_posix()}
    d.write(dest/"result.json", record); d.write(d.OUT/"checks/latest.json", record)
    print("CONFIRM_CHECKS_PASS", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("command", choices=("suite", "worker"))
    p.add_argument("--directory", type=Path); p.add_argument("--fault", default="none",
        choices=("none", "after_step", "validation_chunk", "last_before_best"))
    a = p.parse_args()
    if a.command == "suite": suite()
    else: runner.train_one(diagnostic_data(), 1, 20261012, runner.inside(a.directory), mode="drill", fault=a.fault)
