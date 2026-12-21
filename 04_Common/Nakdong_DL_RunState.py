"""Crash-safe per-run manifests, checkpoints, RNG state, and prediction chunks.

This is the shared Stage 5 contract, not a model trainer. Callers must save
``last`` only after a completed optimizer step or another safe phase boundary.
The OS releases the per-run file lock when a process or computer stops.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import socket
import tempfile
import uuid
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import torch


DL_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_MAGIC = b"NKDLCP01"
CHUNK_MAGIC = b"NKDLCH01"
REQUIRED_FINGERPRINTS = {
    "source_excel_sha256", "common_index_sha256", "scaler_sha256",
    "feature_order_sha256", "protocol_sha256", "model_code_sha256",
    "qlstm_engine_sha256",
}
REQUIRED_LAST_FIELDS = {
    "model", "optimizer", "scheduler", "amp_scaler", "epoch", "next_batch_cursor",
    "epoch_order", "global_step", "loss_sum", "loss_count", "best_rmse",
    "best_epoch", "meaningful_anchor", "patience", "phase", "rng_state",
}
STATUS = {"RUNNING", "PAUSED", "FAILED", "COMPLETE", "LOCKED"}


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_06_path(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(DL_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Writes outside 06_DL are forbidden: {resolved}") from exc
    if resolved == DL_ROOT.resolve():
        raise ValueError("A run cannot use 06_DL root as its directory")
    return resolved


def _atomic_bytes(path: Path, value: bytes) -> None:
    checked_06_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        if temp.read_bytes() != value:
            raise IOError("Temporary write verification failed")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _pack(magic: bytes, payload: bytes) -> bytes:
    return magic + sha256_bytes(payload).encode("ascii") + payload


def _unpack(magic: bytes, content: bytes) -> bytes:
    if len(content) < len(magic) + 64 or not content.startswith(magic):
        raise IOError("Invalid artifact header")
    digest = content[len(magic):len(magic) + 64].decode("ascii")
    payload = content[len(magic) + 64:]
    if sha256_bytes(payload) != digest:
        raise IOError("Artifact payload checksum mismatch")
    return payload


def capture_rng_state() -> dict:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: Mapping) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA RNG state exists but CUDA is unavailable")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device | str) -> None:
    """Move a CPU-loaded optimizer checkpoint to the resumed model device."""
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


@dataclass(frozen=True)
class RunSpec:
    model: str
    horizon: int
    seed: int
    variant: str
    phase: str
    fingerprints: dict
    hyperparameters: dict
    environment: dict

    def __post_init__(self) -> None:
        if self.model not in {"M1", "M2"} or self.horizon not in {1, 6, 12, 24}:
            raise ValueError("Invalid model or horizon")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        for field in (self.variant, self.phase):
            if not field or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for c in field):
                raise ValueError("variant/phase may contain only letters, digits, _ and -")
        if set(self.fingerprints) != REQUIRED_FINGERPRINTS:
            raise ValueError(f"Fingerprint keys must be exactly {sorted(REQUIRED_FINGERPRINTS)}")
        if self.model == "M2" and not self.fingerprints["qlstm_engine_sha256"]:
            raise ValueError("QLSTM runs require a final-engine fingerprint")
        canonical_bytes(self.as_dict())  # Reject non-serializable/NaN settings now.

    @property
    def run_id(self) -> str:
        return f"{self.model}_h{self.horizon:02d}_s{self.seed}_{self.variant}_{self.phase}"

    def as_dict(self) -> dict:
        return {"model": self.model, "horizon": self.horizon, "seed": self.seed,
                "variant": self.variant, "phase": self.phase,
                "fingerprints": self.fingerprints,
                "hyperparameters": self.hyperparameters,
                "environment": self.environment}


class RunState:
    def __init__(self, directory: Path, spec: RunSpec) -> None:
        self.path = checked_06_path(directory)
        self.spec = spec
        self.manifest_bytes = canonical_bytes(spec.as_dict())
        self.manifest_sha256 = sha256_bytes(self.manifest_bytes)
        self._locked = False

    @contextmanager
    def lock(self) -> Iterator["RunState"]:
        """Nonblocking OS lock; no stale lock cleanup is needed after a crash."""
        self.path.mkdir(parents=True, exist_ok=True)
        lock_path = self.path / "run.lock"
        with lock_path.open("a+b") as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b" ")
                stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise RuntimeError(f"Run already has a writer: {self.path}") from exc
            else:
                import fcntl
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise RuntimeError(f"Run already has a writer: {self.path}") from exc
            self._locked = True
            try:
                stream.seek(0)
                stream.write(canonical_bytes({"pid": os.getpid(), "host": socket.gethostname(),
                                             "run_id": self.spec.run_id, "nonce": uuid.uuid4().hex}) + b"\n")
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
                self.verify_manifest()
                yield self
            finally:
                self._locked = False
                stream.seek(0)
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _require_lock(self) -> None:
        if not self._locked:
            raise RuntimeError("Run write/read operation requires its OS lock")

    def verify_manifest(self) -> None:
        self._require_lock()
        path = self.path / "run_manifest.json"
        if path.exists():
            if path.read_bytes() != self.manifest_bytes:
                raise RuntimeError("Run manifest changed; refuse resume, use a new run ID")
        else:
            existing = [p for p in self.path.iterdir() if p.name != "run.lock"]
            if existing:
                raise RuntimeError("Run directory has artifacts but no manifest")
            _atomic_bytes(path, self.manifest_bytes)

    def status(self, new_status: str, detail: str = "") -> None:
        self._require_lock()
        if new_status not in STATUS:
            raise ValueError("Unknown run status")
        _atomic_bytes(self.path / "status.json", canonical_bytes({
            "run_id": self.spec.run_id, "status": new_status, "detail": detail,
            "manifest_sha256": self.manifest_sha256,
        }))

    def save_checkpoint(self, kind: str, state: Mapping, *, safe_boundary: str) -> str:
        self._require_lock()
        if kind not in {"last", "best"}:
            raise ValueError("Only last and best checkpoint kinds are allowed")
        if safe_boundary not in {"after_optimizer_step", "epoch_start", "phase_boundary"}:
            raise ValueError("Checkpoint must be made at a safe boundary")
        if kind == "last":
            missing = REQUIRED_LAST_FIELDS - set(state)
            if missing:
                raise ValueError(f"Resume checkpoint missing fields: {sorted(missing)}")
        elif not {"model", "validation_macro_rmse", "best_epoch"}.issubset(state):
            raise ValueError("Best checkpoint must contain model, metric and epoch")
        output = io.BytesIO()
        torch.save({"manifest_sha256": self.manifest_sha256, "kind": kind,
                    "safe_boundary": safe_boundary, "state": dict(state)}, output)
        packed = _pack(CHECKPOINT_MAGIC, output.getvalue())
        current = self.path / f"{kind}.checkpoint"
        previous = self.path / f"{kind}.previous.checkpoint"
        temp = self.path / f"{kind}.{uuid.uuid4().hex}.tmp"
        _atomic_bytes(temp, packed)
        _unpack(CHECKPOINT_MAGIC, temp.read_bytes())
        if current.exists():
            try:
                self._load_one(current, kind)
            except (OSError, IOError, RuntimeError, KeyError, ValueError):
                # Recovery from a torn/corrupt latest save: retain its bytes for
                # diagnosis, and keep the verified previous generation intact.
                self._load_one(previous, kind)
                damaged = self.path / f"{kind}.damaged.{uuid.uuid4().hex}.checkpoint"
                os.replace(current, damaged)
            else:
                os.replace(current, previous)
        os.replace(temp, current)
        return sha256_file(current)

    def _load_one(self, path: Path, kind: str) -> dict:
        payload = _unpack(CHECKPOINT_MAGIC, path.read_bytes())
        envelope = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
        if envelope.get("manifest_sha256") != self.manifest_sha256 or envelope.get("kind") != kind:
            raise RuntimeError("Checkpoint run fingerprint or kind mismatch")
        return envelope["state"]

    def load_checkpoint(self, kind: str, *, allow_previous: bool = True) -> tuple[dict, str]:
        self._require_lock()
        if kind not in {"last", "best"}:
            raise ValueError("Unknown checkpoint kind")
        failures = []
        paths = [self.path / f"{kind}.checkpoint"]
        if allow_previous:
            paths.append(self.path / f"{kind}.previous.checkpoint")
        for path in paths:
            try:
                return self._load_one(path, kind), path.name
            except (OSError, IOError, RuntimeError, KeyError, ValueError) as exc:
                failures.append(f"{path.name}: {exc}")
        raise RuntimeError("No valid checkpoint: " + "; ".join(failures))


class ChunkStore:
    """Fixed-key, atomic prediction chunks; never averages partial RMSE."""

    def __init__(self, run: RunState, phase: str, expected_keys: Sequence[tuple], chunk_size: int) -> None:
        run._require_lock()
        if phase not in {"Validation", "Test", "TestMock"} or chunk_size < 1:
            raise ValueError("Invalid prediction phase/chunk size")
        if len(set(expected_keys)) != len(expected_keys):
            raise ValueError("Expected sample IDs contain duplicates")
        self.run = run
        self.phase = phase
        self.keys = [tuple(key) for key in expected_keys]
        self.chunk_size = chunk_size
        self.path = checked_06_path(run.path / "chunks" / phase)
        self.path.mkdir(parents=True, exist_ok=True)
        self.plan = {"phase": phase, "chunk_size": chunk_size, "count": len(self.keys),
                     "keys_sha256": sha256_bytes(canonical_bytes(self.keys)),
                     "manifest_sha256": run.manifest_sha256}
        plan_path = self.path / "plan.json"
        encoded = canonical_bytes(self.plan)
        if plan_path.exists():
            if plan_path.read_bytes() != encoded:
                raise RuntimeError("Prediction chunk plan changed; refuse resume")
        else:
            _atomic_bytes(plan_path, encoded)

    @property
    def n_chunks(self) -> int:
        return (len(self.keys) + self.chunk_size - 1) // self.chunk_size

    def _chunk_path(self, index: int) -> Path:
        if not 0 <= index < self.n_chunks:
            raise IndexError(index)
        return self.path / f"chunk_{index:08d}.bin"

    def _expected_slice(self, index: int) -> list[tuple]:
        return self.keys[index * self.chunk_size:(index + 1) * self.chunk_size]

    def _read(self, index: int) -> list[dict]:
        path = self._chunk_path(index)
        payload = _unpack(CHUNK_MAGIC, path.read_bytes())
        envelope = json.loads(zlib.decompress(payload))
        if envelope["manifest_sha256"] != self.run.manifest_sha256 or envelope["phase"] != self.phase or envelope["index"] != index:
            raise RuntimeError("Prediction chunk ownership mismatch")
        records = envelope["records"]
        if [tuple(row["key"]) for row in records] != self._expected_slice(index):
            raise RuntimeError("Prediction chunk missing, duplicate or reordered keys")
        for row in records:
            if not math.isfinite(float(row["y_true"])) or not math.isfinite(float(row["y_pred"])):
                raise RuntimeError("Non-finite prediction chunk values")
        return records

    def completed_indices(self) -> set[int]:
        self.run._require_lock()
        completed = set()
        for index in range(self.n_chunks):
            if self._chunk_path(index).exists():
                try:
                    self._read(index)
                    completed.add(index)
                except (OSError, IOError, RuntimeError, ValueError, KeyError, zlib.error):
                    pass  # Invalid chunk is incomplete and may be recomputed.
        return completed

    def save_chunk(self, index: int, records: Sequence[Mapping]) -> str:
        self.run._require_lock()
        expected = self._expected_slice(index)
        normalized = []
        for row in records:
            key = tuple(row["key"])
            true, pred = float(row["y_true"]), float(row["y_pred"])
            if not math.isfinite(true) or not math.isfinite(pred):
                raise ValueError("Non-finite prediction")
            normalized.append({"key": list(key), "y_true": true, "y_pred": pred})
        if [tuple(row["key"]) for row in normalized] != expected:
            raise RuntimeError("Chunk keys are not exactly the assigned common-index slice")
        path = self._chunk_path(index)
        if path.exists():
            try:
                self._read(index)
            except (OSError, IOError, RuntimeError, ValueError, KeyError, zlib.error):
                pass  # Replace a damaged/incomplete chunk at this exact path.
            else:
                if self._read(index) != normalized:
                    raise RuntimeError("Completed chunk cannot be rewritten with different predictions")
                return sha256_file(path)
        envelope = {"manifest_sha256": self.run.manifest_sha256,
                    "phase": self.phase, "index": index, "records": normalized}
        packed = _pack(CHUNK_MAGIC, zlib.compress(canonical_bytes(envelope), level=6))
        _atomic_bytes(path, packed)
        self._read(index)
        return sha256_file(path)

    def collect_complete(self, *, allow_real_test: bool = False) -> list[dict]:
        self.run._require_lock()
        if self.phase == "Test" and not allow_real_test:
            raise RuntimeError("Real Test chunks remain sealed; Stage 12 release required")
        if len(self.completed_indices()) != self.n_chunks:
            raise RuntimeError("Prediction chunks incomplete; metrics cannot be finalized")
        rows = []
        for index in range(self.n_chunks):
            rows.extend(self._read(index))
        if len(rows) != len(self.keys):
            raise RuntimeError("Prediction row count mismatch")
        return rows
