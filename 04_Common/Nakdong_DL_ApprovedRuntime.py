"""Approved pre-Stage-7 rules. No training is started on import.

Historical Stage 2-6 modules/results stay unchanged. This is the entry layer
for the new b/c/d checks, not evidence of final Protocol lock or Test release.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

from Nakdong_DL_Metrics import calculate_metrics, inverse_target, sample_key
from Nakdong_DL_RunState import (
    ChunkStore, RunSpec, RunState, canonical_bytes, capture_rng_state,
    checked_06_path, restore_rng_state, sha256_file, _atomic_bytes,
)

HERE = Path(__file__).resolve().parent
DL = HERE.parent
ENGINE = DL / "03_Models/QLSTM/FastQLSTM_Engine"
PROTOCOL = HERE / "Nakdong_DL_ExecutionConfig.json"
SEEDS = (20261012, 20261013, 20261014, 20261015, 20261016)
HORIZONS = (1, 6, 12, 24)
STUDY_PROTOCOL_SHA256 = "9d110c8e428ffa145672eae436f0b644d7c3edface35b0fa771b33e74f14544e"
# Fresh workspaces bind to the public configuration. Archived runs retain their study ID.
PROTOCOL_REVIEWED_SHA256 = "d15c6386185ad8b3c75038fb474fbcf42e2ead52a5c32a2df27ea1e29cc3a33b"


def distribution_alignment(model: str) -> dict:
    """Check a fresh Training/Validation copy against the distributed settings and file registry."""
    if model not in {"M1", "M2"} or sha256_file(PROTOCOL) != PROTOCOL_REVIEWED_SHA256:
        raise RuntimeError("Wrong model or changed input configuration")
    registry = HERE / "distribution_inputs.json"
    record = json.loads(registry.read_text(encoding="utf-8"))
    if record["format"] != "nakdong-working-copy-v2" or record["test"] != "SEALED":
        raise RuntimeError("Invalid release input manifest. Prepare a fresh workspace.")
    root = DL.parent.resolve()
    for relative, expected in record["files"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != expected:
            raise RuntimeError(f"Changed workspace input {relative}")
    settings = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    for name, expected in settings["model_config_sha256"].items():
        file = DL / name[:2] / name
        if sha256_file(file) != expected:
            raise RuntimeError(f"Changed model configuration {name}")
    return dict(alignment_sha256=sha256_file(registry), current_design_sha256=PROTOCOL_REVIEWED_SHA256,
                confirmation_sha256=settings["model_config_sha256"][f"{model}_Confirm_Config.json"],
                mode="distribution")


def require_split(split: str) -> None:
    if split not in {"Training", "Validation"}:
        raise ValueError("Test remains sealed; only Training/Validation are allowed")


def require_seed(seed: int) -> None:
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Use one of the five approved research seeds")


def require_purpose(purpose: str) -> None:
    if purpose not in {"unit_checks", "cuda_recovery", "epoch_feasibility"}:
        raise RuntimeError("Stages c/d/e are pending: research training/Test not unlocked")


def policy() -> dict:
    return {
        "status": "APPROVED_RULES_B_TESTABLE_NOT_FINAL_LOCKED",
        "protocol_sha256": PROTOCOL_REVIEWED_SHA256,
        "seeds": list(SEEDS), "quantum_seed_mapping": "quantum_seed_base=run_seed",
        "horizons": list(HORIZONS), "lookback": 24,
        "sample_policy": "all Kalman24x6-complete and future-Raw-valid rows per horizon",
        "test": "SEALED", "final_training_enabled": False,
        "qlstm_structure": {"n_qubits": 4, "circuit_depth": 1, "hidden_dim": 4,
                            "entanglement_offsets": [1], "output_dim": 1},
        "qlstm_pilot_start": {"batch_size": 512, "optimizer": "Adam", "lr": 0.001,
                              "clip_norm": 1.0, "dtype": "float32",
                              "status": "c/d stability and batch confirmation pending"},
        "epoch_stop": {"min_epochs": 20, "patience": 20, "relative_improvement": 0.001},
        # Model-specific settings follow the effective DeepLSTM v2 study configuration.
        "hpo_stop": {"min_completed": 20, "patience_completed": 10,
                     "relative_improvement": 0.005, "confirm_top": 3},
        "checkpoint_rework_target_seconds": 1800,
        "pending": ["CUDA replay", "full epoch feasibility", "final batch",
                    "training sample order policy", "DeepLSTM exact search ranges/ties",
                    "D09 algorithm details before Test", "final Protocol lock"],
    }


def seed_everything(seed: int) -> None:
    require_seed(seed)
    # Set before any CUDA context is created by a caller. Determinism failures
    # are errors, not silently relaxed; actual CUDA replay belongs to stage c.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def qlstm_kwargs(model: str, seed: int) -> dict:
    require_seed(seed)
    if model != "M2":
        raise ValueError("Only M2 uses FastQLSTM")
    return dict(input_dim=6, output_dim=1,
                n_qubits=4, circuit_depth=1, hidden_dim=4,
                entanglement_offsets=(1,), quantum_seed_base=seed)


def initialize_final_engine(model: str, seed: int, *, purpose: str, device: str):
    """Only c/d callers construct QLSTM; this function never edits the engine."""
    import importlib
    require_purpose(purpose)
    kwargs = qlstm_kwargs(model, seed)
    release = json.loads((ENGINE / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    if release["release_status"] != "LOCKED_VERIFIED":
        raise RuntimeError("Final engine not verified")
    for relative, entry in release["distribution_files"].items():
        path = (ENGINE / relative).resolve()
        if not path.is_relative_to(ENGINE.resolve()) or sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"Final engine fingerprint mismatch: {relative}")
    # Refuse already-imported copies from another engine rather than mixing modules.
    module_names = {Path(name).stem for name in release["distribution_files"]
                    if name.endswith(".py") and "/" not in name and "\\" not in name}
    for name in module_names:
        module = sys.modules.get(name)
        if module and (not getattr(module, "__file__", None) or
                       not Path(module.__file__).resolve().is_relative_to(ENGINE.resolve())):
            raise RuntimeError(f"Wrong engine module already loaded: {name}")
    if str(ENGINE) not in sys.path:
        sys.path.insert(0, str(ENGINE))
    seed_everything(seed)
    cls = importlib.import_module("qlstm_engine").QLSTMEngine
    return cls(**kwargs).to(device=device, dtype=torch.float32)


def finite_score(score: float) -> float:
    value = float(score)
    if not math.isfinite(value) or value < 0:
        raise ValueError("RMSE must be finite and nonnegative")
    return value


@dataclass
class EpochStop:
    """1-based completed epochs; the initial score sets anchor, not a failure.

    Streak counts from the first epoch, but stop is allowed only after >=20.
    Flat scores stop at epoch 21 (20 non-improving epochs after the first).
    Equality at the 0.1% boundary counts; equality to zero anchor does not.
    """
    completed: int = 0
    best: float | None = None
    best_epoch: int | None = None
    anchor: float | None = None
    stale: int = 0

    @property
    def stopped(self) -> bool:
        return self.completed >= 20 and self.stale >= 20

    def update(self, epoch: int, score: float) -> dict:
        if epoch != self.completed + 1 or self.stopped:
            raise ValueError("Epoch must be next completed epoch of an active run")
        score = finite_score(score)
        best = self.best is None or score < self.best
        meaningful = self.anchor is None or (score < self.anchor and score <= self.anchor * (1 - 0.001))
        self.completed = epoch
        if best:
            self.best, self.best_epoch = score, epoch
        if meaningful:
            self.anchor, self.stale = score, 0
        else:
            self.stale += 1
        return {"save_best": best, "meaningful": meaningful, "stop": self.stopped}

    def state_dict(self) -> dict:
        return asdict(self)


@dataclass
class HPOStop:
    """Only distinct COMPLETE trials advance either count or stagnation streak.

    Non-complete events do not reset the streak. An interrupted trial can
    complete later with the same ID, but cannot be counted complete twice.
    Score is that trial's best Validation RMSE, not its final-epoch RMSE.
    """
    completed_ids: list[str] = field(default_factory=list)
    best: float | None = None
    anchor: float | None = None
    stale: int = 0

    @property
    def stopped(self) -> bool:
        return len(self.completed_ids) >= 30 and self.stale >= 15

    def update(self, trial_id: str, status: str, score: float | None = None) -> bool:
        if status not in {"COMPLETE", "FAILED", "PRUNED", "INTERRUPTED", "INCOMPLETE"}:
            raise ValueError("Unknown trial outcome")
        if not trial_id or trial_id in self.completed_ids or self.stopped:
            raise ValueError("Duplicate completed trial or stopped study")
        if status != "COMPLETE":
            return self.stopped
        score = finite_score(score)
        self.completed_ids.append(trial_id)
        if self.best is None or score < self.best:
            self.best = score
        if self.anchor is None or (score < self.anchor and score <= self.anchor * (1 - 0.005)):
            self.anchor, self.stale = score, 0
        else:
            self.stale += 1
        return self.stopped

    def state_dict(self) -> dict:
        return asdict(self)


@dataclass
class SaveClock:
    """Safe-boundary scheduling, not a promise against a >30min single step.

    elapsed includes work since the last successful save and is checkpointed.
    Call advance after each completed optimizer step. d measures step/I/O cost.
    """
    elapsed: float = 0.0

    def advance(self, seconds: float, *, epoch_end: bool = False) -> bool:
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Elapsed time must be finite and nonnegative")
        self.elapsed += seconds
        return epoch_end or self.elapsed >= 1800

    def saved(self) -> None:
        self.elapsed = 0.0

    def before_step(self, *, step_budget: float, save_budget: float) -> bool:
        """Reserve measured step+I/O time; d must validate these bounds."""
        if any(not math.isfinite(v) or v < 0 for v in (step_budget, save_budget)):
            raise ValueError("Invalid step/save budgets")
        if step_budget + save_budget >= 1800:
            raise RuntimeError("Cannot meet 30-minute rework target with this step/I/O budget")
        return self.elapsed + step_budget + save_budget >= 1800


def prediction_records(metadata, y_scaled, prediction_scaled, *, horizon, seed, scaler):
    """Map Forecast_Horizon to Horizon, attach Seed and inverse-transform once."""
    require_seed(seed)
    if horizon not in HORIZONS:
        raise ValueError("Invalid horizon")
    y, pred = np.asarray(y_scaled), np.asarray(prediction_scaled)
    if y.shape != (len(metadata), 1) or pred.shape != y.shape:
        raise ValueError("Expected paired [B,1] targets/predictions")
    with np.errstate(over="raise", invalid="raise"):
        truth = inverse_target(y[:, 0], scaler)
        predictions = inverse_target(pred[:, 0], scaler)
    if not np.isfinite(truth).all() or not np.isfinite(predictions).all():
        raise ValueError("Non-finite original-unit values")
    rows = []
    for meta, actual, forecast in zip(metadata, truth, predictions):
        require_split(meta["Split"])
        if int(meta["Forecast_Horizon"]) != horizon:
            raise ValueError("Mixed horizon batch")
        if not math.isclose(actual, float(meta["Raw_Target_Original"]), abs_tol=0.001, rel_tol=0):
            raise ValueError("Target inverse-transform mismatch")
        rows.append({"Station": meta["Station"], "Origin_Time": meta["Origin_Time"],
                     "Target_Time": meta["Target_Time"], "Horizon": horizon, "Seed": seed,
                     "Split": meta["Split"], "y_true": float(actual), "y_pred": float(forecast)})
    return rows


def validation_metrics(records, stations, *, horizon, seed, expected_keys):
    """Whole-Validation exact coverage; no missing stations or pooled seeds."""
    require_seed(seed)
    rows = list(records)
    wanted = list(expected_keys)
    if not wanted or len(set(wanted)) != len(wanted):
        raise ValueError("Invalid expected Validation keys")
    for row in rows:
        if row["Split"] != "Validation" or row["Horizon"] != horizon or row["Seed"] != seed:
            raise ValueError("Only one Validation horizon/seed can be aggregated")
    if len(rows) != len(wanted) or {sample_key(r) for r in rows} != set(wanted):
        raise ValueError("Incomplete, extra or duplicate Validation samples")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = calculate_metrics(rows, stations, require_all_stations=True, check_sample_keys=True)
    for group in [*result["by_station"].values(), result["pooled"]]:
        for key in ("rmse", "mae"):
            finite_score(group[key])
    finite_score(result["macro_rmse"])
    finite_score(result["macro_mae"])
    return result


class SealedChunks(ChunkStore):
    def __init__(self, run, phase, expected_keys, chunk_size):
        require_split(phase)
        if phase != "Validation":
            raise ValueError("Only Validation prediction chunks are supported before Test release")
        super().__init__(run, phase, expected_keys, chunk_size)

    def collect_complete(self, *, allow_real_test=False):
        if allow_real_test:
            raise RuntimeError("A boolean cannot release Test")
        return super().collect_complete()


class ApprovedRunState(RunState):
    def __init__(self, directory, spec: RunSpec, *, purpose: str):
        require_purpose(purpose)
        require_seed(spec.seed)
        if spec.phase not in {"training", "validation", "checks"}:
            raise ValueError("Unapproved run phase")
        if sha256_file(PROTOCOL) != PROTOCOL_REVIEWED_SHA256:
            raise RuntimeError("Protocol changed: review policy before creating/resuming runs")
        if spec.fingerprints["protocol_sha256"] != PROTOCOL_REVIEWED_SHA256:
            raise RuntimeError("Old Protocol run cannot be resumed as new")
        super().__init__(directory, spec)

    def status(self, new_status, detail=""):
        if new_status == "LOCKED":
            raise RuntimeError("Final lock is stage e or model stage 11, not stage b")
        if new_status != "INCOMPLETE":
            return super().status(new_status, detail)
        self._require_lock()
        _atomic_bytes(self.path / "status.json", canonical_bytes({
            "run_id": self.spec.run_id, "status": new_status, "detail": detail,
            "manifest_sha256": self.manifest_sha256}))


def optimizer_step(model, optimizer, x, y, *, clip_norm: float):
    """Finite, clipped scaled-target MSE update; caller advances cursor afterwards."""
    if not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError("Positive finite clipping norm required")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    prediction = model(x)
    if prediction.shape != y.shape or not torch.isfinite(y).all():
        raise ValueError("Prediction/target shape or target values invalid")
    loss = torch.mean((prediction - y) ** 2)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite loss")
    loss.backward()
    params = [p for p in model.parameters() if p.requires_grad]
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
        raise ValueError("Missing or non-finite gradient")
    norm = torch.nn.utils.clip_grad_norm_(params, clip_norm, error_if_nonfinite=True)
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in params):
        raise ValueError("Non-finite parameter after update; do not checkpoint")
    return float(loss.detach()), float(norm)


def snapshot_training(model, optimizer, *, stop, epoch_order, cursor, epoch,
                      global_step, loss_sum, loss_count, phase, clock, best_model=None):
    """Save at a completed step/phase boundary; last is authoritative for resume.

    best_model is also retained in last, allowing best-file regeneration if a
    crash interrupts the separate best/last writes. c tests actual CUDA replay.
    """
    return {"model": copy.deepcopy(model.state_dict()),
            "optimizer": copy.deepcopy(optimizer.state_dict()),
            "scheduler": None, "amp_scaler": None, "epoch": epoch,
            "next_batch_cursor": cursor, "epoch_order": copy.deepcopy(epoch_order),
            "global_step": global_step, "loss_sum": loss_sum, "loss_count": loss_count,
            "best_rmse": stop.best, "best_epoch": stop.best_epoch,
            "meaningful_anchor": stop.anchor, "patience": stop.stale,
            "early_stop": stop.state_dict(), "phase": phase,
            "rng_state": capture_rng_state(), "save_clock": asdict(clock),
            "best_model": copy.deepcopy(best_model)}


def restore_training(state, model, optimizer):
    model.load_state_dict(state["model"], strict=True)
    # PyTorch load_state_dict handles parameter device casting; do not move
    # Adam's CPU scalar step indiscriminately to CUDA.
    optimizer.load_state_dict(state["optimizer"])
    restore_rng_state(state["rng_state"])
    return EpochStop(**state["early_stop"]), SaveClock(**state["save_clock"])


def reconcile_best(run, last_state):
    """Regenerate evaluation best from the authoritative resumed last state.

    Save last BEFORE the derived best at epoch completion. If a last checkpoint
    is rolled back, also roll back a newer best rather than mixing trajectories.
    """
    if last_state["best_model"] is None:
        if last_state["best_epoch"] is not None:
            raise ValueError("Missing authoritative best weights")
        return
    finite_score(last_state["best_rmse"])
    run.save_checkpoint("best", {"model": last_state["best_model"],
                                 "validation_macro_rmse": last_state["best_rmse"],
                                 "best_epoch": last_state["best_epoch"]},
                        safe_boundary="phase_boundary")
