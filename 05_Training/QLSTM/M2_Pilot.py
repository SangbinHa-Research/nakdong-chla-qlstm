"""M2 Stage 7 bounded FastQLSTM diagnostic; no Test or HPO.

M2-only Kalman-six diagnostic windows are prepared under M2/pilot_outputs.
M2 uses the predeclared Q4/depth1 structure; Stage 8 HPO is not applicable.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DL = HERE.parent
ROOT = DL.parent
COMMON = DL / "00_Common"
OUT = HERE / "pilot_outputs"
OUT.mkdir(parents=True, exist_ok=True)
for key, relative in (("TMP", "tmp"), ("TEMP", "tmp"), ("TMPDIR", "tmp"),
                      ("XDG_CACHE_HOME", "cache"), ("CUDA_CACHE_PATH", "cache/cuda")):
    path = OUT / relative
    path.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(path)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(COMMON))

import numpy as np
import torch
import M2_Pilot_Data as prep_data
import Nakdong_DL_ApprovedRuntime as rt
from Nakdong_DL_RunState import RunSpec, RunState, _atomic_bytes, canonical_bytes, sha256_file, sha256_bytes
from Nakdong_DL_Metrics import sample_key


HORIZONS = (1, 6, 12, 24)
SEEDS = (20261012,)
SAMPLE_POINTER = OUT / "prepared.json"
CONFIG = {"input_dim": 6, "output_dim": 1, "n_qubits": 4,
          "circuit_depth": 1, "hidden_dim": 4, "entanglement_offsets": [1],
          "quantum_seed_base": "run_seed", "optimizer": "Adam", "lr": 0.001,
          "clip_norm": 1.0, "batch_size": 512, "diagnostic_cycles": 2,
          "training_policy": "bounded_pilot_only_not_HPO_or_final_training"}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: object) -> None:
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("M2 Pilot writes only to its own outputs")
    _atomic_bytes(path, canonical_bytes(value))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def state_digest(weights: dict) -> str:
    h = hashlib.sha256()
    for name, value in sorted(weights.items()):
        arr = value.detach().cpu().contiguous().numpy()
        h.update(name.encode("utf-8")); h.update(str(arr.dtype).encode("ascii"))
        h.update(canonical_bytes(list(arr.shape))); h.update(arr.tobytes())
    return h.hexdigest()


def environment() -> dict:
    return {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
            "cuda": torch.version.cuda, "device": "cuda:0" if torch.cuda.is_available() else "cpu",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


class DiagnosticData:
    def __init__(self):
        self.alignment = prep_data.verify_alignment()
        pointer = read(SAMPLE_POINTER)
        self.directory = OUT / pointer["relative_directory"]
        require(self.directory.resolve().is_relative_to(OUT.resolve()), "M2 sample outside Pilot outputs")
        manifest_file = self.directory / "manifest.json"
        self.manifest = read(manifest_file)
        require(sha256_file(manifest_file) == pointer["sha256"]
                and sha256_file(self.directory / "windows.npz") == self.manifest["windows_sha256"],
                "Independent M2 diagnostic sample changed")
        require(self.manifest["status"] == "PASS" and self.manifest["model"] == "M2"
                and self.manifest["test"] == "SEALED"
                and self.manifest["sample_count_per_split_horizon"] == 513
                and self.manifest["input_dim"] == 6
                and self.manifest["source_code_sha256"] == sha256_file(HERE / "M2_Pilot_Data.py"),
                "M2 sample is not a sealed Stage 7 reference")
        proof = self.manifest["proof"]
        require(proof["historical_scaler_sha256"] == sha256_file(COMMON / "preprocessing_outputs/preprocessing_manifest.json")
                and proof["index_manifest_sha256"] == sha256_file(COMMON / "common_index_outputs/common_index_manifest.json")
                and proof["protocol_sha256"] == sha256_file(rt.PROTOCOL) == rt.PROTOCOL_REVIEWED_SHA256,
                "M2 input provenance changed")
        require(self.manifest["alignment"] == self.alignment, "M2 alignment changed")
        require(self.manifest["input_features"] == read(COMMON / "preprocessing_outputs/preprocessing_manifest.json")["feature_order"]["kalman_6"],
                "M2 input is not precisely Kalman six")
        source_files = {"Kalman": ROOT / "01_Kalman/Nakdong/Nakdong_Kalman.xlsx",
                        "Raw": ROOT / "01_Kalman/Nakdong/Nakdong_Raw.xlsx"}
        require(all(sha256_file(path) == proof["source_sha256"][name]
                    for name, path in source_files.items()), "Source Excel fingerprint changed")
        self.arrays = {}
        self.metadata = {}
        self.stations = self.manifest["stations"]
        require(len(self.stations) == 19, "Expected 19 stations")
        with np.load(self.directory / "windows.npz", allow_pickle=False) as z:
            for h in HORIZONS:
                common_index = COMMON / f"common_index_outputs/common_index_h{h:02d}_train_validation.csv.gz"
                require(sha256_file(common_index) == self.manifest["index_sha256"][str(h)],
                        f"Common index changed: h={h}")
                for split in ("Training", "Validation"):
                    rt.require_split(split)
                    x = z[f"h{h}_{split}_x"].copy()
                    y = z[f"h{h}_{split}_y"].copy()
                    meta = self.manifest["metadata"][str(h)][split]
                    require(x.shape == (513, 24, 6) and y.shape == (513, 1)
                            and x.dtype == y.dtype == np.float32 and len(meta) == 513
                            and np.isfinite(x).all() and np.isfinite(y).all(),
                            f"M2 Pilot schema/non-finite input: h={h} split={split}")
                    keys = []
                    order = []
                    scaler = self.manifest["target_scalers"][str(h)]
                    for i, item in enumerate(meta):
                        require(item["Split"] == split and item["Forecast_Horizon"] == h,
                                "Split/horizon metadata mismatch")
                        origin = datetime.fromisoformat(item["Origin_Time"])
                        target = datetime.fromisoformat(item["Target_Time"])
                        require(target == origin + timedelta(hours=h), "Noncausal target time")
                        require(abs(float(y[i, 0]) - (float(item["Raw_Target_Original"]) - scaler["mean"])/scaler["scale"]) < 2e-6,
                                "Training-only target scaler mismatch")
                        keys.append((item["Station"], item["Origin_Time"], item["Target_Time"], h))
                        order.append((self.stations.index(item["Station"]), item["Origin_Time"]))
                    require(len(set(keys)) == 513 and len({m["Station"] for m in meta}) == 19
                            and order == sorted(order),
                            "M2 sample key/station/time-order coverage mismatch")
                    self.arrays[(h, split)] = (x, y)
                    self.metadata[(h, split)] = meta

    def spec(self, h: int, seed: int, variant: str, phase: str, *, epoch: int | None = None,
             model_sha: str | None = None) -> RunSpec:
        if h not in HORIZONS or seed not in SEEDS or phase not in {"training", "validation"}:
            raise ValueError("Unapproved Pilot run")
        if phase == "validation" and (epoch is None or model_sha is None):
            raise ValueError("Validation chunks need epoch and weight identity")
        fp = {"source_excel_sha256": self.manifest["proof"]["source_sha256"],
              "common_index_sha256": self.manifest["index_sha256"][str(h)],
              "scaler_sha256": self.manifest["proof"]["historical_scaler_sha256"],
              "feature_order_sha256": self.manifest["feature_order_sha256"],
              "protocol_sha256": self.manifest["proof"]["protocol_sha256"],
              "model_code_sha256": sha256_bytes(canonical_bytes({name: sha256_file(HERE / name)
                                            for name in ("M2_Pilot.py", "M2_Pilot_Data.py")})),
              "qlstm_engine_sha256": read(rt.ENGINE / "RELEASE_MANIFEST.json")["final_tree_sha256"]}
        hp = {"diagnostic_only": True, "sample_manifest_sha256": sha256_file(self.directory / "manifest.json"),
              "sample_file_sha256": self.manifest["windows_sha256"],
              "alignment_sha256": self.alignment["alignment_sha256"],
              "design_sha256": self.alignment["current_design_sha256"],
              **({"confirmation_sha256": self.alignment["confirmation_sha256"]}
                 if self.alignment.get("mode") == "distribution" else
                 {"seed_amendment_sha256": self.alignment["seed_policy_sha256"],
                  "clarification_sha256": self.alignment["clarification_sha256"]}),
              "architecture": CONFIG, "epoch": epoch, "model_weights_sha256": model_sha}
        return RunSpec("M2", h, seed, variant, phase, fp, hp, environment())


def make_model(seed: int):
    model = rt.initialize_final_engine("M2", seed, purpose="unit_checks", device="cuda:0")
    gates = list(model.cell.quantum_gates.values())
    require(len(gates) == 4 and len({gate.weights.data_ptr() for gate in gates}) == 4,
            "Four independent VQC parameter sets required")
    return model


def run_one(data: DiagnosticData, h: int, seed: int, directory: Path, *, variant: str,
            fault: str = "none") -> dict:
    require(torch.cuda.is_available(), "CUDA unavailable for M2 Pilot")
    x_train, y_train = data.arrays[(h, "Training")]
    x_valid, y_valid = data.arrays[(h, "Validation")]
    metas = data.metadata[(h, "Validation")]
    model = make_model(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    batch = CONFIG["batch_size"]
    total_batches = (len(x_train) + batch - 1) // batch
    order = {"source": "verified_M2_diagnostic_windows", "sample_sha256": data.manifest["windows_sha256"],
             "split": "Training", "horizon": h, "count": len(x_train), "batch": batch,
             "shuffle": False, "drop_last": False}
    run = RunState(directory, data.spec(h, seed, variant, "training"))
    keys = [(m["Station"], m["Origin_Time"], m["Target_Time"], h, seed) for m in metas]
    with run.lock():
        if (run.path / "result.json").exists():
            result = read(run.path / "result.json")
            require(result["status"] == "PILOT_PASS" and result["test"] == "SEALED",
                    "Existing Pilot result incomplete")
            for kind in ("best", "last"):
                require(sha256_file(run.path / f"{kind}.checkpoint") == result["checkpoint_sha256"][kind],
                        "Completed checkpoint changed")
            return result
        if (run.path / "last.checkpoint").exists():
            state, restored = run.load_checkpoint("last")
            stop, clock = rt.restore_training(state, model, optimizer)
            require(state["epoch_order"] == order, "Pilot sample/order differs on resume")
            rt.reconcile_best(run, state)
            print(f"M2_RESUME h={h} seed={seed} from={restored} cycle={state['epoch']} phase={state['phase']} batch={state['next_batch_cursor']}", flush=True)
        else:
            stop, clock = rt.EpochStop(), rt.SaveClock()
            state = rt.snapshot_training(model, optimizer, stop=stop, clock=clock,
                epoch_order=order, cursor=0, epoch=1, global_step=0, loss_sum=0., loss_count=0, phase="Training")
            state.update(history=[], step_seconds=[], validation_seconds=[], peak_allocated=0,
                         input_gradient_checked=False, parameter_update_checked=False)
            run.save_checkpoint("last", state, safe_boundary="epoch_start")
        torch.cuda.reset_peak_memory_stats()

        def save(boundary: str) -> None:
            clock.saved()
            state["peak_allocated"] = max(state["peak_allocated"], torch.cuda.max_memory_allocated())
            state.update(rt.snapshot_training(model, optimizer, stop=stop, clock=clock,
                epoch_order=order, cursor=state["next_batch_cursor"], epoch=state["epoch"],
                global_step=state["global_step"], loss_sum=state["loss_sum"],
                loss_count=state["loss_count"], phase=state["phase"], best_model=state["best_model"]))
            run.save_checkpoint("last", state, safe_boundary=boundary)

        run.status("RUNNING", "M2 bounded Stage 7 Pilot only")
        while state["phase"] != "Done":
            if state["phase"] == "Training":
                for b in range(state["next_batch_cursor"], total_batches):
                    start, end = b * batch, min((b + 1) * batch, len(x_train))
                    tx = torch.from_numpy(x_train[start:end]).to("cuda:0")
                    ty = torch.from_numpy(y_train[start:end]).to("cuda:0")
                    check_input = not state["input_gradient_checked"]
                    if check_input:
                        tx.requires_grad_(True)
                    before = state_digest(model.state_dict()) if not state["parameter_update_checked"] else None
                    began = time.perf_counter()
                    loss, grad_norm = rt.optimizer_step(model, optimizer, tx, ty, clip_norm=CONFIG["clip_norm"])
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - began
                    if check_input:
                        require(tx.grad is not None and torch.isfinite(tx.grad).all(),
                                "Missing/nonfinite input gradient")
                        state["input_gradient_checked"] = True
                    if before is not None:
                        require(state_digest(model.state_dict()) != before, "Optimizer did not update parameters")
                        state["parameter_update_checked"] = True
                    if fault == "after_step" and state["global_step"] == 1:
                        os._exit(77)
                    state["global_step"] += 1
                    state["next_batch_cursor"] = b + 1
                    state["loss_sum"] += loss * (end - start)
                    state["loss_count"] += end - start
                    state["step_seconds"].append(elapsed)
                    clock.advance(elapsed)
                    save("after_optimizer_step")
                    print(f"M2 h={h} seed={seed} cycle={state['epoch']} TRAIN {b+1}/{total_batches} loss={loss:.6g} grad={grad_norm:.6g}", flush=True)
                require(state["loss_count"] == 513, "Diagnostic Training omitted a row")
                state["phase"] = "Validation"
                save("phase_boundary")
            if state["phase"] == "Validation":
                epoch = state["epoch"]
                model_sha = state_digest(model.state_dict())
                vr = RunState(run.path / f"validation_e{epoch:04d}",
                              data.spec(h, seed, variant, "validation", epoch=epoch, model_sha=model_sha))
                began_validation = time.perf_counter()
                with vr.lock():
                    chunks = rt.SealedChunks(vr, "Validation", keys, batch)
                    completed = chunks.completed_indices()
                    model.eval()
                    for b in range(chunks.n_chunks):
                        if b in completed:
                            continue
                        start, end = b * batch, min((b + 1) * batch, len(x_valid))
                        with torch.no_grad():
                            pred = model(torch.from_numpy(x_valid[start:end]).to("cuda:0")).cpu().numpy()
                        records = rt.prediction_records(metas[start:end], y_valid[start:end], pred,
                            horizon=h, seed=seed, scaler=data.manifest["target_scalers"][str(h)])
                        chunks.save_chunk(b, [{"key": sample_key(r), "y_true": r["y_true"], "y_pred": r["y_pred"]}
                                              for r in records])
                        if fault == "validation_chunk" and epoch == 1 and b == 0:
                            os._exit(77)
                    normalized = chunks.collect_complete()
                    records = [{"Station": row["key"][0], "Origin_Time": row["key"][1],
                                "Target_Time": row["key"][2], "Horizon": h, "Seed": seed,
                                "Split": "Validation", "y_true": row["y_true"], "y_pred": row["y_pred"]}
                               for row in normalized]
                    metrics = rt.validation_metrics(records, data.stations, horizon=h, seed=seed, expected_keys=keys)
                    write(vr.path / "metrics.json", metrics)
                    vr.status("COMPLETE", "Bounded 513-row diagnostic Validation")
                torch.cuda.synchronize()
                state["validation_seconds"].append(time.perf_counter() - began_validation)
                decision = stop.update(epoch, metrics["macro_rmse"])
                state["history"].append({"cycle": epoch, "training_samples": 513,
                    "validation_samples": 513, "training_scaled_mse": state["loss_sum"] / 513,
                    "validation_macro_rmse_diagnostic": metrics["macro_rmse"],
                    "best_epoch": stop.best_epoch, "patience": stop.stale})
                if decision["save_best"]:
                    state["best_model"] = copy.deepcopy(model.state_dict())
                state["phase"] = "Done" if epoch == CONFIG["diagnostic_cycles"] else "Training"
                if state["phase"] == "Training":
                    state["epoch"] += 1
                    state["next_batch_cursor"] = 0
                    state["loss_sum"], state["loss_count"] = 0., 0
                save("phase_boundary")
                rt.reconcile_best(run, state)
                print(f"M2 h={h} seed={seed} CYCLE={epoch} diagnostic_macro_rmse={metrics['macro_rmse']:.8g}", flush=True)

        best, _ = run.load_checkpoint("best", allow_previous=False)
        last, _ = run.load_checkpoint("last", allow_previous=False)
        require(best["best_epoch"] == stop.best_epoch and best["validation_macro_rmse"] == stop.best
                and last["phase"] == "Done" and last["global_step"] == 4
                and not stop.stopped and state["input_gradient_checked"] and state["parameter_update_checked"],
                "Pilot best/last/gradient check failed")
        model.load_state_dict(best["model"], strict=True)
        model.eval()
        probe = torch.from_numpy(x_valid[:2]).to("cuda:0")
        with torch.no_grad():
            expected = model(probe).detach().cpu()
        fresh = make_model(seed)
        fresh.load_state_dict(best["model"], strict=True)
        fresh.eval()
        with torch.no_grad():
            actual = fresh(probe).detach().cpu()
        require(torch.equal(expected, actual), "Best strict reload changed predictions")
        result = {"status": "PILOT_PASS", "model": "M2", "horizon": h, "seed": seed,
                  "test": "SEALED", "diagnostic_only": True, "converged": False,
                  "input_shape": [513, 24, 6], "output_shape": [513, 1],
                  "training_samples_per_cycle": 513, "validation_samples_per_cycle": 513,
                  "cycles": 2, "optimizer_steps": state["global_step"],
                  "parameter_count": sum(p.numel() for p in model.parameters()),
                  "all_parameter_gradients_checked": True, "input_gradient_checked": True,
                  "parameter_update_checked": True, "best_reload_bitwise_prediction": True,
                  "best_epoch": stop.best_epoch, "best_macro_rmse_diagnostic_only": stop.best,
                  "step_seconds": state["step_seconds"], "validation_seconds": state["validation_seconds"],
                  "peak_torch_allocated_mib": state["peak_allocated"] / 1024**2,
                  "checkpoint_sha256": {kind: sha256_file(run.path / f"{kind}.checkpoint")
                                        for kind in ("best", "last")}}
        write(run.path / "result.json", result)
        run.status("COMPLETE", "Stage 7 diagnostic only; not full training/convergence")
        return result


def equal(a, b) -> None:
    if torch.is_tensor(a):
        require(torch.is_tensor(b) and torch.equal(a.cpu(), b.cpu()), "Tensor differs after resume")
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), "Checkpoint keys differ")
        for key in a:
            equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        require(len(a) == len(b), "Checkpoint sequence length differs")
        for x, y in zip(a, b):
            equal(x, y)
    else:
        require(a == b, f"Checkpoint scalar differs: {a!r} vs {b!r}")


def checkpoint_state(data: DiagnosticData, directory: Path, kind: str) -> dict:
    run = RunState(directory, data.spec(1, SEEDS[0], "stage7_recovery", "training"))
    with run.lock():
        return run.load_checkpoint(kind, allow_previous=False)[0]


def recovery_suite(data: DiagnosticData, suite: Path) -> list[dict]:
    checks = []
    workers = [("reference", "none"), ("after_step", "after_step"),
               ("validation_chunk", "validation_chunk")]
    for name, fault in workers:
        directory = suite / "recovery" / name
        command = [sys.executable, "-B", str(Path(__file__)), "worker", "--horizon", "1",
                   "--seed", str(SEEDS[0]), "--directory", str(directory),
                   "--variant", "stage7_recovery", "--fault", fault]
        first = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        write(suite / "recovery" / f"{name}_first.json", {"exit": first.returncode, "output_tail": first.stdout[-2000:]})
        require(first.returncode == (0 if fault == "none" else 77),
                f"Recovery fault process failed unexpectedly: {name}: {first.stdout[-3000:]}")
        if fault != "none":
            command[-1] = "none"
            second = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            write(suite / "recovery" / f"{name}_resume.json", {"exit": second.returncode, "output_tail": second.stdout[-2000:]})
            require(second.returncode == 0, f"Recovery resume failed: {name}: {second.stdout[-3000:]}")
    reference = suite / "recovery/reference"
    ref_last = checkpoint_state(data, reference, "last")
    ref_best = checkpoint_state(data, reference, "best")
    for name in ("after_step", "validation_chunk"):
        target = suite / "recovery" / name
        last = checkpoint_state(data, target, "last")
        best = checkpoint_state(data, target, "best")
        for key in ("model", "optimizer", "rng_state", "early_stop", "epoch_order",
                    "next_batch_cursor", "epoch", "global_step", "loss_sum", "loss_count",
                    "best_model", "best_epoch", "best_rmse", "patience", "phase", "history",
                    "input_gradient_checked", "parameter_update_checked"):
            equal(ref_last[key], last[key])
        equal(ref_best, best)
        for epoch in (1, 2):
            r = read(reference / f"validation_e{epoch:04d}/metrics.json")
            t = read(target / f"validation_e{epoch:04d}/metrics.json")
            equal(r, t)
        checks.append({"fault": name, "reference_equal": True,
                       "validation_cycles_compared": 2, "checkpoint_and_rng_equal": True})
    return checks


def suite() -> None:
    data = DiagnosticData()
    require(torch.cuda.is_available(), "CUDA unavailable")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    directory = OUT / "runs" / run_id
    recovery = recovery_suite(data, directory)
    cases = []
    for h in HORIZONS:
        for seed in SEEDS:
            result = run_one(data, h, seed, directory / f"h{h:02d}_s{seed}", variant="stage7_pilot")
            cases.append({"horizon": h, "seed": seed, "status": result["status"],
                          "result_sha256": sha256_file(directory / f"h{h:02d}_s{seed}/result.json"),
                          "best_epoch": result["best_epoch"], "parameter_count": result["parameter_count"],
                          "peak_torch_allocated_mib": result["peak_torch_allocated_mib"],
                          "step_seconds": result["step_seconds"]})
    result = {"status": "STAGE7_M2_PASS", "model": "M2", "test": "SEALED",
              "scope": "4 bounded 513-row Training/Validation diagnostics, not HPO or full training",
              "cases": cases, "recovery": recovery, "environment": environment(),
              "input_shape": [513, 24, 6], "output_shape": [513, 1],
              "model_config": CONFIG, "source_diagnostic_manifest_sha256": sha256_file(data.directory / "manifest.json"),
              "source_diagnostic_npz_sha256": data.manifest["windows_sha256"],
              "alignment": data.alignment, "code_sha256": {name: sha256_file(HERE / name)
                                                      for name in ("M2_Pilot.py", "M2_Pilot_Data.py")}}
    write(directory / "result.json", result)
    write(OUT / "latest_suite.json", {"relative_directory": directory.relative_to(OUT).as_posix(),
                                      "result_sha256": sha256_file(directory / "result.json")})
    print(f"STAGE7_M2_PASS cases={len(cases)} recovery={len(recovery)} suite={directory}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("suite", "worker"))
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--variant", default="stage7_pilot")
    parser.add_argument("--fault", default="none", choices=("none", "after_step", "validation_chunk"))
    args = parser.parse_args()
    if args.command == "suite":
        suite()
    else:
        if args.horizon not in HORIZONS or args.seed not in SEEDS or args.directory is None:
            raise ValueError("Missing approved worker arguments")
        require(args.directory.resolve().is_relative_to(OUT.resolve()), "Worker path outside M2 Pilot")
        data = DiagnosticData()
        run_one(data, args.horizon, args.seed, args.directory, variant=args.variant, fault=args.fault)


if __name__ == "__main__":
    main()

