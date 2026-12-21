"""M1 Stage 8 v2: approved shorter stopping rules; old study stays untouched."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
OUT = HERE / "optimize_v2_outputs"
sys.dont_write_bytecode = True
# Install Optuna 4.4.0 separately in the training environment.
sys.path.insert(0, str(HERE.parent / "00_Common"))
for key, suffix in (("TMP", "tmp"), ("TEMP", "tmp"), ("TMPDIR", "tmp"),
                    ("XDG_CACHE_HOME", "cache"), ("CUDA_CACHE_PATH", "cache/cuda")):
    os.environ[key] = str(OUT / suffix)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import optuna
import torch
from M1_DeepLSTM import DeepLSTM
from Nakdong_DL_ApprovedRuntime import (PROTOCOL, EpochStop as BaseEpochStop,
    HPOStop as BaseHPOStop, SaveClock, optimizer_step, reconcile_best,
    restore_training as base_restore_training, seed_everything, snapshot_training)
from Nakdong_DL_RunState import (RunSpec, RunState, _atomic_bytes, canonical_bytes,
    sha256_bytes, sha256_file)

# M1-owned Kalman/Raw full-data adapter.
from M1_Optimize_Data import Data

CONFIG = HERE / "M1_Optimize_v2_Config.json"
STOP_REQUESTED = False


class EpochStop(BaseEpochStop):
    @property
    def stopped(self):
        return self.completed >= 10 and self.stale >= 10


class HPOStop(BaseHPOStop):
    @property
    def stopped(self):
        return len(self.completed_ids) >= 20 and self.stale >= 10


def restore_training(state, model, optimizer):
    old_stop, clock = base_restore_training(state, model, optimizer)
    return EpochStop(**old_stop.state_dict()), clock


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(OUT.resolve()):
        raise ValueError("Stage8 v2 writes must stay in M1/optimize_v2_outputs")
    _atomic_bytes(path, canonical_bytes(value))


def config():
    c = read(CONFIG)
    if c["model"] != "M1" or c["stage"] != 8 or c["version"] != 2 or c["test"] != "SEALED":
        raise RuntimeError("Wrong Stage8 configuration")
    if c["horizons"] != [1, 6, 12, 24] or c["training_seed"] != 20261012:
        raise RuntimeError("Unexpected horizon or trial seed")
    if c["batch_choices"] != [64, 128, 256, 512] or c["hidden_choices"] != [16, 32, 64, 128, 256]:
        raise RuntimeError("Search range changed")
    if c["layers_choices"] != [2, 3, 4] or c["clip_choices"] != [0.5, 1.0, 5.0]:
        raise RuntimeError("Search range changed")
    if (c["min_epochs"], c["epoch_patience"], c["min_completed_trials"],
            c["hpo_patience_completed"]) != (10, 10, 20, 10):
        raise RuntimeError("Stage8 v2 stopping rules changed")
    if (c["dropout"] != [0.0, 0.5] or c["learning_rate"] != [1e-5, 1e-2]
            or c["positive_weight_decay"] != [1e-8, 1e-3]
            or c["weight_decay_zero_branch_probability"] != 0.5
            or c["epoch_relative_improvement"] != 0.001
            or c["hpo_relative_improvement"] != 0.005
            or c["pruner"] != "MedianPruner(n_startup_trials=10,n_warmup_steps=10,interval_steps=1)"):
        raise RuntimeError("Stage8 v2 sampling or scoring contract changed")
    if c["save_interval_work_seconds"] > 1800 or c["save_interval_work_seconds"] <= 0:
        raise RuntimeError("Unsafe checkpoint interval")
    return c


def source_hash():
    return sha256_bytes(canonical_bytes({p.name: sha256_file(p) for p in
        (Path(__file__), HERE / "M1_DeepLSTM.py", HERE / "M1_Optimize_Data.py", CONFIG)}))


def environment():
    return {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
            "optuna": optuna.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def spec(data, h, number, params, phase="training"):
    proof = data.base["proof"]
    fp = {"source_excel_sha256": proof["source_sha256"],
          "common_index_sha256": data.index["output_files"][str(h)]["sha256"],
          "scaler_sha256": proof["historical_scaler_sha256"],
          "feature_order_sha256": data.manifest["feature_order_sha256"],
          "protocol_sha256": sha256_file(PROTOCOL),
          "model_code_sha256": source_hash(), "qlstm_engine_sha256": ""}
    return RunSpec("M1", h, config()["training_seed"], f"optimize_v2_t{number:05d}", phase,
                   fp, {"trial_number": number, "params": params,
                        "config_sha256": sha256_file(CONFIG), "order": "common_index_station_time_order",
                        "shuffle": False, "drop_last": False, "test": "SEALED"}, environment())


def study_for(h):
    path = OUT / f"h{h:02d}/study.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{path.as_posix()}",
                                        engine_kwargs={"connect_args": {"timeout": 120}})
    study = optuna.create_study(study_name=f"M1_h{h:02d}_stage8_v2", direction="minimize",
        storage=storage, load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=config()["sampler_seed_base"] + 1000*h,
            n_startup_trials=10, multivariate=False, constant_liar=False),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=10,
            interval_steps=1))
    expected = {"stage8_source_sha256": source_hash(), "data_manifest_sha256":
        sha256_file(OUT / "data/manifest.json"),
        "config_sha256": sha256_file(CONFIG), "test": "SEALED"}
    existing = study.user_attrs.get("contract")
    if existing is None:
        if study.trials: raise RuntimeError("Study has trials without a contract")
        study.set_user_attr("contract", expected)
    elif existing != expected:
        raise RuntimeError("Study input/code/config changed; refuse mixed trials")
    return study


def suggest(trial):
    mode = trial.suggest_categorical("weight_decay_mode", ["zero", "positive"])
    params = {"num_layers": trial.suggest_categorical("num_layers", [2, 3, 4]),
              "hidden_dim": trial.suggest_categorical("hidden_dim", [16, 32, 64, 128, 256]),
              "dropout": trial.suggest_float("dropout", 0.0, 0.5),
              "lr": trial.suggest_float("lr", 1e-5, 1e-2, log=True),
              "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
              "clip_norm": trial.suggest_categorical("clip_norm", [0.5, 1.0, 5.0]),
              "weight_decay": (0.0 if mode == "zero" else
                               trial.suggest_float("weight_decay", 1e-8, 1e-3, log=True))}
    return params


def params_from_frozen(frozen):
    p = frozen.params
    required = {"weight_decay_mode", "num_layers", "hidden_dim", "dropout", "lr", "batch_size", "clip_norm"}
    if not required.issubset(p) or (p["weight_decay_mode"] == "positive") != ("weight_decay" in p):
        raise RuntimeError("Interrupted trial has incomplete hyperparameters")
    return {"num_layers": p["num_layers"], "hidden_dim": p["hidden_dim"], "dropout": p["dropout"],
            "lr": p["lr"], "batch_size": p["batch_size"], "clip_norm": p["clip_norm"],
            "weight_decay": p.get("weight_decay", 0.0)}


def model_digest(model):
    return sha256_bytes(canonical_bytes({n: {"shape": list(t.shape), "dtype": str(t.dtype),
        "values": t.detach().cpu().tolist()} for n, t in model.state_dict().items()}))


def validate(data, h, model, run, epoch, batch):
    """Resume fixed Validation chunks; each stores 19 station counts and SSE."""
    ids = data.indices[h]["Validation"]
    directory = run.path / f"validation_e{epoch:04d}"
    digest = model_digest(model)
    manifest = {"epoch": epoch, "model_sha256": digest, "batch": batch,
                "index_sha256": data.index["output_files"][str(h)]["sha256"],
                "samples": len(ids), "chunks": (len(ids)+batch-1)//batch, "test": "SEALED"}
    mpath = directory / "manifest.json"
    if mpath.exists():
        if read(mpath) != manifest: raise RuntimeError("Validation model/index differs on resume")
    else:
        write(mpath, manifest)
    mhash = sha256_file(mpath)
    counts = np.zeros(19, np.int64)
    sse = np.zeros(19, np.float64)
    model.eval()
    scale = float(data.prep["scalers"]["target_by_horizon"][str(h)]["scale"])
    for b in range(manifest["chunks"]):
        if should_stop(): return None
        start, end = b*batch, min((b+1)*batch, len(ids))
        chunk_path = directory / f"chunk_{b:06d}.json"
        if chunk_path.exists():
            chunk = read(chunk_path)
            if chunk["manifest_sha256"] != mhash or chunk["start"] != start or chunk["end"] != end:
                raise RuntimeError("Validation chunk changed")
        else:
            x, y = data.batch(h, "Validation", start, end)
            with torch.no_grad():
                pred = model(torch.from_numpy(x).to("cuda:0")).cpu().numpy()
            if pred.shape != y.shape or not np.isfinite(pred).all():
                raise RuntimeError("Invalid Validation predictions")
            residual = (pred[:, 0].astype(np.float64)-y[:, 0].astype(np.float64))*scale
            station = ids[start:end, 0]
            chunk = {"manifest_sha256": mhash, "start": start, "end": end,
                     "counts": np.bincount(station, minlength=19).tolist(),
                     "sse": np.bincount(station, weights=residual*residual, minlength=19).tolist()}
            write(chunk_path, chunk)
        counts += np.asarray(chunk["counts"], np.int64)
        sse += np.asarray(chunk["sse"], np.float64)
        if b == 0 or (b+1) % 50 == 0 or b+1 == manifest["chunks"]:
            print(f"M1 h={h} trial={run.spec.hyperparameters['trial_number']} epoch={epoch} VALIDATION {b+1}/{manifest['chunks']}", flush=True)
    if not np.array_equal(counts, np.bincount(ids[:, 0], minlength=19)) or (counts == 0).any():
        raise RuntimeError("Incomplete Validation or absent station")
    station_rmse = np.sqrt(sse/counts)
    score = float(np.mean(station_rmse))
    if not math.isfinite(score): raise RuntimeError("Non-finite Validation Macro-RMSE")
    metric = {"macro_rmse": score, "station_rmse": dict(zip(data.stations, station_rmse.tolist())),
              "counts": dict(zip(data.stations, counts.tolist())), "samples": int(counts.sum()),
              "model_sha256": digest, "test": "SEALED"}
    write(directory / "metrics.json", metric)
    return metric


def should_stop():
    return STOP_REQUESTED or (OUT / "STOP_REQUESTED.json").exists()


def request_stop(*_):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def train_trial(data, h, trial, params):
    batch = params["batch_size"]
    directory = OUT / f"h{h:02d}/trials/t{trial.number:05d}"
    run = RunState(directory, spec(data, h, trial.number, params))
    n = len(data.indices[h]["Training"])
    total = (n+batch-1)//batch
    order = {"policy": "common_index_station_time_order", "shuffle": False, "drop_last": False,
             "index_sha256": data.index["output_files"][str(h)]["sha256"], "count": n, "batch": batch}
    seed_everything(config()["training_seed"])
    model = DeepLSTM(input_dim=6, hidden_dim=params["hidden_dim"],
                     num_layers=params["num_layers"], dropout=params["dropout"]).to("cuda:0")
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    with run.lock():
        if (run.path / "result.json").exists():
            result = read(run.path / "result.json")
            if result["status"] not in {"COMPLETE", "PRUNED"}: raise RuntimeError("Bad trial result")
            return result
        if (run.path / "last.checkpoint").exists():
            state, source = run.load_checkpoint("last")
            stop, clock = restore_training(state, model, optimizer)
            if state["epoch_order"] != order: raise RuntimeError("Training order changed")
            reconcile_best(run, state)
            print(f"RESUME M1 h={h} trial={trial.number} {source} epoch={state['epoch']} phase={state['phase']} batch={state['next_batch_cursor']}", flush=True)
        else:
            stop, clock = EpochStop(), SaveClock()
            state = snapshot_training(model, optimizer, stop=stop, clock=clock, epoch_order=order,
                cursor=0, epoch=1, global_step=0, loss_sum=0., loss_count=0, phase="Training")
            state.update(history=[], train_work_seconds=0., best_model=None)
            run.save_checkpoint("last", state, safe_boundary="epoch_start")
        run.status("RUNNING", "M1 Stage8 full Training/Validation trial")

        def save(boundary):
            if source_hash() != run.spec.fingerprints["model_code_sha256"]:
                raise RuntimeError("Stage8 code/config changed during a trial")
            clock.saved()
            state.update(snapshot_training(model, optimizer, stop=stop, clock=clock, epoch_order=order,
                cursor=state["next_batch_cursor"], epoch=state["epoch"],
                global_step=state["global_step"], loss_sum=state["loss_sum"],
                loss_count=state["loss_count"], phase=state["phase"], best_model=state["best_model"]))
            run.save_checkpoint("last", state, safe_boundary=boundary)
            write(run.path / "progress.json", {"status": "RUNNING", "horizon": h,
                "trial": trial.number, "epoch": state["epoch"], "phase": state["phase"],
                "next_batch": state["next_batch_cursor"], "total_batches": total,
                "global_step": state["global_step"], "best_macro_rmse": stop.best,
                "updated_utc": datetime.now(timezone.utc).isoformat(), "test": "SEALED"})

        while state["phase"] != "Done":
            if should_stop():
                save("phase_boundary"); run.status("PAUSED", "Restart with resume")
                return None
            if state["phase"] == "Training":
                for b in range(state["next_batch_cursor"], total):
                    if should_stop():
                        save("phase_boundary"); run.status("PAUSED", "Restart with resume")
                        return None
                    started = time.perf_counter()
                    x, y = data.batch(h, "Training", b*batch, min((b+1)*batch, n))
                    loss, norm = optimizer_step(model, optimizer,
                        torch.from_numpy(x).to("cuda:0"), torch.from_numpy(y).to("cuda:0"),
                        clip_norm=params["clip_norm"])
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter()-started
                    state["global_step"] += 1
                    state["next_batch_cursor"] = b+1
                    state["loss_sum"] += loss*len(x)
                    state["loss_count"] += len(x)
                    state["train_work_seconds"] += elapsed
                    clock.advance(elapsed)
                    if b == 0 or clock.elapsed >= config()["save_interval_work_seconds"] or b+1 == total:
                        save("after_optimizer_step")
                    if b == 0 or (b+1) % 100 == 0 or b+1 == total:
                        print(f"M1 h={h} trial={trial.number} epoch={state['epoch']} TRAIN {b+1}/{total} loss={loss:.6g} grad={norm:.6g}", flush=True)
                if state["loss_count"] != n: raise RuntimeError("Not all Training samples consumed")
                state["phase"] = "Validation"
                save("phase_boundary")
            if state["phase"] == "Validation":
                epoch = state["epoch"]
                metric = validate(data, h, model, run, epoch, batch)
                if metric is None:
                    save("phase_boundary"); run.status("PAUSED", "Validation chunks resumable")
                    return None
                score = metric["macro_rmse"]
                decision = stop.update(epoch, score)
                state["history"].append({"epoch": epoch, "train_scaled_mse": state["loss_sum"]/n,
                    "validation_macro_rmse": score, "best_macro_rmse": stop.best,
                    "patience": stop.stale, "meaningful": decision["meaningful"]})
                if decision["save_best"]: state["best_model"] = copy.deepcopy(model.state_dict())
                trial.report(score, step=epoch)
                pruned = epoch >= 10 and not decision["stop"] and trial.should_prune()
                done = decision["stop"] or pruned
                state["phase"] = "Done" if done else "Training"
                if not done:
                    state["epoch"] += 1
                    state["next_batch_cursor"] = 0
                    state["loss_sum"], state["loss_count"] = 0., 0
                save("phase_boundary")
                reconcile_best(run, state)
                write(run.path / "history.json", state["history"])
                print(f"EPOCH_COMPLETE M1 h={h} trial={trial.number} epoch={epoch} macro_rmse={score:.8g} best={stop.best:.8g} patience={stop.stale} pruned={pruned} stopped={decision['stop']}", flush=True)
                if done:
                    result = {"status": "PRUNED" if pruned else "COMPLETE", "horizon": h,
                        "trial": trial.number, "params": params, "epochs": stop.completed,
                        "best_epoch": stop.best_epoch, "best_validation_macro_rmse": stop.best,
                        "training_samples_per_epoch": n,
                        "validation_samples_per_epoch": len(data.indices[h]["Validation"]),
                        "train_work_seconds": state["train_work_seconds"],
                        "last_checkpoint_sha256": sha256_file(run.path / "last.checkpoint"),
                        "best_checkpoint_sha256": sha256_file(run.path / "best.checkpoint"),
                        "test": "SEALED"}
                    write(run.path / "result.json", result)
                    run.status("COMPLETE", result["status"])
                    return result
        raise RuntimeError("Trial reached invalid phase")


def completed_stop(study):
    stop = HPOStop()
    for t in study.get_trials(deepcopy=False):
        if t.state == optuna.trial.TrialState.COMPLETE:
            stop.update(str(t.number), "COMPLETE", t.value)
    return stop


def write_study_status(study, h, active=None):
    stop = completed_stop(study)
    trials = study.get_trials(deepcopy=False)
    write(OUT / f"h{h:02d}/status.json", {"horizon": h,
        "status": "COMPLETE" if stop.stopped else ("PAUSED" if should_stop() else "RUNNING"),
        "completed": len(stop.completed_ids), "failed": sum(t.state == optuna.trial.TrialState.FAIL for t in trials),
        "pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in trials),
        "best_macro_rmse": stop.best, "stale_completed": stop.stale,
        "active_trial": active, "test": "SEALED"})
    if stop.stopped:
        ranked = sorted((t for t in trials if t.state == optuna.trial.TrialState.COMPLETE),
                        key=lambda t: (float(t.value), t.number))
        top = [{"rank": i+1, "trial": t.number, "validation_macro_rmse": float(t.value),
                "params": params_from_frozen(t),
                "best_checkpoint": f"trials/t{t.number:05d}/best.checkpoint"}
               for i, t in enumerate(ranked[:3])]
        write(OUT / f"h{h:02d}/top3.json", {"status": "STAGE8_COMPLETE", "horizon": h,
            "completed_trials": len(stop.completed_ids), "stale_completed": stop.stale,
            "rank_rule": "strict numeric Macro-RMSE ascending; exact tie: lower trial number",
            "top3": top, "test": "SEALED"})
    return stop


def run_horizon(data, h):
    study = study_for(h)
    while True:
        stop = write_study_status(study, h)
        if stop.stopped: return
        if should_stop(): return
        running = [t for t in study.get_trials(deepcopy=False) if t.state == optuna.trial.TrialState.RUNNING]
        if len(running) > 1: raise RuntimeError("Multiple running trials in a single-worker study")
        if running:
            frozen = running[0]
            trial = optuna.trial.Trial(study, frozen._trial_id)
            params = params_from_frozen(frozen)
        else:
            # Re-seed per trial number, making new sampling independent of process restarts.
            next_number = len(study.get_trials(deepcopy=False))
            study.sampler = optuna.samplers.TPESampler(
                seed=config()["sampler_seed_base"] + 1000*h + next_number,
                n_startup_trials=10, multivariate=False, constant_liar=False)
            trial = study.ask()
            params = suggest(trial)
        write_study_status(study, h, active=trial.number)
        print(f"TRIAL_START M1 h={h} trial={trial.number} params={params}", flush=True)
        try:
            result = train_trial(data, h, trial, params)
            if result is None: return
            if result["status"] == "COMPLETE":
                study.tell(trial, result["best_validation_macro_rmse"])
            else:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            print(f"TRIAL_{result['status']} M1 h={h} trial={trial.number} best={result['best_validation_macro_rmse']:.8g}", flush=True)
            torch.cuda.empty_cache()
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            write(OUT / f"h{h:02d}/error.json", {"horizon": h, "trial": trial.number,
                "error": repr(exc), "test": "SEALED"})
            # Preserve a RUNNING trial and its last checkpoint for inspection/recovery.
            raise


def run_queue(resume=False):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    c = config()
    data = Data()
    queue = RunState(OUT / "queue", spec(data, 1, 0, {"queue": True}, phase="checks"))
    with queue.lock():
        if resume and (OUT / "STOP_REQUESTED.json").exists():
            (OUT / "STOP_REQUESTED.json").rename(OUT / f"stop_resumed_{time.time_ns()}.json")
        queue.status("RUNNING", "M1 Stage8 sequential horizon queue")
        try:
            for h in c["horizons"]:
                if should_stop():
                    queue.status("PAUSED", "Explicit safe stop")
                    return
                write(OUT / "queue_status.json", {"status": "RUNNING", "horizon": h,
                    "pid": os.getpid(), "test": "SEALED"})
                run_horizon(data, h)
                if should_stop():
                    queue.status("PAUSED", "Explicit safe stop")
                    return
            queue.status("COMPLETE", "All horizon studies satisfy Stage8 HPO stop")
            write(OUT / "queue_status.json", {"status": "STAGE8_M1_COMPLETE", "test": "SEALED"})
        except BaseException as exc:
            queue.status("FAILED", repr(exc))
            write(OUT / "queue_status.json", {"status": "FAILED", "error": repr(exc), "test": "SEALED"})
            raise


def check():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    epoch_stop = EpochStop()
    for epoch in range(1, 12):
        decision = epoch_stop.update(epoch, 1.0)
        if decision["stop"] != (epoch == 11):
            raise RuntimeError("v2 epoch stop boundary failed")
    hpo_stop = HPOStop()
    for number in range(20):
        ended = hpo_stop.update(str(number), "COMPLETE", 1.0)
        if ended != (number == 19):
            raise RuntimeError("v2 HPO stop boundary failed")
    data = Data()
    for h in config()["horizons"]:
        for split in ("Training", "Validation"):
            n = len(data.indices[h][split])
            if n == 0 or len(np.unique(data.indices[h][split][:, 0])) != 19:
                raise RuntimeError("Incomplete full-data station coverage")
            x, y = data.batch(h, split, 0, 2)
            if x.shape != (2, 24, 6) or y.shape != (2, 1):
                raise RuntimeError("Wrong full-data batch shape")
        print(f"DATA_PASS h={h} Training={len(data.indices[h]['Training'])} Validation={len(data.indices[h]['Validation'])}", flush=True)
    seed_everything(config()["training_seed"])
    model = DeepLSTM().to("cuda:0")
    opt = torch.optim.AdamW(model.parameters())
    x, y = data.batch(1, "Training", 0, 2)
    loss, norm = optimizer_step(model, opt, torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda(), clip_norm=1.0)
    if not math.isfinite(loss) or not math.isfinite(norm): raise RuntimeError("Pilot step failed")
    write(OUT / "preflight.json", {"status": "PASS", "code_sha256": source_hash(),
        "data_manifest_sha256": sha256_file(OUT / "data/manifest.json"),
        "environment": environment(), "test": "SEALED"})
    print("M1_STAGE8_PREFLIGHT_PASS", flush=True)


def main():
    for suffix in ("tmp", "cache", "cache/cuda"):
        (OUT / suffix).mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "run", "resume", "status", "stop"))
    args = parser.parse_args()
    if args.command == "status":
        path = OUT / "queue_status.json"
        print(read(path) if path.exists() else "not started")
        return
    if args.command == "stop":
        write(OUT / "STOP_REQUESTED.json", {"requested_utc": datetime.now(timezone.utc).isoformat()})
        print("Stop requested at next safe boundary")
        return
    if args.command == "check": check(); return
    preflight = read(OUT / "preflight.json")
    if preflight["status"] != "PASS" or preflight["code_sha256"] != source_hash():
        raise RuntimeError("Run current Stage8 preflight first")
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    run_queue(resume=args.command == "resume")


if __name__ == "__main__": main()
