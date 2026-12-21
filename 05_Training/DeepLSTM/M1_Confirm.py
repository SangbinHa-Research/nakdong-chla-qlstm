"""M1 Stage 9: seed-major, full-data five-seed confirmation of HPO top three."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
DL = HERE.parent
COMMON = DL / "00_Common"
OUT = HERE / "confirm_outputs"
CONFIG = HERE / "M1_Confirm_Config.json"
HPO = HERE / "optimize_v2_outputs"
sys.dont_write_bytecode = True
sys.path.insert(0, str(COMMON))
for key, suffix in (("TMP", "tmp"), ("TEMP", "tmp"), ("TMPDIR", "tmp"),
                    ("XDG_CACHE_HOME", "cache"), ("CUDA_CACHE_PATH", "cache/cuda")):
    os.environ[key] = str(OUT / suffix)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from M1_DeepLSTM import DeepLSTM
from Nakdong_DL_ApprovedRuntime import (PROTOCOL, EpochStop, SaveClock, optimizer_step,
    reconcile_best, restore_training, seed_everything, snapshot_training)
from Nakdong_DL_RunState import (RunSpec, RunState, _atomic_bytes, canonical_bytes,
    sha256_bytes, sha256_file)

# M1-owned Kalman/Raw adapter, with M1 Stage8 data artifacts only.
from M1_Optimize_Data import Data

STOP_REQUESTED = False


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(OUT.resolve()):
        raise ValueError("M1 Stage9 writes must stay in M1/confirm_outputs")
    _atomic_bytes(path, canonical_bytes(value))


def config():
    c = read(CONFIG)
    expected = {"model": "M1", "stage": 9, "test": "SEALED",
                "horizons": [1, 6, 12, 24],
                "seeds": [20261012, 20261013, 20261014, 20261015, 20261016],
                "ranks": [1, 2, 3], "queue_order": "seed_then_horizon_then_rank",
                "input_dim": 6, "lookback": 24, "shuffle": False,
                "drop_last": False, "optimizer": "AdamW",
                "loss": "Training_scaled_target_MSE",
                "metric": "19_station_original_unit_Validation_Macro_RMSE",
                "epoch_stop": {"min_epochs": 20, "patience": 20,
                               "relative_improvement": 0.001},
                "checkpoint_interval_work_seconds": 300,
                "max_concurrent_gpu_training": 1}
    for key, value in expected.items():
        if c.get(key) != value:
            raise RuntimeError(f"Unapproved Stage9 configuration: {key}")
    if c.get("selection") != ("lowest mean of 5 seed best Validation Macro-RMSE; "
                              "exact tie sample SD, parameter count, training work seconds, HPO rank"):
        raise RuntimeError("Stage9 selection rule changed")
    return c


def source_hash():
    paths = [Path(__file__), HERE / "M1_DeepLSTM.py", CONFIG,
             HERE / "run_m1_confirm_wsl.sh"]
    return sha256_bytes(canonical_bytes({p.name: sha256_file(p) for p in paths}))


def environment():
    return {"python": sys.version, "torch": torch.__version__,
            "numpy": np.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def selected_top3():
    if read(HPO / "queue_status.json") != {"status": "STAGE8_M1_COMPLETE", "test": "SEALED"}:
        raise RuntimeError("M1 Stage8 v2 is not complete")
    result = {}
    for h in config()["horizons"]:
        path = HPO / f"h{h:02d}/top3.json"
        top = read(path)
        if top["status"] != "STAGE8_COMPLETE" or top["horizon"] != h or top["test"] != "SEALED":
            raise RuntimeError("Unapproved Stage8 top3")
        if len(top["top3"]) != 3 or [x["rank"] for x in top["top3"]] != [1, 2, 3]:
            raise RuntimeError("Incomplete Stage8 top3")
        if len({x["trial"] for x in top["top3"]}) != 3:
            raise RuntimeError("Duplicate Stage8 trial")
        for entry in top["top3"]:
            params = entry["params"]
            if set(params) != {"num_layers", "hidden_dim", "dropout", "lr", "batch_size",
                               "clip_norm", "weight_decay"}:
                raise RuntimeError("Stage8 parameter schema changed")
            if not all(math.isfinite(float(x)) for x in params.values()):
                raise RuntimeError("Non-finite Stage8 parameter")
            old = HPO / f"h{h:02d}/trials/t{entry['trial']:05d}"
            old_result = read(old / "result.json")
            if (old_result["status"] != "COMPLETE" or old_result["test"] != "SEALED"
                    or old_result["params"] != params
                    or old_result["best_validation_macro_rmse"] != entry["validation_macro_rmse"]):
                raise RuntimeError("Stage8 top3 differs from completed trial")
            best = HPO / f"h{h:02d}" / entry["best_checkpoint"]
            if sha256_file(best) != old_result["best_checkpoint_sha256"]:
                raise RuntimeError("Stage8 best checkpoint changed")
        result[h] = {"top3_sha256": sha256_file(path), "entries": top["top3"]}
    return result


def spec(data, h, rank, seed, params, top3_hash, phase="training"):
    proof = data.base["proof"]
    fp = {"source_excel_sha256": {k: proof["source_sha256"][k] for k in ("Kalman", "Raw")},
          "common_index_sha256": data.index["output_files"][str(h)]["sha256"],
          "scaler_sha256": proof["historical_scaler_sha256"],
          "feature_order_sha256": data.manifest["feature_order_sha256"],
          "protocol_sha256": sha256_file(PROTOCOL),
          "model_code_sha256": source_hash(), "qlstm_engine_sha256": ""}
    return RunSpec("M1", h, seed, f"confirm_r{rank}", phase, fp,
                   {"rank": rank, "params": params, "top3_sha256": top3_hash,
                    "config_sha256": sha256_file(CONFIG), "shuffle": False,
                    "drop_last": False, "test": "SEALED"}, environment())


def model_digest(model):
    return sha256_bytes(canonical_bytes({name: {"shape": list(tensor.shape),
        "dtype": str(tensor.dtype), "values": tensor.detach().cpu().tolist()}
        for name, tensor in model.state_dict().items()}))


def should_stop():
    return STOP_REQUESTED or (OUT / "STOP_REQUESTED.json").exists()


def request_stop(*_):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def validate(data, h, rank, seed, model, run, epoch, batch):
    """Exact ordered full Validation, with compact resumable station SSE chunks."""
    ids = data.indices[h]["Validation"]
    directory = run.path / f"validation_e{epoch:04d}"
    digest = model_digest(model)
    manifest = {"epoch": epoch, "model_sha256": digest, "batch": batch,
                "index_sha256": data.index["output_files"][str(h)]["sha256"],
                "samples": len(ids), "chunks": (len(ids)+batch-1)//batch,
                "horizon": h, "rank": rank, "seed": seed, "test": "SEALED"}
    mpath = directory / "manifest.json"
    if mpath.exists():
        if read(mpath) != manifest:
            raise RuntimeError("Validation model/index differs on resume")
    else:
        write(mpath, manifest)
    mhash = sha256_file(mpath)
    counts = np.zeros(19, np.int64)
    sse = np.zeros(19, np.float64)
    model.eval()
    scale = float(data.prep["scalers"]["target_by_horizon"][str(h)]["scale"])
    for b in range(manifest["chunks"]):
        if should_stop():
            return None
        start, end = b*batch, min((b+1)*batch, len(ids))
        chunk_path = directory / f"chunk_{b:06d}.json"
        if chunk_path.exists():
            chunk = read(chunk_path)
            if (chunk["manifest_sha256"] != mhash or chunk["start"] != start
                    or chunk["end"] != end):
                raise RuntimeError("Validation chunk changed")
        else:
            x, y = data.batch(h, "Validation", start, end)
            with torch.no_grad():
                prediction = model(torch.from_numpy(x).to("cuda:0")).cpu().numpy()
            if prediction.shape != y.shape or not np.isfinite(prediction).all():
                raise RuntimeError("Invalid Validation prediction")
            residual = (prediction[:, 0].astype(np.float64)
                        - y[:, 0].astype(np.float64))*scale
            station = ids[start:end, 0]
            chunk = {"manifest_sha256": mhash, "start": start, "end": end,
                     "counts": np.bincount(station, minlength=19).tolist(),
                     "sse": np.bincount(station, weights=residual*residual,
                                         minlength=19).tolist()}
            write(chunk_path, chunk)
        count_part = np.asarray(chunk["counts"], np.int64)
        sse_part = np.asarray(chunk["sse"], np.float64)
        if (count_part.shape != (19,) or sse_part.shape != (19,)
                or count_part.sum() != end-start or (count_part < 0).any()
                or (sse_part < 0).any() or not np.isfinite(sse_part).all()):
            raise RuntimeError("Invalid Validation chunk statistics")
        counts += count_part
        sse += sse_part
        if b == 0 or (b+1) % 50 == 0 or b+1 == manifest["chunks"]:
            print(f"M1 h={h} rank={rank} seed={seed} epoch={epoch} VALIDATION {b+1}/{manifest['chunks']}", flush=True)
    if (not np.array_equal(counts, np.bincount(ids[:, 0], minlength=19))
            or (counts == 0).any()):
        raise RuntimeError("Incomplete Validation or absent station")
    station_rmse = np.sqrt(sse/counts)
    score = float(np.mean(station_rmse))
    if not math.isfinite(score):
        raise RuntimeError("Non-finite Validation Macro-RMSE")
    metric = {"macro_rmse": score,
              "station_rmse": dict(zip(data.stations, station_rmse.tolist())),
              "counts": dict(zip(data.stations, counts.tolist())),
              "samples": int(counts.sum()), "model_sha256": digest, "test": "SEALED"}
    write(directory / "metrics.json", metric)
    return metric


def train_one(data, h, rank, seed, entry, top3_hash):
    params = entry["params"]
    batch = int(params["batch_size"])
    directory = OUT / f"runs/s{seed}_h{h:02d}_r{rank}"
    run = RunState(directory, spec(data, h, rank, seed, params, top3_hash))
    n = len(data.indices[h]["Training"])
    total = (n+batch-1)//batch
    order = {"policy": "common_index_station_time_order", "shuffle": False,
             "drop_last": False, "index_sha256":
             data.index["output_files"][str(h)]["sha256"],
             "count": n, "batch": batch}
    seed_everything(seed)
    model = DeepLSTM(input_dim=6, hidden_dim=int(params["hidden_dim"]),
        num_layers=int(params["num_layers"]), dropout=float(params["dropout"])).to("cuda:0")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]),
                                  weight_decay=float(params["weight_decay"]))
    parameter_count = sum(p.numel() for p in model.parameters())
    with run.lock():
        if (run.path / "result.json").exists():
            result = read(run.path / "result.json")
            last, _ = run.load_checkpoint("last", allow_previous=False)
            best, _ = run.load_checkpoint("best", allow_previous=False)
            if (result["status"] != "COMPLETE" or last["phase"] != "Done"
                    or not EpochStop(**last["early_stop"]).stopped
                    or result["best_epoch"] != best["best_epoch"]
                    or result["best_validation_macro_rmse"] != best["validation_macro_rmse"]
                    or sha256_file(run.path / "best.checkpoint") != result["best_checkpoint_sha256"]):
                raise RuntimeError("Completed run and checkpoints disagree")
            print(f"ALREADY_COMPLETE M1 seed={seed} h={h} rank={rank}", flush=True)
            return result
        if (run.path / "last.checkpoint").exists():
            state, restored = run.load_checkpoint("last")
            stop, clock = restore_training(state, model, optimizer)
            if state["epoch_order"] != order:
                raise RuntimeError("Resume sample order changed")
            reconcile_best(run, state)
            print(f"RESUME M1 seed={seed} h={h} rank={rank} {restored} epoch={state['epoch']} phase={state['phase']} next_batch={state['next_batch_cursor']}", flush=True)
        else:
            stop, clock = EpochStop(), SaveClock()
            state = snapshot_training(model, optimizer, stop=stop, clock=clock,
                epoch_order=order, cursor=0, epoch=1, global_step=0,
                loss_sum=0., loss_count=0, phase="Training")
            state.update(history=[], train_work_seconds=0., best_model=None)
            run.save_checkpoint("last", state, safe_boundary="epoch_start")
        run.status("RUNNING", "M1 Stage9 full Training/Validation confirm")

        def save(boundary):
            if source_hash() != run.spec.fingerprints["model_code_sha256"]:
                raise RuntimeError("Stage9 source/config changed during a run")
            clock.saved()
            state.update(snapshot_training(model, optimizer, stop=stop, clock=clock,
                epoch_order=order, cursor=state["next_batch_cursor"],
                epoch=state["epoch"], global_step=state["global_step"],
                loss_sum=state["loss_sum"], loss_count=state["loss_count"],
                phase=state["phase"], best_model=state["best_model"]))
            run.save_checkpoint("last", state, safe_boundary=boundary)
            progress = {"status": "RUNNING", "horizon": h, "rank": rank, "seed": seed,
                "epoch": state["epoch"], "phase": state["phase"],
                "next_batch": state["next_batch_cursor"], "total_batches": total,
                "global_step": state["global_step"], "best_macro_rmse": stop.best,
                "updated_utc": datetime.now(timezone.utc).isoformat(), "test": "SEALED"}
            write(run.path / "progress.json", progress)
            write(OUT / "progress.json", progress)

        while state["phase"] != "Done":
            if should_stop():
                save("phase_boundary")
                run.status("PAUSED", "Restart same queue with resume")
                return None
            if state["phase"] == "Training":
                for b in range(state["next_batch_cursor"], total):
                    if should_stop():
                        save("phase_boundary")
                        run.status("PAUSED", "Restart same queue with resume")
                        return None
                    started = time.perf_counter()
                    x, y = data.batch(h, "Training", b*batch, min((b+1)*batch, n))
                    loss, norm = optimizer_step(model, optimizer,
                        torch.from_numpy(x).to("cuda:0"),
                        torch.from_numpy(y).to("cuda:0"),
                        clip_norm=float(params["clip_norm"]))
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter()-started
                    state["global_step"] += 1
                    state["next_batch_cursor"] = b+1
                    state["loss_sum"] += loss*len(x)
                    state["loss_count"] += len(x)
                    state["train_work_seconds"] += elapsed
                    clock.advance(elapsed)
                    if (b == 0 or clock.elapsed >= config()["checkpoint_interval_work_seconds"]
                            or b+1 == total):
                        save("after_optimizer_step")
                    if b == 0 or (b+1) % 100 == 0 or b+1 == total:
                        print(f"M1 seed={seed} h={h} rank={rank} epoch={state['epoch']} TRAIN {b+1}/{total} loss={loss:.6g} grad={norm:.6g}", flush=True)
                if state["loss_count"] != n:
                    raise RuntimeError("Not all eligible Training samples consumed")
                state["phase"] = "Validation"
                save("phase_boundary")
            if state["phase"] == "Validation":
                epoch = state["epoch"]
                metric = validate(data, h, rank, seed, model, run, epoch, batch)
                if metric is None:
                    save("phase_boundary")
                    run.status("PAUSED", "Validation chunks resumable")
                    return None
                score = metric["macro_rmse"]
                decision = stop.update(epoch, score)
                state["history"].append({"epoch": epoch,
                    "train_scaled_mse": state["loss_sum"]/n,
                    "validation_macro_rmse": score,
                    "best_macro_rmse": stop.best,
                    "patience": stop.stale, "meaningful": decision["meaningful"]})
                if decision["save_best"]:
                    state["best_model"] = copy.deepcopy(model.state_dict())
                done = decision["stop"]
                state["phase"] = "Done" if done else "Training"
                if not done:
                    state["epoch"] += 1
                    state["next_batch_cursor"] = 0
                    state["loss_sum"], state["loss_count"] = 0., 0
                save("phase_boundary")
                reconcile_best(run, state)
                write(run.path / "history.json", state["history"])
                print(f"EPOCH_COMPLETE M1 seed={seed} h={h} rank={rank} epoch={epoch} macro_rmse={score:.8g} best={stop.best:.8g} patience={stop.stale} stopped={done}", flush=True)
                if done:
                    result = {"status": "COMPLETE", "horizon": h, "rank": rank,
                        "hpo_trial": entry["trial"], "seed": seed, "params": params,
                        "epochs": stop.completed, "best_epoch": stop.best_epoch,
                        "best_validation_macro_rmse": stop.best,
                        "training_samples_per_epoch": n,
                        "validation_samples_per_epoch": len(data.indices[h]["Validation"]),
                        "parameter_count": parameter_count,
                        "train_work_seconds": state["train_work_seconds"],
                        "last_checkpoint_sha256": sha256_file(run.path / "last.checkpoint"),
                        "best_checkpoint_sha256": sha256_file(run.path / "best.checkpoint"),
                        "top3_sha256": top3_hash, "test": "SEALED"}
                    write(run.path / "result.json", result)
                    run.status("COMPLETE", "Stage9 20/20 stop satisfied")
                    return result
        raise RuntimeError("Run reached invalid phase")


def summarize(data, top3):
    selections = {}
    for h in config()["horizons"]:
        candidates = []
        for entry in top3[h]["entries"]:
            rank = entry["rank"]
            results = []
            for seed in config()["seeds"]:
                path = OUT / f"runs/s{seed}_h{h:02d}_r{rank}/result.json"
                result = read(path)
                if (result["status"] != "COMPLETE" or result["horizon"] != h
                        or result["rank"] != rank or result["seed"] != seed
                        or result["params"] != entry["params"]
                        or result["top3_sha256"] != top3[h]["top3_sha256"]
                        or result["test"] != "SEALED"):
                    raise RuntimeError("Incomplete or mixed Stage9 seed result")
                if sha256_file(path.parent / "best.checkpoint") != result["best_checkpoint_sha256"]:
                    raise RuntimeError("Stage9 best checkpoint changed")
                results.append(result)
            scores = [float(r["best_validation_macro_rmse"]) for r in results]
            candidate = {"horizon": h, "rank": rank, "hpo_trial": entry["trial"],
                "params": entry["params"], "seed_scores":
                {str(r["seed"]): r["best_validation_macro_rmse"] for r in results},
                "mean_macro_rmse": statistics.mean(scores),
                "sample_sd_macro_rmse": statistics.stdev(scores),
                "parameter_count": results[0]["parameter_count"],
                "total_train_work_seconds": sum(r["train_work_seconds"] for r in results),
                "best_epochs": {str(r["seed"]): r["best_epoch"] for r in results}}
            candidates.append(candidate)
        ranked = sorted(candidates, key=lambda x: (x["mean_macro_rmse"],
            x["sample_sd_macro_rmse"], x["parameter_count"],
            x["total_train_work_seconds"], x["rank"]))
        selected = {"status": "STAGE9_HORIZON_COMPLETE", "horizon": h,
            "selection_rule": config()["selection"], "candidates": candidates,
            "selected_rank": ranked[0]["rank"], "selected_params": ranked[0]["params"],
            "selected_mean_macro_rmse": ranked[0]["mean_macro_rmse"], "test": "SEALED"}
        write(OUT / f"selection_h{h:02d}.json", selected)
        selections[str(h)] = selected
    write(OUT / "selection_summary.json", {"status": "STAGE9_M1_COMPLETE",
        "horizons": selections, "completed_runs": 60, "queue_order": config()["queue_order"],
        "test": "SEALED"})


def run_queue(resume=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    c = config()
    top3 = selected_top3()
    preflight = read(OUT / "preflight.json")
    if (preflight["status"] != "PASS" or preflight["source_sha256"] != source_hash()
            or preflight["top3_sha256"] != {str(h): top3[h]["top3_sha256"] for h in c["horizons"]}):
        raise RuntimeError("Stage9 preflight differs from current code/results")
    data = Data()
    queue = RunState(OUT / "queue", spec(data, 1, 1, c["seeds"][0],
        {"queue": True}, top3[1]["top3_sha256"], phase="checks"))
    with queue.lock():
        if resume and (OUT / "STOP_REQUESTED.json").exists():
            (OUT / "STOP_REQUESTED.json").rename(OUT / f"stop_resumed_{time.time_ns()}.json")
        queue.status("RUNNING", "Stage9 seed-major queue")
        completed = []
        try:
            for seed in c["seeds"]:
                for h in c["horizons"]:
                    for rank in c["ranks"]:
                        if should_stop():
                            queue.status("PAUSED", "Explicit safe stop")
                            write(OUT / "queue_status.json", {"status": "PAUSED",
                                "completed": completed, "test": "SEALED"})
                            return
                        entry = top3[h]["entries"][rank-1]
                        write(OUT / "queue_status.json", {"status": "RUNNING",
                            "active": {"seed": seed, "horizon": h, "rank": rank},
                            "completed": completed, "total": 60, "pid": os.getpid(),
                            "test": "SEALED"})
                        result = train_one(data, h, rank, seed, entry, top3[h]["top3_sha256"])
                        if result is None:
                            queue.status("PAUSED", "Active run safely checkpointed")
                            write(OUT / "queue_status.json", {"status": "PAUSED",
                                "active": {"seed": seed, "horizon": h, "rank": rank},
                                "completed": completed, "test": "SEALED"})
                            return
                        completed.append({"seed": seed, "horizon": h, "rank": rank})
                        torch.cuda.empty_cache()
            if len(completed) != 60:
                raise RuntimeError("Incomplete Stage9 queue")
            summarize(data, top3)
            queue.status("COMPLETE", "All 60 seed-major runs and selections complete")
            write(OUT / "queue_status.json", {"status": "STAGE9_M1_COMPLETE",
                "completed": completed, "total": 60, "test": "SEALED"})
        except BaseException as exc:
            queue.status("FAILED", repr(exc))
            write(OUT / "queue_status.json", {"status": "FAILED",
                "completed": completed, "error": repr(exc), "test": "SEALED"})
            raise


def check():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    c = config()
    top3 = selected_top3()
    epoch_stop = EpochStop()
    for epoch in range(1, 22):
        decision = epoch_stop.update(epoch, 1.0)
        if decision["stop"] != (epoch == 21):
            raise RuntimeError("Stage9 20/20 stop boundary failed")
    data = Data()
    for h in c["horizons"]:
        for split in ("Training", "Validation"):
            ids = data.indices[h][split]
            if len(ids) == 0 or len(np.unique(ids[:, 0])) != 19:
                raise RuntimeError("Incomplete data or station coverage")
            x, y = data.batch(h, split, 0, 2)
            if x.shape != (2, 24, 6) or y.shape != (2, 1):
                raise RuntimeError("Wrong batch shape")
        print(f"DATA_PASS h={h} Training={len(data.indices[h]['Training'])} Validation={len(data.indices[h]['Validation'])}", flush=True)
    for h in c["horizons"]:
        for entry in top3[h]["entries"]:
            p = entry["params"]
            seed_everything(c["seeds"][0])
            model = DeepLSTM(input_dim=6, hidden_dim=p["hidden_dim"],
                num_layers=p["num_layers"], dropout=p["dropout"]).to("cuda:0")
            x, y = data.batch(h, "Training", 0, 2)
            with torch.no_grad():
                pred = model(torch.from_numpy(x).to("cuda:0"))
            if pred.shape != (2, 1) or not torch.isfinite(pred).all():
                raise RuntimeError("Stage9 HPO candidate cannot run")
            torch.cuda.empty_cache()
    h, entry = 1, top3[1]["entries"][0]
    params = entry["params"]
    seed = c["seeds"][0]
    seed_everything(seed)
    model = DeepLSTM(input_dim=6, hidden_dim=params["hidden_dim"],
        num_layers=params["num_layers"], dropout=params["dropout"]).to("cuda:0")
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"],
                                  weight_decay=params["weight_decay"])
    x, y = data.batch(h, "Training", 0, 2)
    loss, norm = optimizer_step(model, optimizer, torch.from_numpy(x).to("cuda:0"),
        torch.from_numpy(y).to("cuda:0"), clip_norm=params["clip_norm"])
    if not math.isfinite(loss) or not math.isfinite(norm):
        raise RuntimeError("Stage9 optimizer step failed")
    test_run = RunState(OUT / "checks/preflight_checkpoint",
        spec(data, h, entry["rank"], seed, params, top3[h]["top3_sha256"], phase="checks"))
    with test_run.lock():
        stop, clock = EpochStop(), SaveClock()
        order = {"policy": "common_index_station_time_order", "count": 2,
                 "batch": 2, "shuffle": False, "drop_last": False}
        state = snapshot_training(model, optimizer, stop=stop, clock=clock,
            epoch_order=order, cursor=1, epoch=1, global_step=1,
            loss_sum=loss*2, loss_count=2, phase="Training")
        test_run.save_checkpoint("last", state, safe_boundary="after_optimizer_step")
        loaded, _ = test_run.load_checkpoint("last", allow_previous=False)
        if loaded["global_step"] != 1 or loaded["next_batch_cursor"] != 1:
            raise RuntimeError("Stage9 checkpoint cursor failed")
    write(OUT / "preflight.json", {"status": "PASS", "source_sha256": source_hash(),
        "config_sha256": sha256_file(CONFIG),
        "top3_sha256": {str(h): top3[h]["top3_sha256"] for h in c["horizons"]},
        "data_manifest_sha256": sha256_file(HERE / "optimize_v2_outputs/data/manifest.json"),
        "environment": environment(), "test": "SEALED"})
    print("M1_STAGE9_PREFLIGHT_PASS", flush=True)


def main():
    for suffix in ("tmp", "cache", "cache/cuda", "cache/matplotlib"):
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
    if args.command == "check":
        check()
        return
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    run_queue(resume=args.command == "resume")


if __name__ == "__main__":
    main()
