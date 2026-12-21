"""Stage9 M2 full-data sequential Confirm with transactional resume.

Separate explicit Stage9 configuration; Stage7 contracts remain unchanged.
No Test mode, HPO, maximum scientific epoch or Train+Validation weight fitting.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import signal
import sys
import time

from M2_Confirm_Data import (HERE, COMMON, OUT, CONFIG, Data, config, prepare, read,
    write, code_hashes, verify_prerequisites, sha256_file, sha256_bytes, canonical_bytes, rt)
import numpy as np
import torch
from Nakdong_DL_RunState import RunSpec, RunState, _atomic_bytes
from Nakdong_DL_Metrics import sample_key

STOP_REQUESTED = False


class SaveClock(rt.SaveClock):
    def advance(self, seconds, *, epoch_end=False):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid elapsed work seconds")
        self.elapsed += seconds
        return epoch_end or self.elapsed >= 300


def restore_training(state, model, optimizer):
    stop, old_clock = rt.restore_training(state, model, optimizer)
    return stop, SaveClock(elapsed=old_clock.elapsed)


def inside(path):
    path = Path(path).resolve()
    if not path.is_relative_to(OUT.resolve()):
        raise ValueError("M2 Confirm path outside its own outputs")
    return path


def request_stop(*_):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def stop_requested(): return STOP_REQUESTED or (OUT/"STOP_REQUESTED.json").exists()


def environment():
    return {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}


def authorize(data, h, seed):
    c = config()
    if h not in c["horizons"] or seed not in c["seeds"]: raise ValueError("Unapproved horizon/seed")
    verify_prerequisites()
    if data.manifest["status"] != "PASS": raise RuntimeError("Full data prerequisite")


def spec_for(data, h, seed, mode="confirm", phase="training", *, validation_epoch=None, validation_model=None):
    c = config()
    if phase == "validation" and (type(validation_epoch) is not int or validation_epoch < 1 or not validation_model):
        raise ValueError("Validation chunks require an epoch and model-weight fingerprint")
    release = read(rt.ENGINE/"RELEASE_MANIFEST.json")
    fp = {"source_excel_sha256": {name: data.base["proof"]["source_sha256"][name] for name in ("Kalman", "Raw")},
          "common_index_sha256": data.index["output_files"][str(h)]["sha256"],
          "scaler_sha256": data.base["proof"]["historical_scaler_sha256"],
          "feature_order_sha256": data.manifest["feature_order_sha256"],
          "protocol_sha256": rt.PROTOCOL_REVIEWED_SHA256,
          "model_code_sha256": sha256_bytes(canonical_bytes(code_hashes())),
          "qlstm_engine_sha256": release["final_tree_sha256"]}
    return RunSpec("M2", h, seed, "confirm" if mode == "confirm" else "confirm_drill", phase, fp,
        {"confirm_config_sha256": sha256_file(CONFIG), "alignment_sha256": data.manifest["alignment"]["alignment_sha256"],
         "data_manifest_sha256": sha256_file(OUT/"data/manifest.json"),
         "mode": mode, "batch": c["batch_size"], "shuffle": False, "drop_last": False,
         "validation_epoch": validation_epoch, "validation_model_sha256": validation_model,
         "lr": c["lr"], "clip_norm": c["clip_norm"], "epoch_stop": c["epoch_stop"],
         "diagnostic_cycles": 2 if mode == "drill" else None,
         "diagnostic_index_sha256": sha256_bytes(canonical_bytes({s: a.tolist() for s, a in data.indices[h].items()})) if mode == "drill" else None}, environment())


def train_one(data, h, seed, directory, *, mode="confirm", fault="none"):
    if mode not in {"confirm", "drill"}: raise ValueError("Unsupported execution mode")
    authorize(data, h, seed)
    c = config(); batch = c["batch_size"]
    execution_hash = sha256_bytes(canonical_bytes(code_hashes()))
    if mode == "confirm":
        checked = read(OUT/"checks/latest.json")
        if checked["status"] != "PASS" or checked["code_sha256"] != execution_hash or checked["environment"] != environment():
            raise RuntimeError("Runner/environment differs from recovery verification")
    # Guarded Stage9 entry reuses the verified constructor, not Pilot weights.
    model = rt.initialize_final_engine("M2", seed, purpose="unit_checks", device="cuda:0")
    optimizer = torch.optim.Adam(model.parameters(), lr=c["lr"])
    run = RunState(inside(directory), spec_for(data, h, seed, mode))
    n = len(data.indices[h]["Training"]); total = (n+batch-1)//batch
    order = {"policy": "common_index_station_time_order", "count": n, "batch": batch,
             "mode": mode, "index_sha256": data.index["output_files"][str(h)]["sha256"]}
    with run.lock():
        if (run.path/"result.json").exists():
            result = read(run.path/"result.json")
            state, _ = run.load_checkpoint("last", allow_previous=False)
            best, _ = run.load_checkpoint("best", allow_previous=False)
            if state["phase"] != "Done" or (mode == "confirm" and not rt.EpochStop(**state["early_stop"]).stopped):
                raise RuntimeError("Completion does not match checkpoint")
            if result["best_epoch"] != best["best_epoch"]: raise RuntimeError("Best checkpoint mismatch")
            print(f"ALREADY_COMPLETE h={h} seed={seed}", flush=True); return True
        if (run.path/"last.checkpoint").exists():
            state, restored = run.load_checkpoint("last")
            stop, clock = restore_training(state, model, optimizer)
            if state["epoch_order"] != order: raise RuntimeError("Resume order mismatch")
            rt.reconcile_best(run, state)
            print(f"RESUME h={h} seed={seed} {restored} epoch={state['epoch']} phase={state['phase']} next_batch={state['next_batch_cursor']}", flush=True)
        else:
            stop, clock = rt.EpochStop(), SaveClock()
            state = rt.snapshot_training(model, optimizer, stop=stop, clock=clock, epoch_order=order,
                cursor=0, epoch=1, global_step=0, loss_sum=0., loss_count=0, phase="Training")
            state.update(history=[], train_work_seconds=0., invocation_work_seconds=0., peak_allocated=0)
            run.save_checkpoint("last", state, safe_boundary="epoch_start")
        torch.cuda.reset_peak_memory_stats()
        def save(boundary):
            if sha256_bytes(canonical_bytes(code_hashes())) != execution_hash:
                raise RuntimeError("Source/config changed during execution; do not mix checkpoints")
            clock.saved()
            state["peak_allocated"] = max(state["peak_allocated"], torch.cuda.max_memory_allocated())
            state.update(rt.snapshot_training(model, optimizer, stop=stop, clock=clock, epoch_order=order,
                cursor=state["next_batch_cursor"], epoch=state["epoch"], global_step=state["global_step"],
                loss_sum=state["loss_sum"], loss_count=state["loss_count"], phase=state["phase"], best_model=state["best_model"]))
            run.save_checkpoint("last", state, safe_boundary=boundary)
            write(run.path/"checkpoint_progress.json", {"epoch": state["epoch"], "phase": state["phase"],
                "next_batch": state["next_batch_cursor"], "global_step": state["global_step"], "saved_at_utc": str(datetime.now(timezone.utc))})

        def progress(**fields):
            record = {"model": "M2", "horizon": h, "seed": seed, "mode": mode, "epoch": state["epoch"],
                "phase": state["phase"], "global_step": state["global_step"], "best_epoch": stop.best_epoch,
                "best_validation_macro_rmse": stop.best, "patience": stop.stale, "test": "SEALED",
                "updated_at_utc": str(datetime.now(timezone.utc)), **fields}
            write(run.path/"progress.json", record)
            if mode == "confirm": write(OUT/"progress.json", record)

        def pause():
            save("phase_boundary"); run.status("PAUSED", "Safe-boundary stop; restart same command")
            progress(status="PAUSED"); return False

        def kill():
            write(run.path/"fault.json", {"fault": fault, "phase": state["phase"], "step": state["global_step"]})
            os.kill(os.getpid(), signal.SIGKILL)

        run.status("RUNNING", "Stage9 full-data Confirm" if mode == "confirm" else "Bounded same-runner recovery drill")
        metas = data.metadata(h, "Validation")
        keys = [(m["Station"], m["Origin_Time"], m["Target_Time"], h, seed) for m in metas]
        try:
            while state["phase"] != "Done":
                if stop_requested(): return pause()
                if state["phase"] == "Training":
                    for b in range(state["next_batch_cursor"], total):
                        if stop_requested(): return pause()
                        started = time.perf_counter()
                        x, y = data.batch(h, "Training", b*batch, min((b+1)*batch, n))
                        tx, ty = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()
                        loss, norm = rt.optimizer_step(model, optimizer, tx, ty, clip_norm=c["clip_norm"])
                        torch.cuda.synchronize(); elapsed = time.perf_counter()-started
                        state["global_step"] += 1; state["next_batch_cursor"] = b+1
                        state["loss_sum"] += loss*len(x); state["loss_count"] += len(x)
                        state["train_work_seconds"] += elapsed
                        due = clock.advance(elapsed)
                        if mode == "drill" and fault == "after_step" and state["global_step"] == 2: kill()
                        if b == 0 or due or b+1 == total or mode == "drill": save("after_optimizer_step")
                        if b == 0 or (b+1)%50 == 0 or b+1 == total:
                            progress(status="RUNNING", batch=b+1, total_batches=total, samples=state["loss_count"],
                                     latest_loss=loss, gradient_norm=norm, last_step_seconds=elapsed)
                            print(f"M2 h={h} seed={seed} epoch={state['epoch']} TRAIN {b+1}/{total} loss={loss:.6g}", flush=True)
                    if state["loss_count"] != n: raise ValueError("Not all eligible Training samples consumed")
                    state["phase"] = "Validation"; save("phase_boundary")
                if state["phase"] == "Validation":
                    epoch = state["epoch"]
                    model_hash = sha256_bytes(canonical_bytes({name: {
                        "dtype": str(value.dtype), "shape": list(value.shape), "values": value.detach().cpu().tolist()}
                        for name, value in model.state_dict().items()}))
                    vr = RunState(run.path/f"validation_e{epoch:04d}", spec_for(data, h, seed, mode, "validation",
                                  validation_epoch=epoch, validation_model=model_hash))
                    with vr.lock():
                        chunks = rt.SealedChunks(vr, "Validation", keys, batch)
                        completed = chunks.completed_indices(); model.eval()
                        for b in range(chunks.n_chunks):
                            if stop_requested(): return pause()
                            if b in completed: continue
                            start, end = b*batch, min((b+1)*batch, len(metas))
                            x, y = data.batch(h, "Validation", start, end)
                            with torch.no_grad(): pred = model(torch.from_numpy(x).cuda()).cpu().numpy()
                            rows = rt.prediction_records(metas[start:end], y, pred, horizon=h, seed=seed,
                                      scaler=data.prep["scalers"]["target_by_horizon"][str(h)])
                            chunks.save_chunk(b, [{"key": sample_key(r), "y_true": r["y_true"], "y_pred": r["y_pred"]} for r in rows])
                            if mode == "drill" and fault == "validation_chunk" and epoch == 1 and b == 0: kill()
                            if b == 0 or (b+1)%50 == 0 or b+1 == chunks.n_chunks:
                                progress(status="RUNNING", batch=b+1, total_batches=chunks.n_chunks, reused_chunks=len(completed))
                                print(f"M2 h={h} seed={seed} epoch={epoch} VALIDATION {b+1}/{chunks.n_chunks}", flush=True)
                        normalized = chunks.collect_complete()
                        records = [{"Station": r["key"][0], "Origin_Time": r["key"][1], "Target_Time": r["key"][2],
                                    "Horizon": h, "Seed": seed, "Split": "Validation", "y_true": r["y_true"], "y_pred": r["y_pred"]}
                                   for r in normalized]
                        metrics = rt.validation_metrics(records, data.stations, horizon=h, seed=seed, expected_keys=keys)
                        write(vr.path/"metrics.json", metrics); vr.status("COMPLETE")
                    decision = stop.update(epoch, metrics["macro_rmse"])
                    state["history"].append({"epoch": epoch, "training_samples": n, "validation_samples": len(metas),
                         "training_scaled_mse": state["loss_sum"]/n, "validation_macro_rmse": metrics["macro_rmse"],
                         "best_epoch": stop.best_epoch, "patience": stop.stale, "meaningful": decision["meaningful"]})
                    if decision["save_best"]: state["best_model"] = copy.deepcopy(model.state_dict())
                    done = decision["stop"] if mode == "confirm" else epoch == 2
                    state["phase"] = "Done" if done else "Training"
                    if not done:
                        state["epoch"] += 1; state["next_batch_cursor"] = 0
                        state["loss_sum"], state["loss_count"] = 0., 0
                    # Last is authoritative; regenerate best on resume if killed between saves.
                    save("phase_boundary")
                    if mode == "drill" and fault == "last_before_best" and epoch == 1: kill()
                    rt.reconcile_best(run, state)
                    write(run.path/"history.json", state["history"])
                    print(f"EPOCH_COMPLETE h={h} seed={seed} epoch={epoch} macro_rmse={metrics['macro_rmse']:.8g} best={stop.best:.8g} patience={stop.stale} stop={done}", flush=True)
                    progress(status="RUNNING" if not done else "COMPLETE")
            rt.reconcile_best(run, state)
            best, _ = run.load_checkpoint("best", allow_previous=False)
            model.load_state_dict(best["model"], strict=True)
            write(run.path/"result.json", {"status": "CONFIRM_COMPLETE" if mode == "confirm" else "DRILL_COMPLETE",
                "horizon": h, "seed": seed, "epochs": stop.completed, "best_epoch": stop.best_epoch,
                "best_validation_macro_rmse": stop.best, "converged": mode == "confirm" and stop.stopped,
                "training_samples_per_epoch": n, "validation_samples_per_epoch": len(metas),
                "train_work_seconds": state["train_work_seconds"], "peak_torch_allocated_mib": state["peak_allocated"]/1024**2,
                "checkpoint_sha256": {k: sha256_file(run.path/f"{k}.checkpoint") for k in ("best", "last")}, "test": "SEALED"})
            run.status("COMPLETE", "Early-stop rule satisfied" if mode == "confirm" else "Diagnostic only")
            return True
        except BaseException as exc:
            # Do not commit potentially non-finite/partly updated in-memory weights.
            run.status("FAILED", repr(exc)); progress(status="FAILED", error=repr(exc)); raise


def run_queue(*, clear_stop=False):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    verify_prerequisites()
    check = read(OUT/"checks/latest.json")
    expected = sha256_bytes(canonical_bytes(code_hashes()))
    if check["status"] != "PASS" or check["code_sha256"] != expected:
        raise RuntimeError("Current Confirm runner has not passed recovery checks")
    if check["data_manifest_sha256"] != sha256_file(OUT/"data/manifest.json"):
        raise RuntimeError("Data contract differs from recovery verification")
    # OS lock released on crash; distinct from an active process heartbeat.
    data = Data()
    queue = RunState(OUT/"queue", spec_for(data, 1, config()["seeds"][0], phase="checks"))
    with queue.lock():
        # Never clear another active process's pending stop request. Acquire the
        # exclusive queue lock first, then acknowledge an explicit resume.
        if clear_stop and (OUT/"STOP_REQUESTED.json").exists():
            (OUT/"STOP_REQUESTED.json").rename(OUT/f"stop_resumed_{time.time_ns()}.json")
        queue.status("RUNNING")
        complete = []
        try:
            for h in config()["horizons"]:
                for seed in config()["seeds"]:
                    if stop_requested():
                        queue.status("PAUSED"); write(OUT/"queue_status.json", {"status": "PAUSED", "complete": complete, "test": "SEALED"}); return
                    write(OUT/"queue_status.json", {"status": "RUNNING", "active": {"horizon": h, "seed": seed},
                        "complete": complete, "total": 4, "pid": os.getpid(), "test": "SEALED"})
                    if not train_one(data, h, seed, OUT/f"runs/h{h:02d}_s{seed}"):
                        queue.status("PAUSED"); write(OUT/"queue_status.json", {"status": "PAUSED", "complete": complete, "test": "SEALED"}); return
                    complete.append({"horizon": h, "seed": seed})
                    torch.cuda.empty_cache()
            queue.status("COMPLETE")
            write(OUT/"queue_status.json", {"status": "CONFIRM_ALL_COMPLETE", "complete": complete, "test": "SEALED"})
        except BaseException as exc:
            queue.status("FAILED", repr(exc))
            write(OUT/"queue_status.json", {"status": "FAILED", "complete": complete, "error": repr(exc), "test": "SEALED"})
            raise


def main():
    for suffix in ("tmp", "cache", "cache/cuda", "cache/matplotlib"):
        inside(OUT/suffix).mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "run", "status", "stop", "resume"))
    args = parser.parse_args()
    if args.command == "prepare": prepare(); return
    if args.command == "status":
        for name in ("queue_status.json", "progress.json"):
            print(name, read(OUT/name) if (OUT/name).exists() else "not started")
        return
    if args.command == "stop":
        write(OUT/"STOP_REQUESTED.json", {"requested_at": str(datetime.now(timezone.utc))}); print("Stop requested at next safe boundary"); return
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    try: run_queue(clear_stop=args.command == "resume")
    except BaseException as exc:
        # A competing invocation must not overwrite the active queue's status.
        print(f"CONFIRM_ERROR {exc!r}", file=sys.stderr, flush=True); raise


if __name__ == "__main__": main()
