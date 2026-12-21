"""Stage 10: verify and promote the selected M1 Stage 9 checkpoints.

This does not train, refit on Validation, or read Test. Stage 9 remains the
authoritative source; Stage 10 makes checked, immutable evaluation copies.
"""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DL = HERE.parent
OUT = HERE / "finaltrain_outputs"
for key, suffix in (("TMP", "tmp"), ("TEMP", "tmp"), ("TMPDIR", "tmp"),
                    ("XDG_CACHE_HOME", "cache"), ("CUDA_CACHE_PATH", "cache/cuda")):
    os.environ[key] = str(OUT / suffix)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(DL / "00_Common"))

import torch
from Nakdong_DL_ApprovedRuntime import EpochStop, PROTOCOL
from Nakdong_DL_RunState import (CHECKPOINT_MAGIC, _atomic_bytes, _unpack,
                                 canonical_bytes, sha256_file)
from M1_DeepLSTM import DeepLSTM
import M1_Confirm as confirm

# M1-owned adapter reads Kalman/Raw and the verified M1 Stage8 indices.
from M1_Optimize_Data import Data
for key, suffix in (("TMP", "tmp"), ("TEMP", "tmp"), ("TMPDIR", "tmp"),
                    ("XDG_CACHE_HOME", "cache"), ("CUDA_CACHE_PATH", "cache/cuda")):
    os.environ[key] = str(OUT / suffix)

HORIZONS = (1, 6, 12, 24)
SEEDS = (20261012, 20261013, 20261014, 20261015, 20261016)
STAGE9 = HERE / "confirm_outputs"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def immutable(path: Path, payload: bytes) -> None:
    """An identical rerun is allowed, but differing existing output is not."""
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError(f"Stage 10 output outside M1/finaltrain_outputs: {path}")
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Existing Stage 10 artifact differs: {path}")
        return
    _atomic_bytes(path, payload)


def checkpoint(path: Path, kind: str, manifest_sha256: str) -> dict:
    packed = _unpack(CHECKPOINT_MAGIC, path.read_bytes())
    envelope = torch.load(io.BytesIO(packed), map_location="cpu", weights_only=False)
    if (envelope.get("manifest_sha256") != manifest_sha256
            or envelope.get("kind") != kind
            or envelope.get("safe_boundary") not in
            {"after_optimizer_step", "epoch_start", "phase_boundary"}):
        raise RuntimeError(f"Checkpoint identity or safe boundary differs: {path}")
    return envelope["state"]


def require_same_weights(first: dict, second: dict) -> None:
    if first.keys() != second.keys():
        raise RuntimeError("Best and last-best parameter names differ")
    for name in first:
        if not torch.is_tensor(first[name]) or not torch.equal(first[name], second[name]):
            raise RuntimeError(f"Best and last-best weights differ: {name}")


def selected_configuration() -> tuple[dict, dict]:
    queue = read(STAGE9 / "queue_status.json")
    summary = read(STAGE9 / "selection_summary.json")
    if (queue.get("status") != "STAGE9_M1_COMPLETE"
            or len(queue.get("completed", [])) != 60 or queue.get("total") != 60
            or queue.get("test") != "SEALED"
            or summary.get("status") != "STAGE9_M1_COMPLETE"
            or summary.get("completed_runs") != 60
            or summary.get("queue_order") != "seed_then_horizon_then_rank"
            or summary.get("test") != "SEALED"
            or set(summary.get("horizons", {})) != {str(h) for h in HORIZONS}):
        raise RuntimeError("Stage 9 is not fully complete and Test-sealed")
    if len({(v["horizon"], v["rank"], v["seed"]) for v in queue["completed"]}) != 60:
        raise RuntimeError("Stage 9 queue contains duplicate results")
    if {(v["horizon"], v["rank"], v["seed"]) for v in queue["completed"]} != {
            (h, rank, seed) for h in HORIZONS for rank in (1, 2, 3) for seed in SEEDS}:
        raise RuntimeError("Stage 9 queue does not cover the expected grid")
    top3 = confirm.selected_top3()
    chosen = {}
    for h in HORIZONS:
        record = read(STAGE9 / f"selection_h{h:02d}.json")
        if record != summary["horizons"][str(h)]:
            raise RuntimeError(f"Stage 9 selection summary differs: h={h}")
        candidates = record["candidates"]
        if (record["status"] != "STAGE9_HORIZON_COMPLETE"
                or record["test"] != "SEALED" or record["horizon"] != h
                or len(candidates) != 3 or {c["rank"] for c in candidates} != {1, 2, 3}):
            raise RuntimeError(f"Stage 9 selection invalid: h={h}")
        ranked = sorted(candidates, key=lambda c: (c["mean_macro_rmse"],
            c["sample_sd_macro_rmse"], c["parameter_count"],
            c["total_train_work_seconds"], c["rank"]))
        best = ranked[0]
        top_entry = top3[h]["entries"][best["rank"]-1]
        if (best["rank"] != record["selected_rank"]
                or best["params"] != record["selected_params"]
                or best["mean_macro_rmse"] != record["selected_mean_macro_rmse"]
                or best["params"] != top_entry["params"]
                or best["hpo_trial"] != top_entry["trial"]
                or set(best["seed_scores"]) != {str(s) for s in SEEDS}
                or statistics.mean(best["seed_scores"].values()) != best["mean_macro_rmse"]):
            raise RuntimeError(f"Stage 9 chosen configuration differs: h={h}")
        chosen[h] = best
    return chosen, top3


def check_run(data: Data, h: int, seed: int, selected: dict, top3: dict) -> dict:
    rank = selected["rank"]
    source = STAGE9 / f"runs/s{seed}_h{h:02d}_r{rank}"
    manifest_path = source / "run_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = sha256_file(manifest_path)
    expected = confirm.spec(data, h, rank, seed, selected["params"],
                            top3["top3_sha256"]).as_dict()
    # Training ran in WSL; Stage 10 may perform the fresh CUDA reload on the
    # host. Keep the recorded Stage 9 environment, while checking all inputs,
    # configuration and source fingerprints against their current values.
    expected["environment"] = read(manifest_path)["environment"]
    if manifest_bytes != canonical_bytes(expected):
        raise RuntimeError(f"Stage 9 run manifest/current source mismatch: h={h} seed={seed}")
    status = read(source / "status.json")
    result = read(source / "result.json")
    if (status.get("status") != "COMPLETE"
            or status.get("manifest_sha256") != manifest_sha256
            or status.get("run_id") != expected["model"] + f"_h{h:02d}_s{seed}_confirm_r{rank}_training"
            or result.get("status") != "COMPLETE" or result.get("test") != "SEALED"
            or result.get("horizon") != h or result.get("seed") != seed
            or result.get("rank") != rank or result.get("params") != selected["params"]
            or result.get("hpo_trial") != selected["hpo_trial"]
            or result.get("top3_sha256") != top3["top3_sha256"]
            or result.get("best_validation_macro_rmse") != selected["seed_scores"][str(seed)]
            or result.get("training_samples_per_epoch") != len(data.indices[h]["Training"])
            or result.get("validation_samples_per_epoch") != len(data.indices[h]["Validation"])):
        raise RuntimeError(f"Stage 9 run incomplete or incompatible: h={h} seed={seed}")

    digests = {}
    states = {}
    for kind in ("best", "last"):
        path = source / f"{kind}.checkpoint"
        digest = sha256_file(path)
        if digest != result[f"{kind}_checkpoint_sha256"]:
            raise RuntimeError(f"Stage 9 checkpoint digest mismatch: h={h} seed={seed} {kind}")
        digests[kind] = digest
        states[kind] = checkpoint(path, kind, manifest_sha256)
    best, last = states["best"], states["last"]
    stop = EpochStop(**last["early_stop"])
    history = last["history"]
    if (last["phase"] != "Done" or not stop.stopped
            or stop.completed != result["epochs"] or len(history) != stop.completed
            or best["best_epoch"] != last["best_epoch"] != result["best_epoch"]
            or best["validation_macro_rmse"] != last["best_rmse"]
            or best["validation_macro_rmse"] != result["best_validation_macro_rmse"]
            or not math.isfinite(best["validation_macro_rmse"])
            or min(row["validation_macro_rmse"] for row in history) != best["validation_macro_rmse"]):
        raise RuntimeError(f"Stage 9 best epoch/score/stop mismatch: h={h} seed={seed}")
    if read(source / "history.json") != history:
        raise RuntimeError(f"Stage 9 history differs from checkpoint: h={h} seed={seed}")
    require_same_weights(best["model"], last["best_model"])

    # This process is independent of Stage 9; the final model is initialized
    # anew and its state_dict is loaded strictly, with no optimizer update.
    ids = data.indices[h]["Validation"]
    # Probe beginning, middle and end of the station-time ordered Validation index.
    probe = sorted(set((0, len(ids) // 2, len(ids) - 1)))
    x, _ = data.batch_rows(ids[probe], h)
    if x.shape != (len(probe), 24, 6):
        raise RuntimeError("Stage 10 Validation probe has wrong shape")
    predictions = []
    for _ in range(2):
        model = DeepLSTM(input_dim=6, hidden_dim=int(selected["params"]["hidden_dim"]),
                         num_layers=int(selected["params"]["num_layers"]),
                         dropout=float(selected["params"]["dropout"])).to("cuda:0")
        current = model.state_dict()
        if current.keys() != best["model"].keys():
            raise RuntimeError("Stage 10 model parameter names changed")
        for name, value in best["model"].items():
            if (not torch.is_tensor(value) or value.dtype != torch.float32
                    or current[name].dtype != value.dtype or current[name].shape != value.shape):
                raise RuntimeError(f"Stage 10 parameter shape/dtype changed: {name}")
        model.load_state_dict(best["model"], strict=True)
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(x).to("cuda:0")).detach().cpu()
        if pred.shape != (len(probe), 1) or not torch.isfinite(pred).all():
            raise RuntimeError("Stage 10 reloaded prediction invalid")
        predictions.append(pred)
        del model
    max_diff = float((predictions[0] - predictions[1]).abs().max())
    if not torch.allclose(predictions[0], predictions[1], atol=1e-7, rtol=1e-6):
        raise RuntimeError(f"Stage 10 reload prediction differs: h={h} seed={seed}")

    destination = OUT / f"h{h:02d}_s{seed}"
    for kind in ("best", "last"):
        immutable(destination / f"{kind}.checkpoint", (source / f"{kind}.checkpoint").read_bytes())
        if sha256_file(destination / f"{kind}.checkpoint") != digests[kind]:
            raise RuntimeError("Promoted checkpoint digest differs")
    record = {"status": "STAGE10_VERIFIED", "model": "M1", "horizon": h,
        "seed": seed, "selected_rank": rank, "selected_params": selected["params"],
        "training_only_weights": True, "validation_only_checkpoint_selection": True,
        "train_plus_validation_refit": False, "test": "SEALED",
        "source_run": str(source.relative_to(HERE)).replace("\\", "/"),
        "source_run_manifest_sha256": manifest_sha256,
        "source_result_sha256": sha256_file(source / "result.json"),
        "checkpoint_sha256": digests, "best_epoch": best["best_epoch"],
        "completed_epochs": result["epochs"],
        "best_validation_macro_rmse": best["validation_macro_rmse"],
        "training_samples_per_epoch": result["training_samples_per_epoch"],
        "validation_samples_per_epoch": result["validation_samples_per_epoch"],
        "fresh_process_strict_reload": True, "prediction_reloads": 2,
        "validation_probe_rows": len(probe),
        "prediction_max_abs_difference": max_diff,
        "source_confirm_code_sha256": expected["fingerprints"]["model_code_sha256"],
        "source_protocol_sha256": expected["fingerprints"]["protocol_sha256"],
        "source_scaler_sha256": expected["fingerprints"]["scaler_sha256"],
        "source_common_index_sha256": expected["fingerprints"]["common_index_sha256"],
        "source_feature_order_sha256": expected["fingerprints"]["feature_order_sha256"],
        "stage9_selection_summary_sha256": sha256_file(STAGE9 / "selection_summary.json")}
    immutable(destination / "manifest.json", canonical_bytes(record))
    return record


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 10 strict reload requires CUDA")
    if confirm.config()["seeds"] != list(SEEDS):
        raise RuntimeError("Stage 9 seed policy changed")
    chosen, top3 = selected_configuration()
    data = Data()
    if data.manifest["status"] != "PASS" or data.manifest["test"] != "SEALED":
        raise RuntimeError("Prepared Training/Validation data not verified")
    records = []
    for h in HORIZONS:
        for seed in SEEDS:
            record = check_run(data, h, seed, chosen[h], top3[h])
            records.append(record)
            print(f"M1_STAGE10_PASS h={h} seed={seed} rank={record['selected_rank']} "
                  f"best_epoch={record['best_epoch']} "
                  f"validation_macro_rmse={record['best_validation_macro_rmse']:.8f}", flush=True)
    summary = {"status": "STAGE10_M1_COMPLETE", "model": "M1", "test": "SEALED",
        "horizons": list(HORIZONS), "seeds": list(SEEDS), "runs": records,
        "run_count": len(records), "stage10_code_sha256": sha256_file(Path(__file__)),
        "stage9_selection_summary_sha256": sha256_file(STAGE9 / "selection_summary.json"),
        "stage9_config_sha256": sha256_file(confirm.CONFIG),
        "protocol_sha256": sha256_file(PROTOCOL)}
    immutable(OUT / "summary.json", canonical_bytes(summary))
    print("M1_STAGE10_COMPLETE: 20 selected checkpoints verified; Test SEALED", flush=True)


if __name__ == "__main__":
    main()

