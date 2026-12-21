"""Stage 10: verify and promote M2's completed Stage-9 checkpoints.

No optimizer step, Training+Validation refit, or Test access occurs here.
All writes are immutable copies and manifests within M2/finaltrain_outputs.
"""
from __future__ import annotations

import io
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import M2_Confirm as confirm
import M2_Confirm_Data as d
import numpy as np
import torch
from Nakdong_DL_RunState import CHECKPOINT_MAGIC, _atomic_bytes, _unpack


HERE = Path(__file__).resolve().parent
OUT = HERE / "finaltrain_outputs"
SEED = 20261012
HORIZONS = (1, 6, 12, 24)
DESIGN = HERE.parent / "Nakdong_DL_2x2_Detailed_Execution_Stages_v3.md"


def immutable(path: Path, payload: bytes) -> None:
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise RuntimeError(f"Stage-10 write outside M2 outputs: {path}")
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Existing immutable artifact differs: {path}")
    else:
        _atomic_bytes(path, payload)


def checkpoint_state(path: Path, kind: str, manifest_hash: str) -> dict:
    packed = _unpack(CHECKPOINT_MAGIC, path.read_bytes())
    envelope = torch.load(io.BytesIO(packed), map_location="cpu", weights_only=False)
    if (envelope.get("manifest_sha256") != manifest_hash
            or envelope.get("kind") != kind
            or envelope.get("safe_boundary") not in
            {"after_optimizer_step", "epoch_start", "phase_boundary"}):
        raise RuntimeError(f"Checkpoint identity or boundary mismatch: {path}")
    return envelope["state"]


def historical_alignment() -> dict:
    # Preserve Stage-9 provenance. The already-approved v3 seed amendment is
    # the only allowed difference from the original pre-Stage-7 alignment.
    alignment = d.pilot_data.verify_alignment()
    if alignment["historical_drift"] != [DESIGN.relative_to(d.ROOT).as_posix()]:
        raise RuntimeError("Unexpected historical alignment drift")
    if d.sha256_file(DESIGN) != alignment["current_design_sha256"]:
        raise RuntimeError("Approved design changed")
    if "M2는 1개의 시드" not in DESIGN.read_text(encoding="utf-8"):
        raise RuntimeError("Approved M2 single-seed decision missing")
    return alignment


def verify_engine() -> str:
    release = d.read(d.rt.ENGINE / "RELEASE_MANIFEST.json")
    if release["release_status"] != "LOCKED_VERIFIED":
        raise RuntimeError("FastQLSTM final engine is not locked")
    for relative, entry in release["distribution_files"].items():
        path = (d.rt.ENGINE / relative).resolve()
        if not path.is_relative_to(d.rt.ENGINE.resolve()) or d.sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"FastQLSTM final engine changed: {relative}")
    return release["final_tree_sha256"]


def check_run(data: d.Data, horizon: int, engine_hash: str) -> dict:
    source = d.OUT / "runs" / f"h{horizon:02d}_s{SEED}"
    manifest_path = source / "run_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = d.sha256_bytes(manifest_bytes)
    expected_spec = confirm.spec_for(data, horizon, SEED).as_dict()
    if manifest_bytes != d.canonical_bytes(expected_spec):
        raise RuntimeError(f"Stage-9 run manifest/source mismatch: h={horizon}")
    if expected_spec["fingerprints"]["qlstm_engine_sha256"] != engine_hash:
        raise RuntimeError("Training engine fingerprint changed")

    status, result = d.read(source / "status.json"), d.read(source / "result.json")
    if (status.get("status") != "COMPLETE"
            or status.get("manifest_sha256") != manifest_hash
            or status.get("run_id") != f"M2_h{horizon:02d}_s{SEED}_confirm_training"
            or result.get("status") != "CONFIRM_COMPLETE"
            or result.get("converged") is not True
            or result.get("horizon") != horizon or result.get("seed") != SEED
            or result.get("test") != "SEALED"):
        raise RuntimeError(f"Stage-9 run not complete and Test-sealed: h={horizon}")
    if (result["training_samples_per_epoch"] != len(data.indices[horizon]["Training"])
            or result["validation_samples_per_epoch"] != len(data.indices[horizon]["Validation"])):
        raise RuntimeError(f"Sample coverage mismatch: h={horizon}")

    digests, states = {}, {}
    for kind in ("best", "last"):
        path = source / f"{kind}.checkpoint"
        digests[kind] = d.sha256_file(path)
        if digests[kind] != result["checkpoint_sha256"][kind]:
            raise RuntimeError(f"Stage-9 checkpoint digest mismatch: h={horizon} {kind}")
        states[kind] = checkpoint_state(path, kind, manifest_hash)
    best, last = states["best"], states["last"]
    stop = d.rt.EpochStop(**last["early_stop"])
    history = last["history"]
    if (last["phase"] != "Done" or not stop.stopped
            or stop.completed != result["epochs"] or len(history) != stop.completed
            or best["best_epoch"] != last["best_epoch"] != result["best_epoch"]
            or best["validation_macro_rmse"] != last["best_rmse"]
            or best["validation_macro_rmse"] != result["best_validation_macro_rmse"]
            or min(row["validation_macro_rmse"] for row in history) != best["validation_macro_rmse"]):
        raise RuntimeError(f"Early stop, best epoch, or score mismatch: h={horizon}")
    if best["model"].keys() != last["best_model"].keys():
        raise RuntimeError("Best/last parameter names differ")
    for name, value in best["model"].items():
        if not torch.is_tensor(value) or not torch.equal(value, last["best_model"][name]):
            raise RuntimeError(f"Best weights differ from last state: {name}")

    ids = data.indices[horizon]["Validation"]
    # Include at least two stations and an origin at/after the 24-hour mark.
    chosen = sorted(set((0, int(np.flatnonzero(ids[:, 0] > 0)[0]),
                         int(np.flatnonzero(ids[:, 1] >= 24)[0]))))
    x, _ = data.batch_rows(ids[chosen], horizon)
    if x.shape != (len(chosen), 24, 6):
        raise RuntimeError("Unexpected M2 Validation input shape")
    tx = torch.from_numpy(x).to("cuda:0")
    predictions = []
    for _ in range(2):
        model = d.rt.initialize_final_engine("M2", SEED, purpose="unit_checks", device="cuda:0")
        current = model.state_dict()
        if current.keys() != best["model"].keys():
            raise RuntimeError("Final engine state_dict keys changed")
        for name, value in best["model"].items():
            if (value.dtype != torch.float32 or current[name].dtype != value.dtype
                    or current[name].shape != value.shape):
                raise RuntimeError(f"Final engine parameter dtype/shape changed: {name}")
        model.load_state_dict(best["model"], strict=True)
        model.eval()
        with torch.no_grad():
            pred = model(tx).detach().cpu()
        if pred.shape != (len(chosen), 1) or not torch.isfinite(pred).all():
            raise RuntimeError("Invalid reloaded prediction")
        predictions.append(pred)
        del model
    max_diff = float((predictions[0] - predictions[1]).abs().max())
    if not torch.allclose(predictions[0], predictions[1], atol=1e-7, rtol=1e-6):
        raise RuntimeError(f"Repeated reload predictions differ: h={horizon}")

    destination = OUT / f"h{horizon:02d}_s{SEED}"
    for kind in ("best", "last"):
        immutable(destination / f"{kind}.checkpoint", (source / f"{kind}.checkpoint").read_bytes())
        if d.sha256_file(destination / f"{kind}.checkpoint") != digests[kind]:
            raise RuntimeError(f"Promoted checkpoint digest mismatch: h={horizon} {kind}")
    record = {
        "status": "STAGE10_VERIFIED", "model": "M2", "horizon": horizon, "seed": SEED,
        "training_only_weights": True, "validation_only_checkpoint_selection": True,
        "train_plus_validation_refit": False, "test": "SEALED",
        "source_run": str(source.relative_to(HERE)),
        "source_run_manifest_sha256": manifest_hash,
        "source_result_sha256": d.sha256_file(source / "result.json"),
        "checkpoint_sha256": digests,
        "best_epoch": best["best_epoch"], "completed_epochs": result["epochs"],
        "best_validation_macro_rmse": best["validation_macro_rmse"],
        "training_samples_per_epoch": result["training_samples_per_epoch"],
        "validation_samples_per_epoch": result["validation_samples_per_epoch"],
        "fresh_process_strict_reload": True, "prediction_reloads": 2,
        "validation_probe_rows": len(chosen), "prediction_max_abs_difference": max_diff,
        "source_confirm_code_sha256": expected_spec["fingerprints"]["model_code_sha256"],
        "final_engine_sha256": engine_hash,
    }
    immutable(destination / "manifest.json", d.canonical_bytes(record))
    return record


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("M2 Stage-10 strict reload requires the Stage-9 CUDA environment")
    if d.config()["seeds"] != [SEED]:
        raise RuntimeError("M2 Stage-9 seed policy changed")
    alignment = historical_alignment()
    engine_hash = verify_engine()
    data = d.Data()
    if data.manifest["status"] != "PASS" or data.manifest["test"] != "SEALED":
        raise RuntimeError("M2 prepared data not verified and Test-sealed")
    queue = d.read(d.OUT / "queue_status.json")
    expected = [{"horizon": h, "seed": SEED} for h in HORIZONS]
    if (queue.get("status") != "CONFIRM_ALL_COMPLETE" or queue.get("test") != "SEALED"
            or queue.get("complete") != expected):
        raise RuntimeError("M2 Stage-9 four-run queue not complete")
    records = []
    for horizon in HORIZONS:
        record = check_run(data, horizon, engine_hash)
        records.append(record)
        print(f"M2_STAGE10_PASS h={horizon} seed={SEED} "
              f"best_epoch={record['best_epoch']} "
              f"validation_macro_rmse={record['best_validation_macro_rmse']:.8f}", flush=True)
    summary = {
        "status": "STAGE10_COMPLETE", "model": "M2", "horizons": list(HORIZONS),
        "seeds": [SEED], "runs": records, "test": "SEALED",
        "stage9_queue_sha256": d.sha256_file(d.OUT / "queue_status.json"),
        "stage9_config_sha256": d.sha256_file(d.CONFIG),
        "stage9_data_manifest_sha256": d.sha256_file(d.OUT / "data/manifest.json"),
        "design_sha256": d.sha256_file(DESIGN),
        "stage10_code_sha256": d.sha256_file(Path(__file__)),
        "historical_alignment_proof": alignment,
        "final_engine_sha256": engine_hash,
        "training_performed_in_stage10": False,
    }
    immutable(OUT / "summary.json", d.canonical_bytes(summary))
    print("M2_STAGE10_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
