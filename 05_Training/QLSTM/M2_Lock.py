"""Stage 11: immutable, model-only lock of M2's approved four runs.

This verifies historical Stage 7/9/10 evidence without importing training
code, reading Test rows, or changing any source checkpoint. Only M2/lock_outputs
is written; READY_FOR_TEST here is not the joint Test release.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


HERE = Path(__file__).resolve().parent
DL = HERE.parent
ROOT = DL.parent
COMMON = DL / "00_Common"
CONFIRM = HERE / "confirm_outputs"
FINAL = HERE / "finaltrain_outputs"
OUT = HERE / "lock_outputs"
BASE_PROTOCOL = DL / "Nakdong_DL_2x2_Protocol.md"
DESIGN = DL / "Nakdong_DL_2x2_Detailed_Execution_Stages_v3.md"
AMENDMENT = DL / "Nakdong_DL_2x2_Seed_Policy_Amendment_20261021.md"
CLARIFICATION = DL / "Nakdong_DL_2x2_Detailed_Execution_Stages_v3_Approved_Clarifications_20261102.md"
ALIGNMENT = COMMON / "execution_alignment_outputs/current.json"
HORIZONS = (1, 6, 12, 24)
SEED = 20261012
CONFIRM_SOURCES = ("M2_Confirm.py", "M2_Confirm_Data.py", "M2_Confirm_Checks.py",
                   "M2_Confirm_Config.json", "run_m2_confirm.ps1", "run_m2_confirm_wsl.sh")


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def immutable(path: Path, payload: bytes) -> None:
    require(path.resolve().is_relative_to(OUT.resolve()),
            f"Stage-11 write outside M2/lock_outputs: {path}")
    if path.exists():
        require(path.read_bytes() == payload, f"Locked output changed: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        require(tmp.read_bytes() == payload, "Temporary lock output changed")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def check_historical_alignment() -> dict:
    record = read(ALIGNMENT)
    require(record["status"] == "READY_FOR_STAGE7_PILOT"
            and record["test"] == "SEALED"
            and record["final_training_enabled"] is False,
            "Historical Common alignment or Test state changed")
    design_key = DESIGN.relative_to(ROOT).as_posix()
    require(design_key in record["files"], "Historical design fingerprint missing")
    changed = []
    for relative, old_sha in record["files"].items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT.resolve()) and path.is_file(),
                f"Historical input missing/outside workspace: {relative}")
        if digest(path) != old_sha:
            changed.append(relative)
    require(changed == [design_key], f"Unexpected Common fingerprint drift: {changed}")
    return {"alignment_sha256": digest(ALIGNMENT),
            "historical_design_sha256": record["files"][design_key],
            "current_design_sha256": digest(DESIGN), "only_design_changed": True}


def check_protocol() -> dict:
    text = AMENDMENT.read_text(encoding="utf-8")
    design = DESIGN.read_text(encoding="utf-8")
    clarification = CLARIFICATION.read_text(encoding="utf-8")
    for phrase in ("| M2 | `20261012` |", "공통 시드 `20261012`", "Test를 열기 전에"):
        require(phrase in text, f"Seed amendment incomplete: {phrase}")
    require("M2는 1개의 시드" in design,
            "Current design lacks the one-seed approval")
    for phrase in ("M2도 Kalman 6변수 입력으로 별도 Pilot·학습·검증을 수행한다",
                   "기존 모델의 가중치를 M2에 복사하지 않는다",
                   "M2는 8단계 HPO를 하지 않는다"):
        require(phrase in clarification, f"M2 independence rule missing: {phrase}")
    return {"base_protocol_sha256": digest(BASE_PROTOCOL),
            "amendment_sha256": digest(AMENDMENT),
            "clarification_sha256": digest(CLARIFICATION),
            "design_sha256": digest(DESIGN), "effective_m2_seeds": [SEED]}


def check_pilot() -> dict:
    pointer = read(HERE / "pilot_outputs/latest_suite.json")
    run = (HERE / "pilot_outputs" / pointer["relative_directory"]).resolve()
    require(run.is_relative_to((HERE / "pilot_outputs").resolve()),
            "M2 Pilot path outside M2")
    result_path, audit_path = run / "result.json", run / "postrun_audit.json"
    result, audit = read(result_path), read(audit_path)
    require(digest(result_path) == pointer["result_sha256"]
            and result["status"] == "STAGE7_M2_PASS"
            and result["test"] == "SEALED" and len(result["cases"]) == 4
            and len(result["recovery"]) == 2
            and audit["status"] == "PASS"
            and audit["source_result_sha256"] == digest(result_path),
            "Stage-7 M2 Pilot/audit evidence invalid")
    return {"pilot_result_sha256": digest(result_path),
            "pilot_audit_sha256": digest(audit_path)}


def check_engine() -> tuple[dict, Path]:
    engine = ROOT / "05_1_FastQLSTM/99_FINAL_FAST_ENGINE"
    release = read(engine / "RELEASE_MANIFEST.json")
    require(release["release_status"] == "LOCKED_VERIFIED",
            "Final FastQLSTM engine not locked")
    for relative, entry in release["distribution_files"].items():
        path = (engine / relative).resolve()
        require(path.is_relative_to(engine.resolve()) and digest(path) == entry["sha256"],
                f"Final FastQLSTM engine changed: {relative}")
    return release, engine


def check_peer_sample_definition(horizon: int, index_sha: str, train_n: int,
                                 val_n: int) -> dict:
    peers = {}
    for model in ("M1",):
        path = DL / model / "lock_outputs/manifest.json"
        require(path.is_file(), "Missing paired DeepLSTM lock")
        peer = read(path)
        require(peer.get("status") == "READY_FOR_TEST"
                and peer.get("test") == "SEALED"
                and peer.get("global_test_release") is False,
                f"Peer lock state invalid: {model}")
        matches = [r for r in peer["runs"] if r["horizon"] == horizon]
        require(matches, f"Peer horizon absent: {model} h={horizon}")
        for row in matches:
            require(row["common_index_sha256"] == index_sha
                    and row["training_samples"] == train_n
                    and row["validation_samples"] == val_n,
                    f"Peer sample definition differs: {model} h={horizon}")
        peers[model] = digest(path)
    return peers


def main() -> None:
    alignment = check_historical_alignment()
    protocol = check_protocol()
    pilot = check_pilot()
    require(not (HERE / "evaluation_outputs").exists(),
            "M2 Test output already present")
    queue = read(CONFIRM / "queue_status.json")
    require(queue.get("status") == "CONFIRM_ALL_COMPLETE"
            and queue.get("test") == "SEALED"
            and queue.get("complete") == [{"horizon": h, "seed": SEED} for h in HORIZONS],
            "Stage-9 M2 queue incomplete, duplicated, or Test-open")

    stage10 = read(FINAL / "summary.json")
    require(stage10["status"] == "STAGE10_COMPLETE"
            and stage10["model"] == "M2" and stage10["horizons"] == list(HORIZONS)
            and stage10["seeds"] == [SEED] and stage10["test"] == "SEALED"
            and stage10["training_performed_in_stage10"] is False,
            "Stage-10 four-horizon one-seed evidence missing")
    require(stage10["design_sha256"] == protocol["design_sha256"]
            and stage10["stage10_code_sha256"] == digest(HERE / "M2_FinalTrain.py")
            and stage10["stage9_config_sha256"] == digest(HERE / "M2_Confirm_Config.json")
            and stage10["historical_alignment_proof"]["alignment_sha256"] == alignment["alignment_sha256"]
            and stage10["historical_alignment_proof"]["current_design_sha256"] == protocol["design_sha256"]
            and stage10["historical_alignment_proof"]["historical_design_sha256"] == alignment["historical_design_sha256"]
            and stage10["stage9_queue_sha256"] == digest(CONFIRM / "queue_status.json")
            and stage10["stage9_data_manifest_sha256"] == digest(CONFIRM / "data/manifest.json"),
            "Stage-10 provenance changed")
    expected_dirs = {f"h{h:02d}_s{SEED}" for h in HORIZONS}
    actual_dirs = {p.name for p in FINAL.iterdir() if p.is_dir() and p.name.startswith("h")}
    require(actual_dirs == expected_dirs,
            f"Stage-10 horizon/seed directory mismatch: {actual_dirs}")

    cfg = read(HERE / "M2_Confirm_Config.json")
    require(cfg["model"] == "M2" and cfg["test"] == "SEALED"
            and cfg["horizons"] == list(HORIZONS) and cfg["seeds"] == [SEED]
            and cfg["sample_policy"] == "all_eligible_Kalman24x6_and_future_Raw_per_horizon"
            and cfg["lookback"] == 24 and cfg["input_dim"] == 6
            and cfg["n_qubits"] == 4 and cfg["circuit_depth"] == 1
            and cfg["hidden_dim"] == 4 and cfg["entanglement_offsets"] == [1],
            "Stage-9 M2 model/sample settings changed")
    model_code_sha = hashlib.sha256(canonical({name: digest(HERE / name)
                                                for name in CONFIRM_SOURCES})).hexdigest()
    prepared_path = CONFIRM / "data/manifest.json"
    prepared = read(prepared_path)
    require(prepared["status"] == "PASS" and prepared["model"] == "M2"
            and prepared["test"] == "SEALED"
            and prepared["pilot_windows_bitwise_equal"] == 4104
            and prepared["feature_order_sha256"] == hashlib.sha256(
                canonical(read(COMMON / "preprocessing_outputs/preprocessing_manifest.json")
                          ["feature_order"]["kalman_6"])).hexdigest(),
            "Stage-9 M2 prepared data proof invalid")
    base_cache = COMMON / "prestage7_d_outputs/data/manifest.json"
    base = read(base_cache)
    require(prepared["base_cache_sha256"] == digest(base_cache)
            and base["status"] == "PASS" and len(base["stations"]) == 19,
            "Common station cache changed")
    index_path = COMMON / "common_index_outputs/common_index_manifest.json"
    index = read(index_path)
    prep_path = COMMON / "preprocessing_outputs/preprocessing_manifest.json"
    require(prepared["proof"]["index_manifest_sha256"] == digest(index_path)
            and prepared["proof"]["historical_scaler_sha256"] == digest(prep_path),
            "Common index or scaler fingerprint changed")
    release, _ = check_engine()
    require(stage10["final_engine_sha256"] == release["final_tree_sha256"],
            "Stage-10 engine fingerprint changed")

    excel_sha = {name: base["proof"]["source_sha256"][name]
                 for name in ("Kalman", "Raw")}
    excel_paths = {"Kalman": ROOT / "01_Kalman/Nakdong/Nakdong_Kalman.xlsx",
                   "Raw": ROOT / "01_Kalman/Nakdong/Nakdong_Raw.xlsx"}
    for name, path in excel_paths.items():
        require(digest(path) == excel_sha[name], f"Source workbook changed: {name}")

    stage10_runs = {(r["horizon"], r["seed"]): r for r in stage10["runs"]}
    require(len(stage10["runs"]) == 4
            and set(stage10_runs) == {(h, SEED) for h in HORIZONS},
            "Stage-10 horizon/seed missing or duplicated")
    rows, peers = [], {}
    for h in HORIZONS:
        name = f"h{h:02d}_s{SEED}"
        source, final = CONFIRM / "runs" / name, FINAL / name
        result, status = read(source / "result.json"), read(source / "status.json")
        source_manifest = source / "run_manifest.json"
        spec, confirmed = read(source_manifest), read(final / "manifest.json")
        require(confirmed == stage10_runs[(h, SEED)]
                and confirmed["status"] == "STAGE10_VERIFIED"
                and confirmed["fresh_process_strict_reload"] is True
                and confirmed["training_only_weights"] is True
                and confirmed["validation_only_checkpoint_selection"] is True
                and confirmed["train_plus_validation_refit"] is False
                and confirmed["test"] == "SEALED"
                and confirmed["prediction_max_abs_difference"] == 0,
                f"Stage-10 M2 verification invalid: {name}")
        require(spec["model"] == "M2" and spec["horizon"] == h
                and spec["seed"] == SEED and spec["variant"] == "confirm"
                and spec["phase"] == "training"
                and spec["hyperparameters"]["mode"] == "confirm"
                and spec["hyperparameters"]["confirm_config_sha256"] == digest(HERE / "M2_Confirm_Config.json")
                and spec["hyperparameters"]["alignment_sha256"] == alignment["alignment_sha256"]
                and spec["hyperparameters"]["data_manifest_sha256"] == digest(prepared_path),
                f"Stage-9 M2 spec/config differs: {name}")
        fp = spec["fingerprints"]
        common_index = COMMON / f"common_index_outputs/common_index_h{h:02d}_train_validation.csv.gz"
        index_file = CONFIRM / f"data/indices_h{h:02d}.npz"
        require(digest(index_file) == prepared["files"][index_file.name]
                and digest(common_index) == index["output_files"][str(h)]["sha256"]
                and fp["common_index_sha256"] == digest(common_index)
                and fp["scaler_sha256"] == digest(prep_path)
                and fp["feature_order_sha256"] == prepared["feature_order_sha256"]
                and fp["protocol_sha256"] == protocol["base_protocol_sha256"]
                and fp["model_code_sha256"] == model_code_sha
                and fp["qlstm_engine_sha256"] == release["final_tree_sha256"]
                and fp["source_excel_sha256"] == excel_sha,
                f"M2 data/scaler/engine/code lineage mismatch: {name}")
        counts = prepared["counts"][str(h)]
        train_n, val_n = counts["Training"], counts["Validation"]
        require(result["training_samples_per_epoch"] == train_n == index["counts"][str(h)]["Training"]
                and result["validation_samples_per_epoch"] == val_n == index["counts"][str(h)]["Validation"],
                f"Common sample count mismatch: {name}")
        peers[str(h)] = check_peer_sample_definition(h, fp["common_index_sha256"], train_n, val_n)
        require(status["status"] == "COMPLETE"
                and status["manifest_sha256"] == digest(source_manifest)
                and result["status"] == "CONFIRM_COMPLETE"
                and result["converged"] is True and result["test"] == "SEALED"
                and result["horizon"] == h and result["seed"] == SEED
                and confirmed["source_run_manifest_sha256"] == digest(source_manifest)
                and confirmed["source_result_sha256"] == digest(source / "result.json")
                and confirmed["best_epoch"] == result["best_epoch"]
                and math.isclose(confirmed["best_validation_macro_rmse"],
                                 result["best_validation_macro_rmse"], rel_tol=0, abs_tol=0),
                f"Stage-9 M2 result or selected epoch changed: {name}")
        checkpoint_sha = {}
        for kind in ("best", "last"):
            source_sha = digest(source / f"{kind}.checkpoint")
            final_sha = digest(final / f"{kind}.checkpoint")
            require(source_sha == final_sha == result["checkpoint_sha256"][kind]
                    == confirmed["checkpoint_sha256"][kind],
                    f"M2 checkpoint bytes differ: {name} {kind}")
            checkpoint_sha[kind] = final_sha
        rows.append({"horizon": h, "seed": SEED,
                     "best_epoch": result["best_epoch"],
                     "validation_macro_rmse": result["best_validation_macro_rmse"],
                     "training_samples": train_n, "validation_samples": val_n,
                     "common_index_sha256": fp["common_index_sha256"],
                     "source_run_manifest_sha256": digest(source_manifest),
                     "finaltrain_manifest_sha256": digest(final / "manifest.json"),
                     "checkpoint_sha256": checkpoint_sha})

    manifest = {
        "status": "READY_FOR_TEST", "scope": "M2_MODEL_ONLY",
        "global_test_release": False, "test": "SEALED", "model": "M2",
        "seeds": [SEED], "horizons": list(HORIZONS),
        "source_and_engine_read_only": True, "training_performed_in_stage11": False,
        "sample_policy": cfg["sample_policy"], "lookback": 24, "input_dim": 6,
        "protocol": protocol, "historical_alignment": alignment,
        "stage7": pilot, "stage9_config_sha256": digest(HERE / "M2_Confirm_Config.json"),
        "stage9_model_code_sha256": model_code_sha,
        "stage9_data_manifest_sha256": digest(prepared_path),
        "stage9_queue_sha256": digest(CONFIRM / "queue_status.json"),
        "stage10_summary_sha256": digest(FINAL / "summary.json"),
        "stage11_code_sha256": digest(Path(__file__)),
        "common_index_manifest_sha256": digest(index_path),
        "preprocessing_manifest_sha256": digest(prep_path),
        "final_engine_sha256": release["final_tree_sha256"],
        "source_excel_sha256": excel_sha, "peer_sample_checks": peers,
        "runs": rows,
        "notes": ["M2 has one approved seed; Stage 8 HPO is not applicable.",
                  "M2 is independently trained on Kalman six features.",
                  "D09 implementation and the joint Test entry gate remain separate."]}
    immutable(OUT / "manifest.json", canonical(manifest))
    print("M2_READY_FOR_TEST_MODEL_ONLY four_horizons=4 seed=20261012 global_test=SEALED")
    for row in rows:
        print(f"h={row['horizon']} best_epoch={row['best_epoch']} "
              f"validation_macro_rmse={row['validation_macro_rmse']:.8f}")


if __name__ == "__main__":
    main()
