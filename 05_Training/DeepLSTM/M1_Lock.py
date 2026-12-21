"""Stage 11: audit and immutably lock M1 without training or opening Test."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

HERE = Path(__file__).resolve().parent
DL = HERE.parent
ROOT = DL.parent
COMMON = DL / "00_Common"
STAGE8 = HERE / "optimize_v2_outputs"
STAGE9 = HERE / "confirm_outputs"
STAGE10 = HERE / "finaltrain_outputs"
OUT = HERE / "lock_outputs"
PROTOCOL = DL / "Nakdong_DL_2x2_Protocol.md"
DESIGN = DL / "Nakdong_DL_2x2_Detailed_Execution_Stages_v3.md"
AMENDMENT = DL / "Nakdong_DL_2x2_Seed_Policy_Amendment_20261021.md"
CLARIFICATION = DL / "Nakdong_DL_2x2_Detailed_Execution_Stages_v3_Approved_Clarifications_20261102.md"
ALIGNMENT = COMMON / "execution_alignment_outputs/current.json"
HORIZONS = (1, 6, 12, 24)
SEEDS = (20261012, 20261013, 20261014, 20261015, 20261016)
CONFIRM_SOURCES = ("M1_Confirm.py", "M1_DeepLSTM.py",
                   "M1_Confirm_Config.json", "run_m1_confirm_wsl.sh")
EXCEL = {"Kalman": ROOT / "01_Kalman/Nakdong/Nakdong_Kalman.xlsx",
         "Raw": ROOT / "01_Kalman/Nakdong/Nakdong_Raw.xlsx"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def immutable(path: Path, payload: bytes) -> None:
    require(path.resolve().is_relative_to(OUT.resolve()), "Lock output outside M1/lock_outputs")
    if path.exists():
        require(path.read_bytes() == payload, f"Existing M1 lock differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        require(temp.read_bytes() == payload, "Temporary lock output differs")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def historical_alignment() -> dict:
    record = read(ALIGNMENT)
    require(record["status"] == "READY_FOR_STAGE7_PILOT" and record["test"] == "SEALED"
            and record["final_training_enabled"] is False,
            "Historical Common alignment/Test seal changed")
    design_key = DESIGN.relative_to(ROOT).as_posix()
    require(design_key in record["files"], "Historical design hash absent")
    changed = []
    for relative, old_hash in record["files"].items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT.resolve()) and path.is_file(),
                f"Historical Common file absent/outside workspace: {relative}")
        if digest(path) != old_hash:
            changed.append(relative)
    require(changed == [design_key], f"Unexpected Common drift: {changed}")
    return {"alignment_sha256": digest(ALIGNMENT),
            "historical_design_sha256": record["files"][design_key],
            "current_design_sha256": digest(DESIGN), "historical_drift": changed}


def policy_proof(alignment: dict) -> dict:
    amendment = AMENDMENT.read_text(encoding="utf-8")
    design = DESIGN.read_text(encoding="utf-8")
    require("| M1 | `20261012`, `20261013`, `20261014`, `20261015`, `20261016` |" in amendment,
            "M1 five-seed amendment absent")
    require("| M1 · DeepLSTM/Kalman |" in design and "Test" in design,
            "M1 design/Test policy absent")
    for seed in SEEDS:
        require(str(seed) in design, f"Design lacks M1 seed {seed}")
    return {"base_protocol_sha256": digest(PROTOCOL),
            "amendment_sha256": digest(AMENDMENT),
            "design_sha256": alignment["current_design_sha256"],
            "effective_m1_seeds": list(SEEDS)}


def pilot_proof(alignment: dict, policy: dict) -> dict:
    pilot = HERE / "pilot_outputs/runs/20261102T025253Z_551c02a3"
    result = read(pilot / "result.json")
    audit = read(pilot / "postrun_audit.json")
    require(result["status"] == "STAGE7_M1_PASS" and result["model"] == "M1"
            and result["test"] == "SEALED" and len(result["cases"]) == 20
            and result["input_shape"] == [513, 24, 6]
            and result["output_shape"] == [513, 1]
            and audit["status"] == "PASS" and audit["model"] == "M1"
            and audit["test"] == "SEALED" and audit["cases"] == 20
            and audit["recovery_predictions_exact"] is True
            and audit["source_result_sha256"] == digest(pilot / "result.json")
            and result["alignment"]["alignment_sha256"] == alignment["alignment_sha256"]
            and result["alignment"]["historical_design_sha256"] == alignment["historical_design_sha256"]
            and result["alignment"]["current_design_sha256"] == alignment["current_design_sha256"]
            and result["alignment"]["seed_policy_sha256"] == policy["amendment_sha256"],
            "M1 Pilot or recovery proof invalid")
    for name, expected in result["code_sha256"].items():
        require(digest(HERE / name) == expected, f"M1 Pilot code changed: {name}")
    return {"result_sha256": digest(pilot / "result.json"),
            "audit_sha256": digest(pilot / "postrun_audit.json"),
            "clarification_sha256": result["alignment"]["clarification_sha256"],
            "cases": 20, "recovery_predictions_exact": True}


def main() -> None:
    alignment = historical_alignment()
    policy = policy_proof(alignment)
    pilot = pilot_proof(alignment, policy)
    for name in ("evaluation_outputs", "evaluate_outputs", "test_outputs"):
        require(not (HERE / name).exists(), f"M1 Test output already exists: {name}")

    stage8 = read(STAGE8 / "queue_status.json")
    queue = read(STAGE9 / "queue_status.json")
    selection = read(STAGE9 / "selection_summary.json")
    final = read(STAGE10 / "summary.json")
    require(stage8 == {"status": "STAGE8_M1_COMPLETE", "test": "SEALED"},
            "M1 Stage8 incomplete or Test unsealed")
    require(queue["status"] == "STAGE9_M1_COMPLETE" and queue["test"] == "SEALED"
            and queue["total"] == 60 and len(queue["completed"]) == 60
            and selection["status"] == "STAGE9_M1_COMPLETE"
            and selection["completed_runs"] == 60 and selection["test"] == "SEALED",
            "M1 Stage9 incomplete or Test unsealed")
    grid = {(h, rank, seed) for h in HORIZONS for rank in (1, 2, 3) for seed in SEEDS}
    require(len(queue["completed"]) == len(grid)
            and {(r["horizon"], r["rank"], r["seed"]) for r in queue["completed"]} == grid,
            "M1 Stage9 grid incomplete or duplicated")
    require(final["status"] == "STAGE10_M1_COMPLETE" and final["model"] == "M1"
            and final["test"] == "SEALED" and final["horizons"] == list(HORIZONS)
            and final["seeds"] == list(SEEDS) and final["run_count"] == 20
            and len(final["runs"]) == 20
            and final["stage10_code_sha256"] == digest(HERE / "M1_FinalTrain.py")
            and final["stage9_config_sha256"] == digest(HERE / "M1_Confirm_Config.json")
            and final["stage9_selection_summary_sha256"] == digest(STAGE9 / "selection_summary.json")
            and final["protocol_sha256"] == policy["base_protocol_sha256"],
            "M1 Stage10 provenance invalid")
    final_by_key = {(r["horizon"], r["seed"]): r for r in final["runs"]}
    expected = {(h, seed) for h in HORIZONS for seed in SEEDS}
    require(len(final["runs"]) == len(expected) and set(final_by_key) == expected,
            "M1 Stage10 grid incomplete or duplicated")
    expected_dirs = {f"h{h:02d}_s{seed}" for h, seed in expected}
    actual_dirs = {p.name for p in STAGE10.iterdir() if p.is_dir() and p.name.startswith("h")}
    require(actual_dirs == expected_dirs, "M1 Stage10 directories differ")

    cfg = read(HERE / "M1_Confirm_Config.json")
    require(cfg["model"] == "M1" and cfg["stage"] == 9 and cfg["test"] == "SEALED"
            and cfg["horizons"] == list(HORIZONS) and cfg["seeds"] == list(SEEDS)
            and cfg["ranks"] == [1, 2, 3]
            and cfg["queue_order"] == "seed_then_horizon_then_rank"
            and cfg["lookback"] == 24 and cfg["input_dim"] == 6
            and cfg["shuffle"] is False and cfg["drop_last"] is False,
            "M1 Confirm sample/config policy changed")
    source_hash = hashlib.sha256(canonical({name: digest(HERE / name)
                                             for name in CONFIRM_SOURCES})).hexdigest()
    base_path = COMMON / "prestage7_d_outputs/data/manifest.json"
    base = read(base_path)
    prep_path = STAGE8 / "data/manifest.json"
    prep = read(prep_path)
    index_path = COMMON / "common_index_outputs/common_index_manifest.json"
    index = read(index_path)
    scaler_path = COMMON / "preprocessing_outputs/preprocessing_manifest.json"
    require(base["status"] == "PASS" and base["test"] == "NOT_PARSED"
            and len(base["stations"]) == 19
            and prep["status"] == "PASS" and prep["test"] == "SEALED"
            and prep["model"] == "M1" and index["status"] == "PASS"
            and prep["base_cache_sha256"] == digest(base_path)
            and prep["source_proof"]["historical_scaler_sha256"] == digest(scaler_path)
            and prep["source_proof"]["index_manifest_sha256"] == digest(index_path),
            "M1 Training/Validation source proof invalid")
    require(prep["source_proof"]["source_sha256"] == base["proof"]["source_sha256"],
            "M1 source lineage differs from Common")
    workbook_sha = {name: digest(path) for name, path in EXCEL.items()}
    require(all(workbook_sha[name] == base["proof"]["source_sha256"][name]
                for name in workbook_sha), "M1 Kalman/Raw workbook bytes changed")
    expected_order = read(scaler_path)["feature_order"]["kalman_6"]
    require(prep["feature_order_sha256"] == hashlib.sha256(canonical(expected_order)).hexdigest(),
            "Unexpected six-variable order")

    rows = []
    for h in HORIZONS:
        selected = read(STAGE9 / f"selection_h{h:02d}.json")
        top3_path = STAGE8 / f"h{h:02d}/top3.json"
        top3 = read(top3_path)
        require(selected == selection["horizons"][str(h)]
                and selected["status"] == "STAGE9_HORIZON_COMPLETE"
                and selected["test"] == "SEALED" and selected["horizon"] == h
                and top3["status"] == "STAGE8_COMPLETE" and top3["test"] == "SEALED"
                and top3["horizon"] == h and len(top3["top3"]) == 3,
                f"M1 selection/top3 invalid: h={h}")
        rank = selected["selected_rank"]
        chosen = next(c for c in selected["candidates"] if c["rank"] == rank)
        ranked = min(selected["candidates"], key=lambda c: (c["mean_macro_rmse"],
            c["sample_sd_macro_rmse"], c["parameter_count"],
            c["total_train_work_seconds"], c["rank"]))
        require(chosen == ranked and chosen["params"] == top3["top3"][rank - 1]["params"]
                and chosen["mean_macro_rmse"] == selected["selected_mean_macro_rmse"]
                and set(chosen["seed_scores"]) == {str(seed) for seed in SEEDS}
                and math.isclose(statistics.mean(chosen["seed_scores"].values()),
                                 chosen["mean_macro_rmse"], rel_tol=0, abs_tol=1e-12),
                f"M1 selected rank not Validation optimum: h={h}")
        common_index = COMMON / f"common_index_outputs/common_index_h{h:02d}_train_validation.csv.gz"
        prepared_index = STAGE8 / f"data/indices_h{h:02d}.npz"
        require(digest(common_index) == index["output_files"][str(h)]["sha256"]
                and digest(prepared_index) == prep["files"][prepared_index.name],
                f"M1 index bytes changed: h={h}")
        for seed in SEEDS:
            run_name = f"s{seed}_h{h:02d}_r{rank}"
            source = STAGE9 / "runs" / run_name
            final_dir = STAGE10 / f"h{h:02d}_s{seed}"
            source_manifest_path = source / "run_manifest.json"
            src = read(source_manifest_path)
            status = read(source / "status.json")
            result = read(source / "result.json")
            confirmed = read(final_dir / "manifest.json")
            require(confirmed == final_by_key[(h, seed)]
                    and confirmed["status"] == "STAGE10_VERIFIED"
                    and confirmed["fresh_process_strict_reload"] is True
                    and confirmed["prediction_max_abs_difference"] == 0.0
                    and confirmed["training_only_weights"] is True
                    and confirmed["validation_only_checkpoint_selection"] is True
                    and confirmed["train_plus_validation_refit"] is False
                    and confirmed["test"] == "SEALED", f"M1 Stage10 invalid: {run_name}")
            fp = src["fingerprints"]
            hp = src["hyperparameters"]
            require(src["model"] == "M1" and src["horizon"] == h
                    and src["seed"] == seed and src["variant"] == f"confirm_r{rank}"
                    and src["phase"] == "training" and hp["rank"] == rank
                    and hp["params"] == chosen["params"]
                    and hp["top3_sha256"] == digest(top3_path)
                    and hp["config_sha256"] == digest(HERE / "M1_Confirm_Config.json")
                    and hp["shuffle"] is False and hp["drop_last"] is False
                    and hp["test"] == "SEALED"
                    and fp["source_excel_sha256"] == workbook_sha
                    and fp["common_index_sha256"] == digest(common_index)
                    and fp["scaler_sha256"] == digest(scaler_path)
                    and fp["feature_order_sha256"] == prep["feature_order_sha256"]
                    and fp["protocol_sha256"] == policy["base_protocol_sha256"]
                    and fp["model_code_sha256"] == source_hash
                    and fp["qlstm_engine_sha256"] == "",
                    f"M1 source fingerprint changed: {run_name}")
            counts = prep["counts"][str(h)]
            require(result["training_samples_per_epoch"] == counts["Training"]
                    == index["counts"][str(h)]["Training"]
                    and result["validation_samples_per_epoch"] == counts["Validation"]
                    == index["counts"][str(h)]["Validation"]
                    and fp["common_index_sha256"] == index["output_files"][str(h)]["sha256"],
                    f"M1 sample definition differs from the common index: {run_name}")
            require(status["status"] == "COMPLETE"
                    and status["manifest_sha256"] == digest(source_manifest_path)
                    and result["status"] == "COMPLETE" and result["test"] == "SEALED"
                    and result["horizon"] == h and result["seed"] == seed
                    and result["rank"] == rank and result["params"] == chosen["params"]
                    and result["best_validation_macro_rmse"] == chosen["seed_scores"][str(seed)]
                    and confirmed["source_run_manifest_sha256"] == digest(source_manifest_path)
                    and confirmed["source_result_sha256"] == digest(source / "result.json")
                    and confirmed["best_epoch"] == result["best_epoch"]
                    and confirmed["best_validation_macro_rmse"] == result["best_validation_macro_rmse"],
                    f"M1 Stage9/10 score mismatch: {run_name}")
            checkpoint_sha = {}
            for kind in ("best", "last"):
                source_sha = digest(source / f"{kind}.checkpoint")
                final_sha = digest(final_dir / f"{kind}.checkpoint")
                require(source_sha == final_sha == result[f"{kind}_checkpoint_sha256"]
                        == confirmed["checkpoint_sha256"][kind],
                        f"M1 checkpoint bytes differ: {run_name} {kind}")
                checkpoint_sha[kind] = final_sha
            rows.append({"horizon": h, "seed": seed, "selected_rank": rank,
                         "best_epoch": result["best_epoch"],
                         "validation_macro_rmse": result["best_validation_macro_rmse"],
                         "training_samples": result["training_samples_per_epoch"],
                         "validation_samples": result["validation_samples_per_epoch"],
                         "common_index_sha256": fp["common_index_sha256"],
                         "source_run_manifest_sha256": digest(source_manifest_path),
                         "finaltrain_manifest_sha256": digest(final_dir / "manifest.json"),
                         "checkpoint_sha256": checkpoint_sha})

    manifest = {"status": "READY_FOR_TEST", "scope": "M1_MODEL_ONLY",
        "global_test_release": False, "test": "SEALED", "model": "M1",
        "horizons": list(HORIZONS), "seeds": list(SEEDS), "runs": rows,
        "source_workbooks_read_only": True, "training_performed_in_stage11": False,
        "lookback": 24, "input_dim": 6,
        "historical_alignment": alignment, "policy": policy, "stage7": pilot,
        "stage8_queue_sha256": digest(STAGE8 / "queue_status.json"),
        "stage9_queue_sha256": digest(STAGE9 / "queue_status.json"),
        "stage9_selection_summary_sha256": digest(STAGE9 / "selection_summary.json"),
        "stage9_config_sha256": digest(HERE / "M1_Confirm_Config.json"),
        "stage9_model_code_sha256": source_hash,
        "stage10_summary_sha256": digest(STAGE10 / "summary.json"),
        "stage11_code_sha256": digest(Path(__file__)),
        "common_index_manifest_sha256": digest(index_path),
        "preprocessing_manifest_sha256": digest(scaler_path),
        "m1_prepared_data_manifest_sha256": digest(prep_path),
        "source_excel_sha256": workbook_sha,
        "notes": ["Five-seed mean Validation Macro-RMSE selected each horizon's configuration.",
                  "Twenty selected models are five seeds for each of four horizons; forty other Confirm runs remain preserved.",
                  "M1 uses Kalman inputs and raw targets.",
                  "M2 model lock and D09 Test-entry checks remain prerequisites for global Test release."]}
    immutable(OUT / "manifest.json", canonical(manifest))
    print("M1_READY_FOR_TEST_MODEL_ONLY horizons=4 seeds=5 runs=20 global_test=SEALED")
    for h in HORIZONS:
        values = [r["validation_macro_rmse"] for r in rows if r["horizon"] == h]
        print(f"h={h} selected_rank={next(r['selected_rank'] for r in rows if r['horizon'] == h)} "
              f"mean_validation_macro_rmse={statistics.mean(values):.8f}")


if __name__ == "__main__":
    main()
