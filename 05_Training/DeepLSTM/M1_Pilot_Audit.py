"""Independent, read-mostly audit of the latest bounded M1 Stage 7 suite."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zlib

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUT = HERE / "pilot_outputs"

import torch


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok: bool, detail: str) -> None:
    if not ok:
        raise RuntimeError(detail)


def unpack(path: Path, magic: bytes) -> bytes:
    content = path.read_bytes()
    require(content.startswith(magic) and len(content) > len(magic) + 64,
            f"Artifact header invalid: {path}")
    expected = content[len(magic):len(magic) + 64].decode("ascii")
    payload = content[len(magic) + 64:]
    require(hashlib.sha256(payload).hexdigest() == expected, f"Artifact payload hash invalid: {path}")
    return payload


def checkpoint(path: Path, manifest_sha: str, kind: str) -> dict:
    envelope = torch.load(io.BytesIO(unpack(path, b"NKDLCP01")), map_location="cpu", weights_only=False)
    require(envelope["manifest_sha256"] == manifest_sha and envelope["kind"] == kind,
            f"Checkpoint ownership invalid: {path}")
    return envelope["state"]


def validation_rows(directory: Path, epoch: int, horizon: int, seed: int, stations: list[str]) -> list[dict]:
    validation = directory / f"validation_e{epoch:04d}"
    manifest_sha = sha(validation / "run_manifest.json")
    status = read(validation / "status.json")
    plan = read(validation / "chunks/Validation/plan.json")
    require(status["status"] == "COMPLETE" and status["manifest_sha256"] == manifest_sha
            and plan["phase"] == "Validation" and plan["count"] == 513
            and plan["manifest_sha256"] == manifest_sha, "Validation ownership/coverage invalid")
    files = sorted((validation / "chunks/Validation").glob("chunk_*.bin"))
    require(len(files) == 2 and plan["chunk_size"] == 512, "Validation chunks missing")
    rows = []
    for index, path in enumerate(files):
        envelope = json.loads(zlib.decompress(unpack(path, b"NKDLCH01")))
        require(envelope["manifest_sha256"] == manifest_sha and envelope["phase"] == "Validation"
                and envelope["index"] == index, "Validation chunk identity invalid")
        rows.extend(envelope["records"])
    require(len(rows) == 513 and len({tuple(row["key"]) for row in rows}) == 513,
            "Validation rows duplicated/missing")
    grouped = {station: [] for station in stations}
    for row in rows:
        key = row["key"]
        require(len(key) == 5 and key[0] in grouped and key[3:] == [horizon, seed]
                and math.isfinite(row["y_true"]) and math.isfinite(row["y_pred"]),
                "Validation row key/nonfinite value invalid")
        grouped[key[0]].append((row["y_true"] - row["y_pred"]) ** 2)
    require(all(grouped.values()), "Station missing from Validation")
    macro = sum(math.sqrt(sum(values) / len(values)) for values in grouped.values()) / len(stations)
    stored = read(validation / "metrics.json")
    require(math.isclose(macro, stored["macro_rmse"], rel_tol=1e-12, abs_tol=1e-12),
            "Validation Macro-RMSE differs from independent station calculation")
    return rows


def main() -> None:
    pointer = read(OUT / "latest_suite.json")
    directory = (OUT / pointer["relative_directory"]).resolve()
    require(directory.is_relative_to(OUT.resolve()), "Suite outside M1 outputs")
    result_path = directory / "result.json"
    result = read(result_path)
    require(sha(result_path) == pointer["result_sha256"] and result["status"] == "STAGE7_M1_PASS"
            and result["model"] == "M1" and result["test"] == "SEALED", "Suite result invalid")
    for name, expected in result["code_sha256"].items():
        require(sha(HERE / name) == expected, f"Pilot source changed: {name}")
    require(not (HERE / "evaluation_outputs").exists(), "Test output present before release")
    sample_pointer = read(OUT / "prepared.json")
    source = OUT / sample_pointer["relative_directory"]
    source_meta = read(source / "manifest.json")
    require(sha(source / "manifest.json") == result["source_diagnostic_manifest_sha256"]
            and sha(source / "windows.npz") == result["source_diagnostic_npz_sha256"],
            "Independent M1 diagnostic source changed")
    stations = source_meta["stations"]
    require(len(stations) == 19, "Expected 19 stations")
    cases = result["cases"]
    expected_cases = {(h, seed) for h in (1, 6, 12, 24)
                      for seed in (20261012, 20261013, 20261014, 20261015, 20261016)}
    require(len(cases) == 20 and {(case["horizon"], case["seed"]) for case in cases} == expected_cases,
            "Horizon/seed suite grid incomplete")
    audit_rows = []
    for case in cases:
        h, seed = case["horizon"], case["seed"]
        path = directory / f"h{h:02d}_s{seed}"
        item = read(path / "result.json")
        manifest_sha = sha(path / "run_manifest.json")
        status = read(path / "status.json")
        require(sha(path / "result.json") == case["result_sha256"]
                and status["status"] == "COMPLETE" and status["manifest_sha256"] == manifest_sha
                and item["status"] == "PILOT_PASS" and item["diagnostic_only"] is True
                and item["converged"] is False and item["test"] == "SEALED"
                and item["horizon"] == h and item["seed"] == seed
                and item["cycles"] == 2 and item["optimizer_steps"] == 4
                and item["training_samples_per_cycle"] == item["validation_samples_per_cycle"] == 513
                and item["input_shape"] == [513, 24, 6] and item["output_shape"] == [513, 1]
                and item["all_parameter_gradients_checked"] and item["input_gradient_checked"]
                and item["parameter_update_checked"] and item["best_reload_bitwise_prediction"],
                f"Pilot case incomplete: h={h} seed={seed}")
        states = {}
        for kind in ("best", "last"):
            cp = path / f"{kind}.checkpoint"
            require(sha(cp) == item["checkpoint_sha256"][kind], "Pilot checkpoint hash changed")
            states[kind] = checkpoint(cp, manifest_sha, kind)
        best, last = states["best"], states["last"]
        require(last["phase"] == "Done" and last["global_step"] == 4
                and last["best_epoch"] == best["best_epoch"] == item["best_epoch"]
                and best["validation_macro_rmse"] == item["best_macro_rmse_diagnostic_only"]
                and len(last["history"]) == 2 and len(best["model"]) > 0,
                "Pilot best/last state invalid")
        for name in best["model"]:
            require(torch.equal(best["model"][name], last["best_model"][name]),
                    "Best checkpoint differs from authoritative last")
        diagnostics = [validation_rows(path, epoch, h, seed, stations) for epoch in (1, 2)]
        minimum = min(read(path / f"validation_e{epoch:04d}/metrics.json")["macro_rmse"]
                      for epoch in (1, 2))
        require(minimum == item["best_macro_rmse_diagnostic_only"], "Best diagnostic epoch not minimum")
        audit_rows.append({"horizon": h, "seed": seed, "validation_records_per_cycle": [len(r) for r in diagnostics],
                           "best_checkpoint_sha256": item["checkpoint_sha256"]["best"]})
    reference = directory / "recovery/reference"
    for fault in ("after_step", "validation_chunk"):
        target = directory / "recovery" / fault
        for epoch in (1, 2):
            require(validation_rows(reference, epoch, 1, 20261012, stations)
                    == validation_rows(target, epoch, 1, 20261012, stations),
                    f"Recovered Validation predictions differ: {fault}")
    require(len(result["recovery"]) == 2 and all(item["reference_equal"] and item["checkpoint_and_rng_equal"]
            for item in result["recovery"]), "Recovery checkpoint/RNG comparison missing")
    audit = {"status": "PASS", "model": "M1", "test": "SEALED", "cases": 20,
             "validation_records_checked": 20 * 2 * 513 + 2 * 2 * 2 * 513,
             "recovery_scenarios": 2, "recovery_predictions_exact": True,
             "source_result_sha256": sha(result_path), "cases_checked": audit_rows}
    output = directory / "postrun_audit.json"
    content = json.dumps(audit, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if output.exists():
        require(output.read_bytes() == content, "Existing audit differs")
    else:
        output.write_bytes(content)
    print(f"M1_STAGE7_AUDIT_PASS cases=20 recovery=2 suite={directory}")


if __name__ == "__main__":
    main()
