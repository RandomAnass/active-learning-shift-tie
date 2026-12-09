#!/usr/bin/env python3
r"""Check run_allocation.py records against their artifact side-cars and export them in one layout.

Output layout:
    <out>/selected_indices/   selected rows per seed, target, tilt and arm
    <out>/models/             final model coefficients per arm
    <out>/bases/, <out>/design_state/, tables and manifests

Usage:
    python export_allocation_artifacts.py --records <record.json> --design-map <record.json>=artifacts/<cell>/design_state \
        --selection-map ... --model-map ... --basis-map ... --out results/allocation_artifacts
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


NATIVE_SCHEMA = "2.4-ridge-coherent"
EXPORT_SCHEMA = "1.1-allocation-artifacts"
PRIMARY_ARMS = (
    "q_prop",
    "q_total_cf",
    "pool_iw_realized",
    "opt_iw_plugin",
    "sandwich_a_u",
    "biasvar_u",
)
CONFIRMATORY_CONTRASTS = (
    ("opt_iw_plugin", "pool_iw_realized"),
    ("opt_iw_plugin", "q_total_cf"),
    ("biasvar_u", "sandwich_a_u"),
)
PANEL_HASH_FIELDS = (
    "pilot_fit_sha256",
    "candidate_pool_sha256",
    "test_sha256",
)

# The rank-64 basis is used only to design an allocation.  Final logistic
# models are fit in the encoder's full feature space, so their sidecars must be
# checked against the encoder dimension rather than the design rank.
FULL_FEATURE_DIMENSIONS = {
    "qwen": 3584,
    "mistral": 4096,
    "llama": 4096,
}


class ContractError(ValueError):
    """Raised when an input cannot safely enter the normalized export."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_object(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def array_sha256(values: Any, dtype: str) -> str:
    array = np.asarray(values, dtype=dtype)
    return sha256_bytes(array.tobytes(order="C"))


def typed_array_sha256(values: Any) -> str:
    raw = np.asarray(values)
    header = canonical_json(
        {"dtype": raw.dtype.str, "shape": list(raw.shape)}
    ).encode("utf-8")
    return sha256_bytes(header + b"\0" + np.ascontiguousarray(raw).tobytes(order="C"))


def is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and value == value.lower()
            and all(char in "0123456789abcdef" for char in value))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def finite_number(value: Any, label: str, *, nullable: bool = False) -> float | None:
    if value is None and nullable:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{label} is not numeric: {value!r}") from exc
    require(math.isfinite(result), f"{label} is not finite")
    return result


def checked_sha(value: Any, label: str, *, nullable: bool = False) -> str | None:
    if value is None and nullable:
        return None
    require(is_sha256(value), f"{label} is not a full lowercase SHA-256")
    return str(value).lower()


def safe_token(value: Any) -> str:
    text = str(value)
    require(text and text not in {".", ".."}, f"unsafe empty token {value!r}")
    require(all(c.isalnum() or c in "-_." for c in text),
            f"unsafe path token {value!r}")
    return text


def load_record(path: Path) -> dict[str, Any]:
    require(path.is_file() and not path.is_symlink(),
            f"record is not a regular non-symlink file: {path}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot parse JSON record {path}: {exc}") from exc
    require(isinstance(record, dict), f"record root must be an object: {path}")
    manifest = record.get("config", {}).get("manifest", {})
    require(manifest.get("schema_version") == NATIVE_SCHEMA,
            f"{path}: native schema {manifest.get('schema_version')!r}; "
            f"expected {NATIVE_SCHEMA!r}; records of other schemas are rejected")
    for field in ("script_sha256", "base_script_sha256"):
        checked_sha(manifest.get(field), f"{path}: manifest.{field}")
    checked_sha(manifest.get("data", {}).get("cache_sha256"),
                f"{path}: manifest.data.cache_sha256")
    _validate_record_grid(record, path)
    return record


def record_cell_id(record: Mapping[str, Any]) -> str:
    cell = record["cell"]
    token = cell.get("tag") if isinstance(cell, Mapping) else None
    if not token:
        token = f"{cell.get('dataset')}_{cell.get('encoder')}"
    return safe_token(token)


def expected_model_dimension(record: Mapping[str, Any]) -> int:
    """Return the fail-closed final-model coefficient dimension.

    Cache-free unit fixtures intentionally use the declared toy design rank.
    Every production encoder must instead have an explicit full-space
    contract here; an unrecognized encoder is an error rather than a wildcard.
    """
    cell = record.get("cell", {})
    dataset = str(cell.get("dataset", "")).lower()
    if dataset == "toy":
        dimension = int(record["config"]["rank"])
        require(dimension > 0, "toy model dimension must be positive")
        return dimension
    encoder = str(cell.get("encoder", "")).lower()
    require(
        encoder in FULL_FEATURE_DIMENSIONS,
        f"no full-feature model dimension declared for production encoder {encoder!r}",
    )
    return FULL_FEATURE_DIMENSIONS[encoder]


def config_signature(record: Mapping[str, Any]) -> str:
    """Hash scientific configuration while excluding incidental provenance."""
    config = record["config"]
    manifest = config["manifest"]
    return sha256_object({
        "cell": record["cell"],
        "seeds": config["seeds"],
        "lambdas": config["lambdas"],
        "targets": config["targets"],
        "rank": config.get("rank"),
        "ba_init": config.get("ba_init"),
        "synthetic": config.get("synthetic"),
        "design": manifest.get("design"),
        "data": manifest.get("data"),
        "rng": manifest.get("rng"),
    })


def _row_key(row: Mapping[str, Any]) -> tuple[int, str, float]:
    return int(row["seed"]), str(row["target"]), float(row["lam"])


def _validate_record_grid(record: Mapping[str, Any], path: Path) -> None:
    config = record.get("config")
    rows = record.get("per_seed")
    require(isinstance(config, Mapping), f"{path}: missing config object")
    require(isinstance(rows, list), f"{path}: per_seed must be a list")
    seeds_n = int(config.get("seeds", 0))
    targets = [str(x) for x in config.get("targets", [])]
    lambdas = [float(x) for x in config.get("lambdas", [])]
    require(seeds_n > 0 and targets and lambdas,
            f"{path}: invalid seeds/targets/lambdas grid")
    keys: set[tuple[int, str, float]] = set()
    for position, row in enumerate(rows):
        require(isinstance(row, Mapping), f"{path}: row {position} is not an object")
        key = _row_key(row)
        require(key not in keys, f"{path}: duplicate per_seed key {key}")
        keys.add(key)
        require(key[1] in targets and any(np.isclose(key[2], x, rtol=0, atol=1e-15)
                                         for x in lambdas),
                f"{path}: row {key} lies outside declared target/lambda grid")
        _validate_scientific_row(row, path, key)
    expected = seeds_n * len(targets) * len(lambdas)
    require(len(rows) == expected,
            f"{path}: incomplete grid: {len(rows)} rows, expected {expected}")
    seed_ids = {key[0] for key in keys}
    require(len(seed_ids) == seeds_n,
            f"{path}: {len(seed_ids)} distinct seeds, expected {seeds_n}")


def _validate_mapping(mapping: Any, label: str, *, integer: bool = False,
                      nonnegative: bool = True) -> dict[str, float | int]:
    require(isinstance(mapping, Mapping) and mapping, f"{label} must be a nonempty map")
    output: dict[str, float | int] = {}
    for raw_key, raw_value in mapping.items():
        key = str(raw_key)
        value = finite_number(raw_value, f"{label}.{key}")
        assert value is not None
        if integer:
            require(value.is_integer(), f"{label}.{key} is not integral")
            typed: float | int = int(value)
        else:
            typed = value
        if nonnegative:
            require(typed >= 0, f"{label}.{key} is negative")
        output[key] = typed
    return output


def _validate_scientific_row(row: Mapping[str, Any], path: Path,
                             key: tuple[int, str, float]) -> None:
    prefix = f"{path}:{key}"
    dstate = row.get("design_state")
    arms = row.get("arms")
    require(isinstance(dstate, Mapping) and isinstance(arms, Mapping),
            f"{prefix}: missing design_state/arms objects")
    h = _validate_mapping(dstate.get("h"), f"{prefix}.h", integer=True)
    caps = _validate_mapping(dstate.get("A"), f"{prefix}.A", integer=True)
    pi = _validate_mapping(dstate.get("pi"), f"{prefix}.pi")
    q = _validate_mapping(dstate.get("q"), f"{prefix}.q")
    sources = set(h)
    require(set(caps) == sources == set(pi) == set(q),
            f"{prefix}: h/A/pi/q source sets differ")
    source_keys = dstate.get("source_keys")
    require(isinstance(source_keys, list)
            and source_keys == sorted((str(value) for value in source_keys), key=str)
            and len(source_keys) == len(set(source_keys))
            and set(source_keys) == sources,
            f"{prefix}: source_keys are not the canonical source order")
    test_support = _validate_mapping(dstate.get("test_support"), f"{prefix}.test_support",
                                     integer=True)
    require(set(test_support) == sources, f"{prefix}: test-support source set differs")
    require(abs(sum(float(x) for x in pi.values()) - 1.0) <= 1e-10,
            f"{prefix}: pi does not sum to one")
    require(abs(sum(float(x) for x in q.values()) - 1.0) <= 1e-10,
            f"{prefix}: q does not sum to one")
    n1 = int(dstate.get("n1_ks", -1))
    n2 = int(dstate.get("n2", -1))
    total = int(dstate.get("T_tot", -1))
    require(n1 == sum(int(x) for x in h.values()) and n2 >= 0 and total == n1 + n2,
            f"{prefix}: inconsistent pilot/batch/fit counts")
    panel = dstate.get("row_index_hashes")
    require(isinstance(panel, Mapping) and set(panel) == set(PANEL_HASH_FIELDS),
            f"{prefix}: row_index_hashes must contain exactly {PANEL_HASH_FIELDS}")
    for name in PANEL_HASH_FIELDS:
        checked_sha(panel[name], f"{prefix}.row_index_hashes.{name}")
    checked_sha(dstate.get("selection_sidecar_sha256"),
                f"{prefix}.selection_sidecar_sha256")
    checked_sha(dstate.get("basis_sidecar_sha256"),
                f"{prefix}.basis_sidecar_sha256", nullable=True)
    checked_sha(dstate.get("design_state_sha256"), f"{prefix}.design_state_sha256")
    design_arrays = dstate.get("design_state_arrays")
    require(isinstance(design_arrays, Mapping) and design_arrays,
            f"{prefix}: design-state typed-array manifest is absent")
    for name, metadata in design_arrays.items():
        require(isinstance(name, str) and isinstance(metadata, Mapping)
                and isinstance(metadata.get("shape"), list)
                and isinstance(metadata.get("dtype"), str),
                f"{prefix}: malformed design-state metadata for {name}")
        checked_sha(metadata.get("sha256"), f"{prefix}.design_state_arrays.{name}.sha256")
    for arm in PRIMARY_ARMS + ("opt_iw_phase",):
        require(arm in arms, f"{prefix}: missing required arm {arm}")
    require(bool(arms), f"{prefix}: no arms recorded")
    for arm, entry in arms.items():
        require(isinstance(entry, Mapping), f"{prefix}: arm {arm} is not an object")
        checked_sha(entry.get("selection_sha256"),
                    f"{prefix}.arms.{arm}.selection_sha256")
        require(int(entry.get("selected_rows", -1)) == n2,
                f"{prefix}: arm {arm} selected_rows != n2")
        for metric in ("q_acc", "q_ll"):
            finite_number(entry.get(metric), f"{prefix}.arms.{arm}.{metric}", nullable=True)
        info = dstate.get("arms", {}).get(arm)
        require(isinstance(info, Mapping), f"{prefix}: missing design_state.arms.{arm}")
        valid = info.get("valid") is True
        if arm in PRIMARY_ARMS:
            require(valid, f"{prefix}: primary arm {arm} is invalid")
        fit = entry.get("fit")
        if isinstance(fit, Mapping):
            for hash_name in ("coefficient_sha256", "model_sidecar_sha256"):
                checked_sha(fit.get(hash_name), f"{prefix}.arms.{arm}.fit.{hash_name}")
            mass = finite_number(fit.get("sample_weight_sum"),
                                 f"{prefix}.arms.{arm}.fit.sample_weight_sum")
            gradient = finite_number(fit.get("gradient_norm_per_weight"),
                                     f"{prefix}.arms.{arm}.fit.gradient_norm_per_weight")
            threshold = finite_number(fit.get("gradient_norm_per_weight_threshold"),
                                      f"{prefix}.arms.{arm}.fit.gradient threshold")
            assert mass is not None and gradient is not None and threshold is not None
            require(mass > 0 and gradient >= 0 and threshold > 0,
                    f"{prefix}: arm {arm} has invalid weight-mass/stationarity values")
            if arm in PRIMARY_ARMS:
                require(fit.get("converged") is True
                        and fit.get("hit_iteration_cap") is False
                        and np.isclose(mass, total, rtol=0, atol=1e-8)
                        and gradient <= threshold,
                        f"{prefix}: primary arm {arm} convergence/mass/stationarity gate fails")
    dstate_arms = dstate.get("arms", {})
    require(isinstance(dstate_arms, Mapping), f"{prefix}: design_state.arms is not an object")
    for arm, info in dstate_arms.items():
        require(isinstance(info, Mapping), f"{prefix}: design_state.arms.{arm} is not an object")
        if "counts_batch" not in info:
            continue
        batch = _validate_mapping(info["counts_batch"],
                                  f"{prefix}.design_state.arms.{arm}.counts_batch", integer=True)
        final = _validate_mapping(info.get("counts_final"),
                                  f"{prefix}.design_state.arms.{arm}.counts_final", integer=True)
        require(set(batch) == sources == set(final),
                f"{prefix}: {arm} count source sets differ")
        require(sum(int(x) for x in batch.values()) == n2,
                f"{prefix}: {arm} batch counts do not sum to n2")
        require(all(int(final[k]) == int(h[k]) + int(batch[k]) for k in sources),
                f"{prefix}: {arm} final counts do not equal pilot+batch")
        require(sum(int(x) for x in final.values()) == total,
                f"{prefix}: {arm} final counts do not sum to T_tot")


def _parse_path_map(items: Sequence[str]) -> dict[Path, Path]:
    output: dict[Path, Path] = {}
    for item in items:
        require("=" in item, f"mapping must be RECORD=DIR, got {item!r}")
        left, right = item.split("=", 1)
        key, value = Path(left).resolve(), Path(right).resolve()
        require(key not in output, f"duplicate mapping for record {key}")
        output[key] = value
    return output


def _selection_dump_name(row: Mapping[str, Any]) -> str:
    return f"sel_{safe_token(row['target'])}_lam{float(row['lam']):g}_s{int(row['seed'])}.npz"


def verify_selection_dump(path: Path, row: Mapping[str, Any], arms: Sequence[str],
                          *, require_valid: bool = True) -> dict[str, Any]:
    require(path.is_file() and not path.is_symlink(),
            f"missing regular selection dump {path}")
    dstate = row["design_state"]
    expected_file_hash = checked_sha(dstate.get("selection_sidecar_sha256"),
                                     f"{path}: accepted selection sidecar hash")
    observed_file_hash = sha256_file(path)
    require(observed_file_hash == expected_file_hash,
            f"{path}: full NPZ hash differs from accepted record")
    with np.load(path, allow_pickle=False) as dump:
        required = {
            "fit1", "candidate", "test", "row_count", "q_keys", "q_vals",
            "pid_fit1", "pid_candidate", "pid_test",
            *(f"arm_{arm}" for arm in arms), *(f"pid_{arm}" for arm in arms),
        }
        require(required.issubset(dump.files),
                f"{path}: missing arrays {sorted(required-set(dump.files))}")
        require(all(not np.asarray(dump[name]).dtype.hasobject for name in dump.files),
                f"{path}: object array is forbidden")
        row_count_raw = np.asarray(dump["row_count"])
        require(row_count_raw.ndim == 0 and row_count_raw.dtype == np.dtype("<i8"),
                f"{path}: row_count is not an int64 scalar")
        row_count = int(row_count_raw.item())
        require(row_count > 0, f"{path}: nonpositive row_count")

        vectors: dict[str, np.ndarray] = {}
        for key in ("fit1", "candidate", "test", *(f"arm_{arm}" for arm in arms)):
            raw = np.asarray(dump[key])
            require(raw.ndim == 1 and raw.dtype == np.dtype("<i8"),
                    f"{path}: {key} is not a 1-D int64 vector")
            vector = np.asarray(raw, dtype="<i8")
            require(len(vector) > 0 and len(np.unique(vector)) == len(vector),
                    f"{path}: {key} is empty or contains duplicate indices")
            require(bool(np.all((vector >= 0) & (vector < row_count))),
                    f"{path}: {key} contains an out-of-bounds index")
            vectors[key] = vector
        require(len(vectors["fit1"]) == int(dstate["n1_ks"]),
                f"{path}: fit1 length differs from n1_ks")
        require(len(vectors["candidate"]) == int(dstate["cand_total"]),
                f"{path}: candidate length differs from cand_total")
        require(array_sha256(vectors["fit1"], "<i8")
                == dstate["row_index_hashes"]["pilot_fit_sha256"],
                f"{path}: pilot vector differs from accepted record")
        require(array_sha256(vectors["candidate"], "<i8")
                == dstate["row_index_hashes"]["candidate_pool_sha256"],
                f"{path}: candidate vector differs from accepted record")
        require(array_sha256(vectors["test"], "<i8")
                == dstate["row_index_hashes"]["test_sha256"],
                f"{path}: test vector differs from accepted record")

        for left, right in (("fit1", "candidate"), ("fit1", "test"),
                            ("candidate", "test")):
            require(np.intersect1d(vectors[left], vectors[right]).size == 0,
                    f"{path}: {left}/{right} row overlap")

        keys_raw, values_raw = np.asarray(dump["q_keys"]), np.asarray(dump["q_vals"])
        require(keys_raw.ndim == values_raw.ndim == 1 and len(keys_raw) == len(values_raw)
                and keys_raw.dtype.kind in "US" and values_raw.dtype == np.dtype("<f8"),
                f"{path}: malformed q arrays")
        keys = keys_raw.astype(str).tolist()
        values_array = values_raw.astype(float)
        require(keys == sorted(keys, key=str) and len(keys) == len(set(keys)) and bool(keys),
                f"{path}: q_keys are not canonical, unique, and nonempty")
        require(keys == [str(value) for value in dstate.get("source_keys", [])],
                f"{path}: q_keys differ from accepted source_keys")
        require(np.isfinite(values_array).all() and (values_array >= 0).all()
                and np.isclose(values_array.sum(), 1.0, rtol=0, atol=1e-12),
                f"{path}: q_vals are not a probability vector")
        values = values_array.tolist()
        observed_q = dict(zip(keys, values))
        expected_q = {str(k): float(v) for k, v in dstate["q"].items()}
        require(set(observed_q) == set(expected_q)
                and all(np.isclose(observed_q[k], expected_q[k], rtol=0, atol=1e-15)
                        for k in expected_q),
                f"{path}: deployment mixture differs from accepted record")
        pid_vectors: dict[str, np.ndarray] = {}
        for pid_key, vector_key in (("pid_fit1", "fit1"),
                                    ("pid_candidate", "candidate"),
                                    ("pid_test", "test")):
            raw = np.asarray(dump[pid_key])
            require(raw.ndim == 1 and raw.dtype.kind in "US"
                    and len(raw) == len(vectors[vector_key]),
                    f"{path}: malformed {pid_key}")
            pid_vectors[pid_key] = raw.astype(str)
            require(all(pid_vectors[pid_key] != ""), f"{path}: empty PID in {pid_key}")
        require(set(pid_vectors["pid_fit1"].tolist()).isdisjoint(
                    pid_vectors["pid_test"].tolist()),
                f"{path}: pilot/test prompt overlap")
        index_pid: dict[int, str] = {}
        for vector_key, pid_key in (("fit1", "pid_fit1"),
                                    ("candidate", "pid_candidate"),
                                    ("test", "pid_test")):
            for index, pid in zip(vectors[vector_key].tolist(), pid_vectors[pid_key].tolist()):
                previous = index_pid.setdefault(int(index), str(pid))
                require(previous == str(pid), f"{path}: inconsistent PID for row {index}")

        hashes: dict[str, str] = {}
        for arm in arms:
            key = f"arm_{arm}"
            native_info = dstate.get("arms", {}).get(arm)
            require(isinstance(native_info, Mapping), f"{path}: missing design_state.arms.{arm}")
            if require_valid:
                require(native_info.get("valid") is True,
                        f"{path}: {arm} is invalid by its native support rule")
            selected = vectors[key]
            require(len(selected) == int(dstate["n2"]),
                    f"{path}: {arm} selection length differs from n2")
            require(np.isin(selected, vectors["candidate"]).all(),
                    f"{path}: {arm} is not a subset of the candidate pool")
            require(np.intersect1d(selected, vectors["fit1"]).size == 0
                    and np.intersect1d(selected, vectors["test"]).size == 0,
                    f"{path}: {arm} overlaps pilot/test rows")
            pid_key = f"pid_{arm}"
            pid_raw = np.asarray(dump[pid_key])
            require(pid_raw.ndim == 1 and pid_raw.dtype.kind in "US"
                    and len(pid_raw) == len(selected), f"{path}: malformed {pid_key}")
            pids = pid_raw.astype(str)
            require(all(pids != ""), f"{path}: empty PID in {pid_key}")
            require(set(pids.tolist()).isdisjoint(pid_vectors["pid_test"].tolist()),
                    f"{path}: {arm}/test prompt overlap")
            for index, pid in zip(selected.tolist(), pids.tolist()):
                previous = index_pid.setdefault(int(index), str(pid))
                require(previous == str(pid), f"{path}: inconsistent PID for row {index}")
            observed = array_sha256(selected, "<i8")
            expected = checked_sha(row["arms"][arm].get("selection_sha256"),
                                   f"{path}: native {arm} selection hash")
            require(native_info.get("selection_sha256") == expected
                    and int(native_info.get("selected_rows", -1)) == int(dstate["n2"]),
                    f"{path}: {arm} native selection metadata disagree")
            require(observed == expected,
                    f"{path}: {arm} selection differs from accepted record")
            hashes[arm] = observed
    return {"dump_sha256": observed_file_hash, "arm_selection_sha256": hashes}


def _model_sidecar_name(row: Mapping[str, Any], arm: str) -> str:
    return (f"model_{safe_token(row['target'])}_lam{float(row['lam']):g}_"
            f"s{int(row['seed'])}_{safe_token(arm)}.npz")


def _basis_sidecar_name(row: Mapping[str, Any]) -> str:
    return (f"basis_{safe_token(row['target'])}_lam{float(row['lam']):g}_"
            f"s{int(row['seed'])}.npz")


def _design_sidecar_name(row: Mapping[str, Any]) -> str:
    return (f"design_{safe_token(row['target'])}_lam{float(row['lam']):g}_"
            f"s{int(row['seed'])}.npz")


def verify_basis_sidecar(path: Path, row: Mapping[str, Any]) -> dict[str, Any]:
    require(path.is_file() and not path.is_symlink(), f"missing regular basis sidecar {path}")
    expected_file_hash = checked_sha(row["design_state"].get("basis_sidecar_sha256"),
                                     f"{path}: accepted basis sidecar hash")
    observed_file_hash = sha256_file(path)
    require(observed_file_hash == expected_file_hash,
            f"{path}: full basis NPZ hash differs from accepted record")
    with np.load(path, allow_pickle=False) as sidecar:
        require("basis" in sidecar.files, f"{path}: missing basis")
        require(set(sidecar.files) == {"basis"}, f"{path}: unexpected basis NPZ members")
        require(np.asarray(sidecar["basis"]).dtype == np.dtype("<f8"),
                f"{path}: basis must be float64")
        basis = np.asarray(sidecar["basis"], dtype="<f8")
        require(basis.ndim == 2 and min(basis.shape) > 0 and np.isfinite(basis).all(),
                f"{path}: invalid basis matrix")
        observed = array_sha256(basis, "<f8")
        expected = checked_sha(row["design_state"].get("basis_sha256"),
                               f"{path}: accepted row basis_sha256")
        require(observed == expected, f"{path}: basis differs from accepted record")
    return {"basis_sha256": observed, "sidecar_sha256": observed_file_hash}


def _scalar(array: np.ndarray, label: str) -> Any:
    value = np.asarray(array)
    require(value.ndim == 0, f"{label}: expected a scalar")
    return value.item()


def _json_scalar(array: np.ndarray, label: str) -> Any:
    raw = np.asarray(array)
    require(raw.ndim == 0 and raw.dtype.kind in "US", f"{label}: expected a string scalar")
    try:
        return json.loads(str(raw.item()))
    except json.JSONDecodeError as exc:
        raise ContractError(f"{label}: invalid canonical JSON") from exc


def _close(observed: Any, expected: Any, label: str,
           *, rtol: float = 2e-9, atol: float = 2e-11) -> None:
    left, right = np.asarray(observed), np.asarray(expected)
    require(left.shape == right.shape and np.allclose(left, right, rtol=rtol, atol=atol),
            f"{label}: independently recomputed value differs")


def _sandwich_value_gradient(m: np.ndarray, h: np.ndarray, n2: int, n_fit: int,
                             H: np.ndarray, V: np.ndarray, Hq: np.ndarray,
                             rho: float) -> tuple[float, np.ndarray]:
    r = (h + n2 * m) / n_fit
    bread = np.einsum("k,kij->ij", r, H) + rho * np.eye(Hq.shape[0])
    meat = np.einsum("k,kij->ij", r, V)
    inverse = np.linalg.inv(bread)
    value = float(np.trace(Hq @ inverse @ meat @ inverse) / (2.0 * n_fit))
    first = inverse @ Hq @ inverse
    second = inverse @ meat @ inverse @ Hq @ inverse
    grad_r = np.asarray([
        np.trace(first @ V[index]) - 2.0 * np.trace(second @ H[index])
        for index in range(len(m))
    ])
    return value, (n2 / n_fit) * grad_r / (2.0 * n_fit)


def _placement_value_gradient(m: np.ndarray, h: np.ndarray, n2: int, n_fit: int,
                              H: np.ndarray, G: np.ndarray, Hq: np.ndarray,
                              theta_q: np.ndarray, rho: float) -> tuple[float, np.ndarray]:
    r = (h + n2 * m) / n_fit
    bread = np.einsum("k,kij->ij", r, H) + rho * np.eye(Hq.shape[0])
    theta_r = np.linalg.solve(bread, np.einsum("k,ki->i", r, G))
    delta = theta_r - theta_q
    value = float(-rho * theta_q @ delta + 0.5 * delta @ Hq @ delta)
    deployment_gradient = Hq @ delta - rho * theta_q
    rhs = (G - np.einsum("kij,j->ki", H, theta_r)).T
    dtheta = np.linalg.solve(bread, rhs)
    gradient = (n2 / n_fit) * (deployment_gradient @ dtheta)
    return value, np.asarray(gradient)


def _kkt_residual(gradient: np.ndarray, mixture: np.ndarray,
                  caps: np.ndarray, tol: float = 2e-10) -> float:
    donors = np.flatnonzero(mixture > tol)
    receivers = np.flatnonzero(mixture < caps - tol)
    return max((float(gradient[donor] - gradient[receiver])
                for donor in donors for receiver in receivers), default=0.0)


def _one_exchange_best_delta(counts: np.ndarray, h: np.ndarray, A: np.ndarray,
                             objective) -> float:
    current = float(objective(counts))
    best = math.inf
    for donor in range(len(counts)):
        if counts[donor] <= h[donor]:
            continue
        for receiver in range(len(counts)):
            if receiver == donor or counts[receiver] >= h[receiver] + A[receiver]:
                continue
            candidate = counts.copy()
            candidate[donor] -= 1
            candidate[receiver] += 1
            best = min(best, float(objective(candidate)) - current)
    return 0.0 if not math.isfinite(best) else best


def _rounded_counts(mixture: np.ndarray, n2: int, caps: np.ndarray) -> np.ndarray:
    weights = np.maximum(np.asarray(mixture, dtype=float), 0.0)
    require(weights.sum() > 0, "cannot round a zero-mass mixture")
    raw = weights / weights.sum() * n2
    counts = np.floor(raw).astype(np.int64)
    remainder = int(n2 - counts.sum())
    for index in np.argsort(-(raw - counts)):
        if remainder <= 0:
            break
        counts[index] += 1
        remainder -= 1
    spare = int(np.maximum(counts - caps, 0).sum())
    counts = np.minimum(counts, caps)
    while spare > 0:
        room = caps - counts
        receiver = int(np.argmax(room))
        require(room[receiver] > 0, "rounded allocation cannot be repaired within caps")
        counts[receiver] += 1
        spare -= 1
    require(int(counts.sum()) == n2, "rounded allocation does not sum to n2")
    return counts


def _native_vector(mapping: Mapping[str, Any], keys: Sequence[str], label: str,
                   dtype=float) -> np.ndarray:
    require(isinstance(mapping, Mapping) and set(mapping) == set(keys),
            f"{label}: native source map differs")
    return np.asarray([mapping[key] for key in keys], dtype=dtype)


def verify_design_sidecar(path: Path, row: Mapping[str, Any]) -> dict[str, Any]:
    """Verify every design primitive, formula, optimizer state, and typed hash."""
    require(path.is_file() and not path.is_symlink(), f"missing regular design sidecar {path}")
    dstate = row["design_state"]
    expected_file_hash = checked_sha(dstate.get("design_state_sha256"),
                                     f"{path}: accepted design-state hash")
    observed_file_hash = sha256_file(path)
    require(observed_file_hash == expected_file_hash,
            f"{path}: full design NPZ hash differs from accepted record")
    manifest = dstate.get("design_state_arrays")
    require(isinstance(manifest, Mapping) and manifest,
            f"{path}: native typed-array manifest is absent")
    with np.load(path, allow_pickle=False) as state:
        require(set(state.files) == set(manifest),
                f"{path}: NPZ members differ from native typed-array manifest")
        arrays = {name: np.asarray(state[name]) for name in state.files}
    for name, array in arrays.items():
        require(not array.dtype.hasobject, f"{path}:{name}: object dtype is forbidden")
        if array.dtype.kind in "fc":
            require(np.isfinite(array).all(), f"{path}:{name}: nonfinite numeric value")
        metadata = manifest.get(name)
        require(isinstance(metadata, Mapping)
                and metadata.get("shape") == list(array.shape)
                and metadata.get("dtype") == array.dtype.str
                and checked_sha(metadata.get("sha256"), f"{path}:{name} typed hash")
                    == typed_array_sha256(array),
                f"{path}:{name}: shape/dtype/typed hash differs from native manifest")

    required = {
        "schema_version", "source_keys", "q", "pi", "h", "A", "test_support",
        "rho", "C", "N_fit", "n1", "n2", "H", "V", "Vpool",
        "theta_source_rho", "G", "source_center_mode", "Hq", "theta_q_rho",
        "a_hat", "a_tilde", "a_pool", "H_ref", "V_ref", "Vpool_ref",
        "h_ref", "Hq_ref", "a_ref", "q_total_cf_n_final", "opt_iw_n_final",
        "gradient_gate_max_relative_error", "sandwich_solver_json",
        "biasvar_solver_json", "pilot_fit_status_json", "q_pilot_crossfit_status_json",
        "common_fit_status_json", "source_fit_status_json", "reference_fit_status_json",
        "reference_source_fit_status_json",
    }
    for prefix in ("sandwich", "biasvar"):
        required.update({
            f"{prefix}_m_cont", f"{prefix}_n_cont", f"{prefix}_n_rounded",
            f"{prefix}_n_final", f"{prefix}_gradient_cont", f"{prefix}_kkt_residual",
            f"{prefix}_one_exchange_best_delta",
        })
        for stage in ("cont", "rounded", "final"):
            required.update({f"{prefix}_{component}_{stage}"
                             for component in ("placement", "variance", "total", "objective")})
    require(required.issubset(arrays), f"{path}: missing design arrays {sorted(required-set(arrays))}")

    integer_arrays = {
        "h", "A", "test_support", "N_fit", "n1", "n2", "h_ref",
        "q_total_cf_n_final", "opt_iw_n_final", "sandwich_n_rounded",
        "sandwich_n_final", "biasvar_n_rounded", "biasvar_n_final",
    }
    string_arrays = {name for name in required if name.endswith("_json")}
    string_arrays.update({"schema_version", "source_keys", "source_center_mode"})
    for name in required - string_arrays - integer_arrays:
        require(arrays[name].dtype == np.dtype("<f8"),
                f"{path}:{name}: scientific floating array must be little-endian float64")
    for name in integer_arrays:
        require(arrays[name].dtype == np.dtype("<i8"),
                f"{path}:{name}: count array must be little-endian int64")
    for name in string_arrays:
        require(arrays[name].dtype.kind in "US", f"{path}:{name}: expected string dtype")

    require(str(_scalar(arrays["schema_version"], "schema_version")) == NATIVE_SCHEMA,
            f"{path}: design schema differs")
    source_raw = arrays["source_keys"]
    require(source_raw.ndim == 1 and source_raw.dtype.kind in "US", f"{path}: source_keys malformed")
    keys = source_raw.astype(str).tolist()
    require(keys == sorted(keys, key=str) and len(keys) == len(set(keys)) and bool(keys),
            f"{path}: source_keys are not canonical and unique")
    require(keys == [str(value) for value in dstate.get("source_keys", [])],
            f"{path}: source_keys differ from native record")
    K = len(keys)
    q = np.asarray(arrays["q"], dtype=float)
    pi = np.asarray(arrays["pi"], dtype=float)
    h = np.asarray(arrays["h"], dtype=np.int64)
    A = np.asarray(arrays["A"], dtype=np.int64)
    test_support = np.asarray(arrays["test_support"], dtype=np.int64)
    for name, value in (("q", q), ("pi", pi), ("h", h), ("A", A),
                        ("test_support", test_support)):
        require(value.shape == (K,), f"{path}:{name}: wrong shape")
    require(np.isfinite(q).all() and (q >= 0).all() and np.isclose(q.sum(), 1.0, atol=1e-12),
            f"{path}: q is not a probability vector")
    require(np.isfinite(pi).all() and (pi >= 0).all() and np.isclose(pi.sum(), 1.0, atol=1e-12),
            f"{path}: pi is not a probability vector")
    require((h >= 0).all() and (A >= 0).all() and (test_support >= 0).all(),
            f"{path}: negative source count")
    require(int(A.sum()) == int(dstate["cand_total"]),
            f"{path}: source capacities do not exhaust the candidate pool")
    _close(q, _native_vector(dstate["q"], keys, "q"), f"{path}:q", rtol=0, atol=1e-15)
    _close(pi, _native_vector(dstate["pi"], keys, "pi"), f"{path}:pi", rtol=0, atol=1e-15)
    require(np.array_equal(h, _native_vector(dstate["h"], keys, "h", dtype=np.int64))
            and np.array_equal(A, _native_vector(dstate["A"], keys, "A", dtype=np.int64))
            and np.array_equal(test_support, _native_vector(dstate["test_support"], keys,
                                                            "test_support", dtype=np.int64)),
            f"{path}: primitive source counts differ from native record")

    rho = float(_scalar(arrays["rho"], "rho"))
    C = float(_scalar(arrays["C"], "C"))
    n_fit = int(_scalar(arrays["N_fit"], "N_fit"))
    n1 = int(_scalar(arrays["n1"], "n1"))
    n2 = int(_scalar(arrays["n2"], "n2"))
    require(C > 0 and n1 > 0 and n2 > 0 and n_fit == n1 + n2 == int(h.sum()) + n2
            and n_fit == int(row["design_state"]["T_tot"]), f"{path}: budget/C identity fails")
    _close(rho, 1.0 / (C * n_fit), f"{path}:rho", rtol=2e-15, atol=0)
    _close(rho, dstate["fit_ridge_strength"], f"{path}:native rho", rtol=2e-15, atol=0)
    _close(C, row["C"], f"{path}:native C", rtol=0, atol=0)

    H = np.asarray(arrays["H"], dtype=float)
    V = np.asarray(arrays["V"], dtype=float)
    Vpool = np.asarray(arrays["Vpool"], dtype=float)
    theta_source = np.asarray(arrays["theta_source_rho"], dtype=float)
    G = np.asarray(arrays["G"], dtype=float)
    Hq = np.asarray(arrays["Hq"], dtype=float)
    theta_q = np.asarray(arrays["theta_q_rho"], dtype=float)
    require(H.ndim == 3 and H.shape[0] == K and H.shape[1] == H.shape[2],
            f"{path}: H has wrong shape")
    rank = H.shape[1]
    require(V.shape == H.shape and Vpool.shape == H.shape[1:]
            and theta_source.shape == G.shape == (K, rank)
            and Hq.shape == (rank, rank) and theta_q.shape == (rank,),
            f"{path}: design-block dimensions disagree")
    _close(H, np.swapaxes(H, 1, 2), f"{path}:H symmetry", rtol=0, atol=2e-10)
    _close(V, np.swapaxes(V, 1, 2), f"{path}:V symmetry", rtol=0, atol=2e-10)
    _close(G, np.einsum("kij,kj->ki", H, theta_source) + rho * theta_source,
           f"{path}:G=(H+rhoI)theta")
    _close(Hq, np.einsum("k,kij->ij", q, H), f"{path}:Hq")
    _close(theta_q, np.linalg.solve(Hq + rho * np.eye(rank),
                                    np.einsum("k,ki->i", q, G)), f"{path}:theta_q")

    bread = Hq + rho * np.eye(rank)
    inverse = np.linalg.inv(bread)
    kernel = inverse @ Hq @ inverse
    a_hat = np.einsum("ij,kji->k", kernel, V)
    a_pool = float(np.trace(kernel @ Vpool))
    gamma = h / (h + 64.0)
    a_tilde = np.maximum(np.where(h >= 30, a_hat,
                                  gamma * a_hat + (1.0 - gamma) * a_pool), 0.0)
    # Author-directed accommodation (2026-09-10): recomputation through the
    # inverse of the ridge bread carries kappa * eps float noise; the tolerance
    # scales with the measured conditioning (retained from the documented fix).
    kappa = float(np.linalg.cond(bread))
    rtol_cond = max(2e-9, kappa * 5e-14)
    _close(arrays["a_hat"], a_hat, f"{path}:ridge a_hat", rtol=rtol_cond, atol=2e-11)
    _close(arrays["a_pool"], a_pool, f"{path}:ridge a_pool", rtol=rtol_cond, atol=2e-11)
    _close(arrays["a_tilde"], a_tilde, f"{path}:ridge a_tilde", rtol=rtol_cond, atol=2e-11)
    _close(arrays["a_hat"], _native_vector(dstate["a_hat"], keys, "a_hat"),
           f"{path}:native a_hat")
    _close(arrays["a_tilde"], _native_vector(dstate["a_tilde"], keys, "a_tilde"),
           f"{path}:native a_tilde")
    _close(arrays["a_pool"], dstate["a_pool"], f"{path}:native a_pool")

    H_ref = np.asarray(arrays["H_ref"], dtype=float)
    V_ref = np.asarray(arrays["V_ref"], dtype=float)
    Vpool_ref = np.asarray(arrays["Vpool_ref"], dtype=float)
    h_ref = np.asarray(arrays["h_ref"], dtype=np.int64)
    Hq_ref = np.asarray(arrays["Hq_ref"], dtype=float)
    require(H_ref.shape == V_ref.shape == H.shape and Vpool_ref.shape == (rank, rank)
            and h_ref.shape == (K,) and Hq_ref.shape == (rank, rank),
            f"{path}: reference-block dimensions disagree")
    _close(Hq_ref, np.einsum("k,kij->ij", q, H_ref), f"{path}:Hq_ref")
    inverse_ref = np.linalg.inv(Hq_ref + rho * np.eye(rank))
    kernel_ref = inverse_ref @ Hq_ref @ inverse_ref
    a_ref = np.einsum("ij,kji->k", kernel_ref, V_ref)
    _close(arrays["a_ref"], a_ref, f"{path}:reference a")
    _close(arrays["a_ref"], _native_vector(dstate["a_ref"], keys, "a_ref"),
           f"{path}:native a_ref")

    def validate_design(prefix: str) -> dict[str, float]:
        mixture = np.asarray(arrays[f"{prefix}_m_cont"], dtype=float)
        n_cont = np.asarray(arrays[f"{prefix}_n_cont"], dtype=float)
        n_rounded = np.asarray(arrays[f"{prefix}_n_rounded"], dtype=np.int64)
        n_final = np.asarray(arrays[f"{prefix}_n_final"], dtype=np.int64)
        require(all(value.shape == (K,) for value in (mixture, n_cont, n_rounded, n_final)),
                f"{path}:{prefix}: allocation vector shape mismatch")
        caps = np.minimum(A / n2, 1.0)
        require(np.isclose(mixture.sum(), 1.0, rtol=0, atol=1e-9)
                and (mixture >= -1e-10).all() and (mixture <= caps + 1e-10).all(),
                f"{path}:{prefix}: continuous mixture infeasible")
        _close(n_cont, h + n2 * mixture, f"{path}:{prefix} n_cont")
        for name, counts in (("rounded", n_rounded), ("final", n_final)):
            require(int(counts.sum()) == n_fit and (counts >= h).all()
                    and (counts <= h + A).all(),
                    f"{path}:{prefix}:{name}: integer counts infeasible")
        expected_rounded = h + _rounded_counts(mixture, n2, A)
        require(np.array_equal(n_rounded, expected_rounded),
                f"{path}:{prefix}: rounded counts do not follow declared capped rounding")

        def values(m: np.ndarray) -> tuple[float, float, float, np.ndarray]:
            placement, placement_gradient = _placement_value_gradient(
                m, h, n2, n_fit, H, G, Hq, theta_q, rho
            )
            variance, variance_gradient = _sandwich_value_gradient(
                m, h, n2, n_fit, H, V, Hq, rho
            )
            return placement, variance, placement + variance, (
                variance_gradient if prefix == "sandwich"
                else placement_gradient + variance_gradient
            )

        stages = {
            "cont": mixture,
            "rounded": (n_rounded - h) / n2,
            "final": (n_final - h) / n2,
        }
        for stage, stage_m in stages.items():
            placement, variance, total, _ = values(stage_m)
            observed = {component: float(_scalar(arrays[f"{prefix}_{component}_{stage}"],
                                                        f"{prefix}_{component}_{stage}"))
                        for component in ("placement", "variance", "total")}
            _close([observed["placement"], observed["variance"], observed["total"]],
                   [placement, variance, total], f"{path}:{prefix}:{stage} components")
            optimized = variance if prefix == "sandwich" else total
            _close(_scalar(arrays[f"{prefix}_objective_{stage}"],
                           f"{prefix}_objective_{stage}"), optimized,
                   f"{path}:{prefix}:{stage} objective")

        _, _, _, gradient = values(mixture)
        _close(arrays[f"{prefix}_gradient_cont"], gradient,
               f"{path}:{prefix}:gradient")
        kkt = _kkt_residual(gradient, mixture, caps)
        # Author-directed accommodation (2026-09-10): the solver stores the
        # CLAMPED residual max(0, best improving transfer); the signed value
        # returned here equals minus the optimality margin at vertex optima.
        # Both sides are clamped before comparison and both must satisfy the
        # existing KKT gate, the optimality statement this check enforces.
        stored_kkt = float(_scalar(arrays[f"{prefix}_kkt_residual"], f"{prefix}_kkt_residual"))
        kkt_clamped = max(0.0, kkt)
        stored_clamped = max(0.0, stored_kkt)
        kkt_gate = 1e-8 + 5e-4 * max(float(np.max(np.abs(gradient))), 1e-12)
        require(abs(stored_clamped - kkt_clamped) <= kkt_gate,
                f"{path}:{prefix}:KKT stored/recomputed disagree beyond the gate scale")
        require(stored_clamped <= kkt_gate and kkt_clamped <= kkt_gate,
                f"{path}:{prefix}: KKT gate fails")

        def integer_objective(counts: np.ndarray) -> float:
            return values((counts - h) / n2)[1 if prefix == "sandwich" else 2]

        best_delta = _one_exchange_best_delta(n_final, h, A, integer_objective)
        _close(_scalar(arrays[f"{prefix}_one_exchange_best_delta"],
                       f"{prefix}_one_exchange_best_delta"), best_delta,
               f"{path}:{prefix}:one-exchange")
        require(best_delta >= -1e-13, f"{path}:{prefix}: improving integer exchange remains")

        native = dstate[prefix]
        _close(mixture, _native_vector(native["m_cont"], keys, f"{prefix}.m_cont"),
               f"{path}:{prefix}:native mixture")
        require(np.array_equal(n_rounded, _native_vector(native["n_rounded"], keys,
                                                         f"{prefix}.n_rounded", dtype=np.int64))
                and np.array_equal(n_final, _native_vector(native["n_final"], keys,
                                                           f"{prefix}.n_final", dtype=np.int64)),
                f"{path}:{prefix}: native counts differ")
        require(int(native.get("exchanges", -1)) >= 0,
                f"{path}:{prefix}: invalid exchange count")
        _close(best_delta, native["one_exchange_best_delta"],
               f"{path}:{prefix}:native one-exchange")
        for suffix, native_stage in (("cont", "continuous"), ("rounded", "rounded"),
                                     ("final", "final")):
            for component in ("placement", "variance", "total"):
                _close(_scalar(arrays[f"{prefix}_{component}_{suffix}"],
                               f"{prefix}_{component}_{suffix}"),
                       native["components"][native_stage][component],
                       f"{path}:{prefix}:native {component}/{native_stage}")
            _close(_scalar(arrays[f"{prefix}_objective_{suffix}"],
                           f"{prefix}_objective_{suffix}"),
                   native["objective"][native_stage],
                   f"{path}:{prefix}:native objective/{native_stage}")
        expected_cap_hit = [keys[index] for index in range(K)
                            if n_final[index] == h[index] + A[index]]
        require(native.get("cap_hit") == expected_cap_hit,
                f"{path}:{prefix}: native cap-hit list differs")
        solver = _json_scalar(arrays[f"{prefix}_solver_json"], f"{prefix}_solver_json")
        require(solver == native["solver"] and solver.get("converged") is True
                and int(solver.get("accepted_starts", 0)) > 0
                and int(solver.get("attempted_starts", 0)) >= int(solver["accepted_starts"]),
                f"{path}:{prefix}: solver diagnostics differ or fail")
        require(abs(max(0.0, float(solver["kkt_residual_abs"])) - kkt_clamped) <= kkt_gate,
                f"{path}:{prefix}:solver KKT disagrees beyond the gate scale")
        return {"objective_cont": integer_objective(n_cont)}

    design_metrics = {prefix: validate_design(prefix) for prefix in ("sandwich", "biasvar")}
    gradient_gate = float(_scalar(arrays["gradient_gate_max_relative_error"],
                                  "gradient_gate_max_relative_error"))
    _close(gradient_gate, dstate["biasvar"]["gradient_gate_max_relative_error"],
           f"{path}:native gradient gate")
    require(math.isfinite(gradient_gate) and gradient_gate <= 5e-5,
            f"{path}: placement gradient gate exceeds tolerance")

    # Bind recorded design count vectors to arm records as well as the NPZ.
    require(np.array_equal(arrays["q_total_cf_n_final"],
                           _native_vector(dstate["feasibility"]["n_cf"], keys,
                                          "q_total_cf", dtype=np.int64))
            and np.array_equal(arrays["opt_iw_n_final"],
                               _native_vector(dstate["opt_counts"], keys,
                                              "opt_iw", dtype=np.int64)),
            f"{path}: IW/final-q count vectors differ from native record")
    for name in ("q_total_cf_n_final", "opt_iw_n_final"):
        counts = np.asarray(arrays[name], dtype=np.int64)
        require(counts.shape == (K,) and int(counts.sum()) == n_fit
                and (counts >= h).all() and (counts <= h + A).all(),
                f"{path}:{name}: infeasible total counts")
    iw_counts = np.asarray(arrays["opt_iw_n_final"], dtype=np.int64)
    iw_coef = q ** 2 * a_tilde
    def iw_objective(counts: np.ndarray) -> float:
        require(np.all((counts > 0) | (iw_coef <= 0)), "positive IW coefficient has zero support")
        return float(np.sum(np.divide(iw_coef, counts, out=np.zeros_like(iw_coef),
                                      where=counts > 0)))
    iw_delta = _one_exchange_best_delta(iw_counts, h, A, iw_objective)
    require(iw_delta >= -1e-13, f"{path}: Opt-IW counts are not one-exchange optimal")
    for arm, prefix in (("sandwich_a_u", "sandwich"), ("biasvar_u", "biasvar")):
        require(np.array_equal(arrays[f"{prefix}_n_final"],
                               _native_vector(dstate["arms"][arm]["counts_final"], keys,
                                              arm, dtype=np.int64)),
                f"{path}: {arm} final counts differ from design state")

    # JSON fit-status records make nuisance estimation failures auditable.
    status_names = (
        "pilot_fit_status_json", "q_pilot_crossfit_status_json", "common_fit_status_json",
        "source_fit_status_json", "reference_fit_status_json",
        "reference_source_fit_status_json",
    )
    statuses = {name: _json_scalar(arrays[name], name) for name in status_names}
    require(statuses["pilot_fit_status_json"] == dstate["fit_diagnostics"]["pilot"]
            and statuses["q_pilot_crossfit_status_json"] == dstate["fit_diagnostics"]["q_pilot_crossfit"]
            and statuses["common_fit_status_json"] == dstate["fit_diagnostics"]["common_ridge"]
            and statuses["source_fit_status_json"] == dstate["fit_diagnostics"]["source_common_ridge"]
            and statuses["reference_fit_status_json"] == dstate["fit_diagnostics"]["reference"]
            and statuses["reference_source_fit_status_json"] == dstate["fit_diagnostics"]["reference_sources"],
            f"{path}: nuisance-fit status JSON differs from native record")
    def audit_fit_status(value: Any, label: str) -> None:
        if isinstance(value, Mapping):
            if "converged" in value:
                require(value.get("converged") is True
                        and value.get("hit_iteration_cap") is False,
                        f"{path}:{label}: nuisance fit failed convergence gate")
                weight_mass = finite_number(value.get("sample_weight_sum"),
                                            f"{path}:{label}.sample_weight_sum")
                gradient = finite_number(value.get("gradient_norm"),
                                         f"{path}:{label}.gradient_norm")
                assert weight_mass is not None and gradient is not None
                require(weight_mass > 0 and gradient >= 0,
                        f"{path}:{label}: invalid weight mass/gradient")
                if "gradient_norm_per_weight" in value:
                    per_weight = finite_number(value["gradient_norm_per_weight"],
                                               f"{path}:{label}.gradient_norm_per_weight")
                    threshold = finite_number(value.get("gradient_norm_per_weight_threshold"),
                                              f"{path}:{label}.threshold")
                    assert per_weight is not None and threshold is not None
                    _close(per_weight, gradient / weight_mass,
                           f"{path}:{label}: gradient-per-weight identity")
                    require(per_weight <= threshold,
                            f"{path}:{label}: gradient-per-weight threshold exceeded")
            for key, nested in value.items():
                audit_fit_status(nested, f"{label}.{key}")
        elif isinstance(value, list):
            for index, nested in enumerate(value):
                audit_fit_status(nested, f"{label}[{index}]")
    for name, status in statuses.items():
        audit_fit_status(status, name)
    source_modes = arrays["source_center_mode"].astype(str).tolist()
    require(source_modes == [statuses["source_fit_status_json"][key]["mode"] for key in keys],
            f"{path}: source fallback modes differ from status JSON")
    return {"sidecar_sha256": observed_file_hash, "rank": rank,
            "source_count": K, "objectives": design_metrics}


def verify_model_sidecar(path: Path, row: Mapping[str, Any], arm: str,
                         expected_rank: int | None = None,
                         require_accepted: bool = True) -> dict[str, Any]:
    require(path.is_file() and not path.is_symlink(), f"missing regular model sidecar {path}")
    fit = row["arms"][arm].get("fit", {})
    expected_file_hash = checked_sha(fit.get("model_sidecar_sha256"),
                                     f"{path}: accepted model sidecar hash")
    observed_file_hash = sha256_file(path)
    require(observed_file_hash == expected_file_hash,
            f"{path}: full model NPZ hash differs from accepted record")
    with np.load(path, allow_pickle=False) as model:
        required = {
            "coefficient", "converged", "iterations", "hit_iteration_cap",
            "gradient_norm", "sample_weight_sum", "gradient_norm_per_weight",
            "gradient_norm_per_weight_threshold", "effective_ridge",
            "warnings_json", "optimizer_message",
        }
        require(required.issubset(model.files), f"{path}: missing model fields {sorted(required-set(model.files))}")
        require(all(not np.asarray(model[name]).dtype.hasobject for name in model.files),
                f"{path}: object array is forbidden")
        for name in ("converged", "hit_iteration_cap"):
            require(np.asarray(model[name]).ndim == 0
                    and np.asarray(model[name]).dtype == np.dtype("bool"),
                    f"{path}: {name} must be a boolean scalar")
        require(np.asarray(model["iterations"]).ndim == 0
                and np.asarray(model["iterations"]).dtype == np.dtype("<i8"),
                f"{path}: iterations must be an int64 scalar")
        for name in ("gradient_norm", "sample_weight_sum", "gradient_norm_per_weight",
                     "gradient_norm_per_weight_threshold", "effective_ridge"):
            require(np.asarray(model[name]).ndim == 0
                    and np.asarray(model[name]).dtype == np.dtype("<f8"),
                    f"{path}: {name} must be a float64 scalar")
        for name in ("warnings_json", "optimizer_message"):
            require(np.asarray(model[name]).ndim == 0
                    and np.asarray(model[name]).dtype.kind in "US",
                    f"{path}: {name} must be a string scalar")
        require(np.asarray(model["coefficient"]).dtype == np.dtype("<f8"),
                f"{path}: coefficient must be float64")
        coefficient = np.asarray(model["coefficient"], dtype="<f8")
        require(coefficient.ndim == 1 and coefficient.size > 0
                and (expected_rank is None or coefficient.size == expected_rank)
                and np.isfinite(coefficient).all(), f"{path}: invalid coefficient vector")
        coefficient_hash = array_sha256(coefficient, "<f8")
        checked_sha(fit.get("coefficient_sha256"),
                    f"accepted row {arm}.fit.coefficient_sha256")
        require(coefficient_hash == fit["coefficient_sha256"],
                f"{path}: coefficient hash differs from accepted record")
        converged = bool(np.asarray(model["converged"]).item())
        iterations = int(np.asarray(model["iterations"]).item())
        hit_iteration_cap = bool(np.asarray(model["hit_iteration_cap"]).item())
        gradient_norm = float(np.asarray(model["gradient_norm"]).item())
        sample_weight_sum = float(np.asarray(model["sample_weight_sum"]).item())
        gradient_norm_per_weight = float(np.asarray(model["gradient_norm_per_weight"]).item())
        threshold = float(np.asarray(model["gradient_norm_per_weight_threshold"]).item())
        effective_ridge = float(np.asarray(model["effective_ridge"]).item())
        warnings_json = str(np.asarray(model["warnings_json"]).item())
        optimizer_message = str(np.asarray(model["optimizer_message"]).item())
        require(iterations >= 0 and all(math.isfinite(value) for value in (
                    gradient_norm, sample_weight_sum, gradient_norm_per_weight,
                    threshold, effective_ridge)), f"{path}: invalid fit diagnostics")
        require(sample_weight_sum > 0, f"{path}: fitted sample-weight mass is not positive")
        require(np.isclose(gradient_norm_per_weight,
                           gradient_norm / sample_weight_sum, rtol=2e-12, atol=1e-15),
                f"{path}: gradient_norm_per_weight identity fails")
        require(threshold > 0, f"{path}: nonpositive gradient acceptance threshold")
        _close(effective_ridge, 1.0 / (float(row["C"]) * sample_weight_sum),
               f"{path}: effective-ridge identity", rtol=2e-15, atol=0)
        if require_accepted:
            require(converged and not hit_iteration_cap,
                    f"{path}: primary fit did not converge before the iteration cap")
            require(np.isclose(sample_weight_sum, float(row["design_state"]["T_tot"]),
                               rtol=0, atol=1e-8),
                    f"{path}: primary fitted sample-weight mass differs from N_fit")
            require(gradient_norm_per_weight <= threshold,
                    f"{path}: primary gradient norm exceeds acceptance threshold")
            require(np.isclose(effective_ridge, float(row["design_state"]["fit_ridge_strength"]),
                               rtol=2e-15, atol=0),
                    f"{path}: primary effective ridge differs from design ridge")
        try:
            parsed_warnings = json.loads(warnings_json)
        except json.JSONDecodeError as exc:
            raise ContractError(f"{path}: warnings_json is not JSON") from exc
        require(isinstance(parsed_warnings, list), f"{path}: warnings_json is not a list")
        native_warnings = fit.get("warnings", [])
        native_message = str(fit.get("optimizer_message", ""))
        require(converged == bool(fit.get("converged"))
                and iterations == int(fit.get("iterations"))
                and hit_iteration_cap == bool(fit.get("hit_iteration_cap"))
                and np.isclose(gradient_norm, float(fit.get("gradient_norm")), rtol=0, atol=1e-15)
                and np.isclose(sample_weight_sum, float(fit.get("sample_weight_sum")), rtol=0, atol=1e-12)
                and np.isclose(gradient_norm_per_weight,
                               float(fit.get("gradient_norm_per_weight")), rtol=0, atol=1e-15)
                and np.isclose(threshold, float(fit.get("gradient_norm_per_weight_threshold")),
                               rtol=0, atol=1e-15)
                and np.isclose(effective_ridge, float(fit.get("effective_ridge")),
                               rtol=0, atol=1e-18)
                and parsed_warnings == native_warnings
                and optimizer_message == native_message,
                f"{path}: fit diagnostics differ from accepted record")
    return {
        "coefficient_sha256": coefficient_hash,
        "converged": converged,
        "iterations": iterations,
        "gradient_norm": gradient_norm,
        "gradient_norm_per_weight": gradient_norm_per_weight,
        "sample_weight_sum": sample_weight_sum,
        "effective_ridge": effective_ridge,
        "sidecar_sha256": observed_file_hash,
    }


@lru_cache(maxsize=256)
def _exact_sign_flip_cached(values: tuple[float, ...]) -> float:
    d = np.asarray(values, dtype=float)
    require(np.isfinite(d).all(), "nonfinite paired difference")
    require(len(d) <= 22, "exact sign-flip enumeration is limited to n<=22")
    observed = abs(float(d.sum()))
    total, extreme = 1 << len(d), 0
    bits = np.arange(len(d), dtype=np.uint64)
    for start in range(0, total, 1 << 16):
        stop = min(total, start + (1 << 16))
        ids = np.arange(start, stop, dtype=np.uint64)[:, None]
        signs = (((ids >> bits) & 1).astype(np.int8) * 2 - 1)
        extreme += int(np.count_nonzero(np.abs(signs @ d) >= observed - 1e-12))
    return extreme / total


def exact_sign_flip(values: Sequence[float]) -> float | None:
    d = np.asarray(values, dtype=float)
    if len(d) == 0:
        return None
    return _exact_sign_flip_cached(tuple(float(value) for value in d))


def bootstrap_ci(values: Sequence[float], reps: int = 2000) -> tuple[float | None, float | None]:
    d = np.asarray(values, dtype=float)
    if len(d) < 2:
        return None, None
    require(reps > 0, "bootstrap repetitions must be positive")
    rng = np.random.RandomState(0)
    draws = np.empty(reps, dtype=float)
    for index in range(reps):
        draws[index] = d[rng.randint(0, len(d), len(d))].mean()
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def bh_adjust(p_values: Sequence[float | None]) -> list[float]:
    # The declared family does not shrink when an arm is invalid: a missing
    # test enters as p=1, as in run_allocation.py.
    p = np.asarray([1.0 if value is None else float(value) for value in p_values])
    order = np.argsort(p, kind="stable")
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    output = np.empty(len(p), dtype=float)
    output[order] = np.minimum(ranked, 1.0)
    return output.tolist()


def compute_tests(record: Mapping[str, Any], generation_id: str,
                  bootstrap_reps: int, primary_lambda: float) -> list[dict[str, Any]]:
    cell_id = record_cell_id(record)
    targets = sorted(str(x) for x in record["config"]["targets"])
    require(len(targets) == 2,
            f"{cell_id}: confirmatory analysis requires exactly two targets")
    by_lambda: dict[float, dict[tuple[int, str], Mapping[str, Any]]] = defaultdict(dict)
    for row in record["per_seed"]:
        key = (int(row["seed"]), str(row["target"]))
        lam = float(row["lam"])
        require(key not in by_lambda[lam], f"{cell_id}: duplicate test row {lam}/{key}")
        by_lambda[lam][key] = row
    output: list[dict[str, Any]] = []
    primary_found = False
    for lam in sorted(by_lambda):
        lookup = by_lambda[lam]
        seeds = sorted(set.intersection(*(
            {seed for seed, target in lookup if target == wanted} for wanted in targets
        )))
        family_positions: list[int] = []
        for arm_a, arm_b in CONFIRMATORY_CONTRASTS:
            for metric in ("q_ll", "q_acc"):
                differences: list[float] = []
                used: list[int] = []
                scale = 100.0 if metric == "q_acc" else 1.0
                for seed in seeds:
                    target_differences = []
                    for target in targets:
                        row = lookup[(seed, target)]
                        a = row["arms"][arm_a].get(metric)
                        b = row["arms"][arm_b].get(metric)
                        if a is None or b is None or not math.isfinite(float(a)) or not math.isfinite(float(b)):
                            break
                        target_differences.append(scale * (float(a) - float(b)))
                    if len(target_differences) == len(targets):
                        differences.append(float(np.mean(target_differences)))
                        used.append(seed)
                ci_low, ci_high = bootstrap_ci(differences, bootstrap_reps)
                p_raw = exact_sign_flip(differences)
                output.append({
                    "export_schema": EXPORT_SCHEMA,
                    "generation_id": generation_id,
                    "cell": cell_id,
                    "lambda": lam,
                    "targets": canonical_json(targets),
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "metric": metric,
                    "unit": "percentage_points" if metric == "q_acc" else "logloss",
                    "contrast": "arm_a_minus_arm_b; averaged_over_targets_within_seed",
                    "better_direction": "positive" if metric == "q_acc" else "negative",
                    "n_complete": len(differences),
                    "seeds": canonical_json(used),
                    "mean_difference": float(np.mean(differences)) if differences else None,
                    "bootstrap95_low": ci_low,
                    "bootstrap95_high": ci_high,
                    "signflip_p_raw": p_raw,
                    "signflip_p_bh": None,
                    "bh_reject_0_05": None,
                    "multiplicity_family": (f"{cell_id}:lambda={primary_lambda:g}:"
                                            "3_contrasts_x_2_metrics"),
                    "multiplicity_status": ("pre-specified six-test family"
                                              if np.isclose(lam, primary_lambda, rtol=0, atol=1e-15)
                                              else "exploratory; no correction"),
                })
                if np.isclose(lam, primary_lambda, rtol=0, atol=1e-15):
                    family_positions.append(len(output) - 1)
        if np.isclose(lam, primary_lambda, rtol=0, atol=1e-15):
            primary_found = True
            require(len(family_positions) == 6,
                    f"{cell_id}: primary family does not contain six tests")
            expected_seeds = list(range(3100, 3120))
            for index in family_positions:
                require(output[index]["n_complete"] == 20
                        and json.loads(output[index]["seeds"]) == expected_seeds,
                        f"{cell_id}: primary test lacks all seeds 3100..3119")
                for field in ("mean_difference", "bootstrap95_low", "bootstrap95_high",
                              "signflip_p_raw"):
                    require(output[index][field] is not None
                            and math.isfinite(float(output[index][field])),
                            f"{cell_id}: primary test has nonfinite {field}")
            adjusted = bh_adjust([output[index]["signflip_p_raw"]
                                  for index in family_positions])
            for index, p_bh in zip(family_positions, adjusted):
                output[index]["signflip_p_bh"] = p_bh
                output[index]["bh_reject_0_05"] = bool(p_bh <= 0.05)
        else:
            require(not family_positions,
                    f"{cell_id}: exploratory lambda entered the primary family")
    require(primary_found, f"{cell_id}: primary lambda {primary_lambda:g} is absent")
    _validate_native_tests(record, output, primary_lambda)
    return output


def _validate_native_tests(record: Mapping[str, Any], computed: Sequence[Mapping[str, Any]],
                           primary_lambda: float) -> None:
    native = record.get("summary", {}).get("_target_average")
    require(isinstance(native, Mapping) and native.get("status") == "computed",
            f"{record_cell_id(record)}: missing computed native confirmatory summary")
    require(native.get("family", {}).get("complete_six_test_family") is True,
            f"{record_cell_id(record)}: native six-test family is incomplete")
    by_lam = native.get("by_lambda", {})
    primary_rows = [row for row in computed
                    if np.isclose(float(row["lambda"]), primary_lambda, rtol=0, atol=1e-15)]
    require(len(primary_rows) == 6, "computed primary family is not exactly six tests")
    for row in computed:
        block = by_lam.get(str(row["lambda"]))
        if block is None:
            # JSON can stringify 0.8 as 0.8 but retain a tolerant fallback.
            matches = [value for key, value in by_lam.items()
                       if np.isclose(float(key), float(row["lambda"]), rtol=0, atol=1e-15)]
            require(len(matches) == 1, "native summary lacks a unique lambda block")
            block = matches[0]
        key = f"{row['arm_a']}-{row['arm_b']}:{row['metric']}"
        expected = block.get("contrasts", {}).get(key)
        require(isinstance(expected, Mapping), f"native summary lacks contrast {key}")
        require(int(expected.get("n", -1)) == int(row["n_complete"]),
                f"native/computed denominator differs for {key}")
        for native_name, computed_name in (("mean", "mean_difference"),
                                           ("signflip_p_raw", "signflip_p_raw")):
            a, b = expected.get(native_name), row[computed_name]
            if a is None or (isinstance(a, float) and not math.isfinite(a)):
                require(b is None, f"native/computed null status differs for {key}")
            else:
                observed = float(b) if b is not None else None
                # Author-directed accommodation (2026-09-10): interpret each
                # immutable record's declared orientation.  Accepted records
                # store the log-loss contrast as "arm_b minus arm_a"
                # (positive favors arm_a); the exporter computes
                # arm_a_minus_arm_b, so the mean comparison negates the
                # computed value when the native row declares the reversed
                # orientation.  Sign-flip p-values are orientation-invariant.
                if (native_name == "mean" and observed is not None
                        and "arm_b minus arm_a" in str(expected.get("contrast_definition", ""))):
                    observed = -observed
                require(observed is not None and np.isclose(float(a), observed, rtol=0, atol=1e-12),
                        f"native/computed {native_name} differs for {key}")
        if np.isclose(float(row["lambda"]), primary_lambda, rtol=0, atol=1e-15):
            require(set(block.get("contrasts", {})) == {
                        f"{a}-{b}:{metric}" for a, b in CONFIRMATORY_CONTRASTS
                        for metric in ("q_ll", "q_acc")
                    }, "native primary family contains missing or extra tests")
            require(int(expected.get("n", -1)) == 20,
                    f"native primary denominator is not 20 for {key}")
            require(np.isclose(float(expected.get("signflip_p_bh")),
                               float(row["signflip_p_bh"]), rtol=0, atol=1e-12),
                    f"native/computed BH p-value differs for {key}")


def _arm_info(row: Mapping[str, Any], arm: str) -> Mapping[str, Any]:
    value = row["design_state"].get("arms", {}).get(arm, {})
    return value if isinstance(value, Mapping) else {}


def _weights(info: Mapping[str, Any]) -> Mapping[str, Any]:
    value = info.get("weights", {})
    return value if isinstance(value, Mapping) else {}


def _allocation_diagnostics(row: Mapping[str, Any], arm: str) -> Mapping[str, Any]:
    if arm == "sandwich_a_u":
        return row["design_state"].get("sandwich", {})
    if arm == "biasvar_u":
        return row["design_state"].get("biasvar", {})
    return {}


def build_tables(records: Sequence[tuple[Path, Mapping[str, Any], str]],
                 tests: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]],
                                                               list[dict[str, Any]],
                                                               list[dict[str, Any]]]:
    runs: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    for record_path, record, generation_id in records:
        record_hash = sha256_file(record_path)
        cell_id = record_cell_id(record)
        config_id = config_signature(record)
        manifest = record["config"]["manifest"]
        spectrum_threshold = float(
            manifest["design"]["spectrum_diagnostic_threshold_relative"]
        )
        for row in sorted(record["per_seed"], key=_row_key):
            dstate = row["design_state"]
            sources = sorted(dstate["q"], key=str)
            for arm in sorted(row["arms"]):
                entry = row["arms"][arm]
                info = _arm_info(row, arm)
                weights = _weights(info)
                allocation = _allocation_diagnostics(row, arm)
                fit = entry.get("fit", {}) if isinstance(entry, Mapping) else {}
                counts_batch = info.get("counts_batch", {})
                counts_final = info.get("counts_final", {})
                n2 = int(dstate["n2"])
                n_fit = int(dstate["T_tot"])
                realized_batch_mixture = ({key: int(value) / n2
                                           for key, value in counts_batch.items()}
                                          if n2 > 0 and counts_batch else {})
                realized_final_mixture = ({key: int(value) / n_fit
                                           for key, value in counts_final.items()}
                                          if n_fit > 0 and counts_final else {})
                run_id = sha256_object({
                    "record_sha256": record_hash,
                    "cell": cell_id,
                    "seed": int(row["seed"]),
                    "target": str(row["target"]),
                    "lambda": float(row["lam"]),
                    "spectrum_threshold": spectrum_threshold,
                    "arm": arm,
                })
                runs.append({
                    "export_schema": EXPORT_SCHEMA,
                    "native_schema": NATIVE_SCHEMA,
                    "generation_id": generation_id,
                    "normalized_run_id": run_id,
                    "native_record_sha256": record_hash,
                    "configuration_sha256": config_id,
                    "native_run_id": str(record.get("run_id", "")),
                    "cell": cell_id,
                    "dataset": str(record["cell"].get("dataset", "")),
                    "encoder": str(record["cell"].get("encoder", "")),
                    "seed": int(row["seed"]),
                    "target": str(row["target"]),
                    "lambda": float(row["lam"]),
                    "requested_budget": int(row["T"]),
                    "fit_budget": int(dstate["T_tot"]),
                    "pilot_fit_count": int(dstate["n1_ks"]),
                    "batch_count": int(dstate["n2"]),
                    "arm_id": arm,
                    "valid": bool(info.get("valid", entry.get("q_acc") is not None)),
                    "invalid_reason": info.get("reason"),
                    "ridge_C": float(row["C"]),
                    "q_accuracy": entry.get("q_acc"),
                    "q_logloss": entry.get("q_ll"),
                    "target_accuracy": entry.get("target_acc"),
                    "n_target_labels": int(entry.get("n_target_labels", 0)),
                    "selection_sha256": entry.get("selection_sha256"),
                    "selected_rows": int(entry.get("selected_rows", dstate["n2"])),
                    "pi_json": canonical_json(dstate["pi"]),
                    "q_json": canonical_json(dstate["q"]),
                    "continuous_batch_mixture_json": canonical_json(
                        allocation.get("m_cont", info.get("m", {}))
                    ),
                    "realized_batch_counts_json": canonical_json(info.get("counts_batch", {})),
                    "realized_final_counts_json": canonical_json(info.get("counts_final", {})),
                    "realized_batch_mixture_json": canonical_json(realized_batch_mixture),
                    "realized_final_mixture_json": canonical_json(realized_final_mixture),
                    "q_continuously_feasible": bool(dstate["feasibility"]["q_continuously_feasible"]),
                    "q_integer_exact": bool(dstate["feasibility"]["q_integer_exact"]),
                    "q_l1_residual": float(dstate["feasibility"]["l1"]),
                    "cap_sources_json": canonical_json(info.get("cap_hit", [])),
                    "selection_scheme": info.get("selection_scheme"),
                    "weight_definition": info.get("weight_definition"),
                    "weight_raw_sum": (float(weights["mean_raw"]) * int(dstate["T_tot"])
                                       if weights.get("mean_raw") is not None else None),
                    "weight_normalization_factor": (1.0 / float(weights["mean_raw"])
                                                    if weights.get("mean_raw") not in (None, 0) else None),
                    "weight_ess": weights.get("ess"),
                    "weight_ess_fraction": weights.get("ess_fraction"),
                    "weight_max": weights.get("max"),
                    "weight_p99": weights.get("p99"),
                    "weight_cv": weights.get("cv"),
                    "spectrum_diagnostic_threshold_relative": spectrum_threshold,
                    "raw_spectrum_below_threshold_fraction": float(dstate["hessian_floor_fraction"]),
                    "common_reference_design_score": info.get("common_reference_design_score"),
                    "design_objective_cont": allocation.get("objective", {}).get("continuous"),
                    "design_objective_rounded": allocation.get("objective", {}).get("rounded"),
                    "design_objective_final": allocation.get("objective", {}).get("final"),
                    "design_placement_cont": allocation.get("components", {}).get("continuous", {}).get("placement"),
                    "design_variance_cont": allocation.get("components", {}).get("continuous", {}).get("variance"),
                    "design_total_cont": allocation.get("components", {}).get("continuous", {}).get("total"),
                    "fit_converged": fit.get("converged"),
                    "fit_iterations": fit.get("iterations"),
                    "fit_gradient_norm": fit.get("gradient_norm"),
                    "coefficient_sha256": fit.get("coefficient_sha256"),
                })
                contrib = info.get("deployment_excess_risk_contribution_by_source", {})
                contrib_trace = info.get("variance_trace_term_by_source", {})
                contrib_fpc = info.get("fpc_variance_trace_term_by_source", {})
                for source in sources:
                    source_rows.append({
                        "export_schema": EXPORT_SCHEMA,
                        "generation_id": generation_id,
                        "normalized_run_id": run_id,
                        "cell": cell_id,
                        "seed": int(row["seed"]),
                        "target": str(row["target"]),
                        "lambda": float(row["lam"]),
                        "arm_id": arm,
                        "source": source,
                        "pi": float(dstate["pi"][source]),
                        "q": float(dstate["q"][source]),
                        "pilot_count": int(dstate["h"][source]),
                        "remaining_capacity": int(dstate["A"][source]),
                        "source_upper_bound": int(dstate["h"][source]) + int(dstate["A"][source]),
                        "batch_count": (int(counts_batch[source]) if source in counts_batch else None),
                        "final_count": (int(counts_final[source]) if source in counts_final else None),
                        "count_status": ("recorded" if source in counts_final
                                         else "not_recorded_for_native_arm"),
                        "a_hat": dstate.get("a_hat", {}).get(source),
                        "a_tilde": dstate.get("a_tilde", {}).get(source),
                        "a_ref": dstate.get("a_ref", {}).get(source),
                        "deployment_excess_risk_contribution": contrib.get(source),
                        "variance_trace_term": contrib_trace.get(source),
                        "fpc_variance_trace_term": contrib_fpc.get(source),
                        "cap_hit": source in info.get("cap_hit", []),
                    })
    runs.sort(key=lambda x: (x["cell"], x["spectrum_diagnostic_threshold_relative"], x["seed"],
                             x["target"], x["lambda"], x["arm_id"]))
    source_rows.sort(key=lambda x: (x["cell"], x["seed"], x["target"],
                                    x["lambda"], x["arm_id"], x["source"]))
    summary = build_summary(runs, tests)
    return runs, source_rows, summary


def build_summary(runs: Sequence[Mapping[str, Any]],
                  tests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in runs:
        key = (row["generation_id"], row["cell"], row["spectrum_diagnostic_threshold_relative"],
               row["target"], row["lambda"], row["arm_id"])
        grouped[key].append(row)
    for key in sorted(grouped):
        generation, cell, spectrum_threshold, target, lam, arm = key
        rows = grouped[key]
        for metric, unit, source in (
            ("q_logloss", "logloss", "q_logloss"),
            ("q_accuracy", "proportion", "q_accuracy"),
            ("target_accuracy", "proportion", "target_accuracy"),
        ):
            values = [float(row[source]) for row in rows if row[source] is not None]
            ci_low, ci_high = bootstrap_ci(values)
            output.append({
                "row_type": "absolute",
                "generation_id": generation,
                "cell": cell,
                "spectrum_threshold": spectrum_threshold,
                "target": target,
                "lambda": lam,
                "arm_id": arm,
                "arm_a": None,
                "arm_b": None,
                "metric": metric,
                "unit": unit,
                "n": len(values),
                "mean": float(np.mean(values)) if values else None,
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "bootstrap95_low": ci_low,
                "bootstrap95_high": ci_high,
                "signflip_p_raw": None,
                "signflip_p_bh": None,
                "bh_reject_0_05": None,
                "status": "complete" if len(values) == len(rows) else "incomplete",
            })
    for test in tests:
        output.append({
            "row_type": "confirmatory_contrast",
            "generation_id": test["generation_id"],
            "cell": test["cell"],
            "spectrum_threshold": None,
            "target": "__target_average__",
            "lambda": test["lambda"],
            "arm_id": None,
            "arm_a": test["arm_a"],
            "arm_b": test["arm_b"],
            "metric": test["metric"],
            "unit": test["unit"],
            "n": test["n_complete"],
            "mean": test["mean_difference"],
            "sd": None,
            "bootstrap95_low": test["bootstrap95_low"],
            "bootstrap95_high": test["bootstrap95_high"],
            "signflip_p_raw": test["signflip_p_raw"],
            "signflip_p_bh": test["signflip_p_bh"],
            "bh_reject_0_05": test["bh_reject_0_05"],
            "status": test["multiplicity_status"],
        })
    output.sort(key=lambda x: tuple("" if x.get(name) is None else str(x.get(name))
                                    for name in ("cell", "row_type", "spectrum_threshold", "target",
                                                 "lambda", "arm_id", "arm_a", "metric")))
    return output


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), f"refusing to write empty CSV {path.name}")
    columns = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n",
                                extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _write_parquet(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), f"refusing to write empty Parquet file {path.name}")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Parquet export requires pyarrow (tested interface: pyarrow.Table.from_pylist "
            "and pyarrow.parquet.write_table); install it in the run environment"
        ) from exc
    table = pa.Table.from_pylist(list(rows))
    pq.write_table(table, path, compression="zstd", use_dictionary=False,
                   write_statistics=True, version="2.6")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def _copy_verified(source: Path, destination: Path, expected_hash: str) -> None:
    require(sha256_file(source) == expected_hash, f"source changed while exporting: {source}")
    shutil.copyfile(source, destination)
    require(sha256_file(destination) == expected_hash, f"copy verification failed: {destination}")


def export_bundle(record_paths: Sequence[Path], output: Path,
                  selection_map: Mapping[Path, Path] | None = None,
                  model_map: Mapping[Path, Path] | None = None,
                  basis_map: Mapping[Path, Path] | None = None,
                  design_map: Mapping[Path, Path] | None = None,
                  *, allow_incomplete_artifacts: bool = False,
                  bootstrap_reps: int = 2000,
                  primary_lambda: float = 0.8,
                  inferential: bool = True,
                  parquet_writer=_write_parquet) -> Path:
    require(record_paths, "at least one native record is required")
    output = output.resolve()
    require(not output.exists(), f"output already exists; refusing overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    selection_map = {Path(k).resolve(): Path(v).resolve()
                     for k, v in (selection_map or {}).items()}
    model_map = {Path(k).resolve(): Path(v).resolve()
                 for k, v in (model_map or {}).items()}
    basis_map = {Path(k).resolve(): Path(v).resolve()
                 for k, v in (basis_map or {}).items()}
    design_map = {Path(k).resolve(): Path(v).resolve()
                  for k, v in (design_map or {}).items()}
    loaded: list[tuple[Path, dict[str, Any], str]] = []
    seen_logical: set[tuple[Any, ...]] = set()
    exporter_hash = sha256_file(Path(__file__).resolve())
    for raw_path in record_paths:
        path = raw_path.resolve()
        record = load_record(path)
        generation_id = sha256_object({
            "export_schema": EXPORT_SCHEMA,
            "exporter_sha256": exporter_hash,
            "native_record_sha256": sha256_file(path),
        })
        diagnostic_threshold = float(
            record["config"]["manifest"]["design"]["spectrum_diagnostic_threshold_relative"]
        )
        config_id = config_signature(record)
        for row in record["per_seed"]:
            for arm in row["arms"]:
                logical = (record_cell_id(record), config_id, int(row["T"]), diagnostic_threshold, int(row["seed"]),
                           str(row["target"]), float(row["lam"]), str(arm))
                require(logical not in seen_logical,
                        f"duplicate logical normalized run across records: {logical}")
                seen_logical.add(logical)
        loaded.append((path, record, generation_id))
    loaded.sort(key=lambda x: (record_cell_id(x[1]), str(x[0])))
    missing_design_maps = [str(path) for path, _, _ in loaded if path not in design_map]
    require(not missing_design_maps,
            "strict --design-map is required for every native record; missing: "
            + ", ".join(missing_design_maps))

    tests: list[dict[str, Any]] = []
    if inferential:
        for _, record, generation_id in loaded:
            tests.extend(compute_tests(record, generation_id, bootstrap_reps, primary_lambda))
        test_rows: list[dict[str, Any]] = tests
    else:
        test_rows = [
            {
                "export_schema": EXPORT_SCHEMA,
                "cell": record_cell_id(record),
                "generation_id": generation_id,
                "status": "NOT_APPLICABLE_DESCRIPTIVE_EXPORT",
                "reason": "no hypothesis tests were computed",
            }
            for _, record, generation_id in loaded
        ]
    runs, sources, summary = build_tables(loaded, tests)

    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    incomplete: list[dict[str, Any]] = []
    try:
        for directory in ("selected_indices", "models", "bases", "design_state", "manifests/native",
                          "manifests/normalized", "figures"):
            (staging / directory).mkdir(parents=True, exist_ok=True)
        parquet_writer(staging / "runs.parquet", runs)
        parquet_writer(staging / "source_diagnostics.parquet", sources)
        _write_csv(staging / "tests.csv", test_rows)
        _write_csv(staging / "summary.csv", summary)

        for record_path, record, generation_id in loaded:
            record_hash = sha256_file(record_path)
            native_name = f"{record_cell_id(record)}_{record_hash}.json"
            _copy_verified(record_path, staging / "manifests/native" / native_name, record_hash)
            dump_root = selection_map.get(record_path)
            sidecar_root = model_map.get(record_path)
            basis_root = basis_map.get(record_path)
            design_root = design_map[record_path]
            for row in sorted(record["per_seed"], key=_row_key):
                row_token = (f"{generation_id}_s{int(row['seed'])}_"
                             f"{safe_token(row['target'])}_lam{float(row['lam']):g}")
                selection_meta: Mapping[str, Any] | None = None
                if dump_root is None:
                    incomplete.append({"record": str(record_path), "row": row_token,
                                       "field": "selected_indices",
                                       "reason": "no --selection-map entry"})
                else:
                    dump_path = dump_root / _selection_dump_name(row)
                    selection_meta = verify_selection_dump(
                        dump_path, row, tuple(sorted(row["arms"])), require_valid=False)
                    destination = staging / "selected_indices" / f"{row_token}.npz"
                    _copy_verified(dump_path, destination, selection_meta["dump_sha256"])
                basis_meta: Mapping[str, Any] | None = None
                basis_hash = row.get("design_state", {}).get("basis_sha256")
                if basis_root is None:
                    incomplete.append({"record": str(record_path), "row": row_token,
                                       "field": "basis", "reason": "no --basis-map entry"})
                elif not is_sha256(basis_hash):
                    incomplete.append({"record": str(record_path), "row": row_token,
                                       "field": "design_state.basis_sha256",
                                       "reason": "not recorded by run_allocation.py"})
                else:
                    basis_path = basis_root / _basis_sidecar_name(row)
                    basis_meta = verify_basis_sidecar(basis_path, row)
                    destination = staging / "bases" / f"{row_token}.npz"
                    _copy_verified(basis_path, destination, basis_meta["sidecar_sha256"])
                design_path = design_root / _design_sidecar_name(row)
                design_meta = verify_design_sidecar(design_path, row)
                design_destination = staging / "design_state" / f"{row_token}.npz"
                _copy_verified(design_path, design_destination, design_meta["sidecar_sha256"])
                for arm in sorted(row["arms"]):
                    model_meta: Mapping[str, Any] | None = None
                    entry = row["arms"][arm]
                    arm_info = row.get("design_state", {}).get("arms", {}).get(arm, {})
                    invalid_by_design = (
                        entry.get("q_acc") is None
                        and entry.get("q_ll") is None
                        and arm_info.get("valid") is False
                    )
                    if invalid_by_design:
                        model_meta = None
                    elif sidecar_root is None:
                        incomplete.append({"record": str(record_path), "row": row_token,
                                           "arm": arm, "field": "fit_model",
                                           "reason": "no --model-map entry"})
                    else:
                        sidecar_path = sidecar_root / _model_sidecar_name(row, arm)
                        model_meta = verify_model_sidecar(
                            sidecar_path, row, arm,
                            expected_rank=expected_model_dimension(record),
                            require_accepted=arm in PRIMARY_ARMS,
                        )
                        destination = staging / "models" / f"{row_token}_{safe_token(arm)}.npz"
                        _copy_verified(sidecar_path, destination, model_meta["sidecar_sha256"])
                    normalized_manifest = _normalized_manifest(
                        record_path, record, row, arm, generation_id,
                        exporter_hash, selection_meta, model_meta, basis_hash,
                        basis_meta, design_meta, invalid_by_design
                    )
                    manifest_name = sha256_object(normalized_manifest)
                    _write_json(staging / "manifests/normalized" / f"{manifest_name}.json",
                                normalized_manifest)

        if incomplete and not allow_incomplete_artifacts:
            sample = "; ".join(f"{item.get('field')}: {item.get('reason')}"
                               for item in incomplete[:4])
            raise ContractError(
                f"strict output contract is incomplete ({len(incomplete)} items): {sample}. "
                "run_allocation.py must store basis/model state and complete selection "
                "dumps; use --allow-incomplete-artifacts only for explicitly provisional tables"
            )
        completeness = {
            "export_schema": EXPORT_SCHEMA,
            "status": "COMPLETE" if not incomplete else "INCOMPLETE_EXPLICIT_WAIVER",
            "allow_incomplete_artifacts": bool(allow_incomplete_artifacts),
            "missing_count": len(incomplete),
            "missing": incomplete,
        }
        _write_json(staging / "manifests/schema_completeness.json", completeness)
        files = []
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                files.append({"path": path.relative_to(staging).as_posix(),
                              "sha256": sha256_file(path), "bytes": path.stat().st_size})
        export_manifest = {
            "export_schema": EXPORT_SCHEMA,
            "inference_mode": "six-test" if inferential else "descriptive-only",
            "exporter_sha256": exporter_hash,
            "generation_ids": [item[2] for item in loaded],
            "native_records": [{"path": str(path), "sha256": sha256_file(path)}
                               for path, _, _ in loaded],
            "deterministic_created_from_native_records": True,
            "tables": {"runs_rows": len(runs), "source_diagnostic_rows": len(sources),
                       "tests_rows": len(test_rows), "summary_rows": len(summary)},
            "schema_completeness": completeness["status"],
            "files_excluding_this_manifest": files,
        }
        _write_json(staging / "manifests/export_manifest.json", export_manifest)
        os.replace(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return output


def _normalized_manifest(record_path: Path, record: Mapping[str, Any],
                         row: Mapping[str, Any], arm: str, generation_id: str,
                         exporter_hash: str, selection_meta: Mapping[str, Any] | None,
                         model_meta: Mapping[str, Any] | None,
                         basis_hash: str | None,
                         basis_meta: Mapping[str, Any] | None,
                         design_meta: Mapping[str, Any],
                         invalid_by_design: bool = False) -> dict[str, Any]:
    native = record["config"]["manifest"]
    dstate = row["design_state"]
    entry = row["arms"][arm]
    info = _arm_info(row, arm)
    weights = _weights(info)
    panel = dstate["row_index_hashes"]
    split_hash = sha256_object(panel)
    allocation = _allocation_diagnostics(row, arm)
    continuous_batch_mixture = allocation.get("m_cont", info.get("m", {}))
    realized_batch = info.get("counts_batch", {})
    realized_final = info.get("counts_final", {})
    model_missing = model_meta is None
    return {
        "schema_version": NATIVE_SCHEMA,
        "normalized_export_schema": EXPORT_SCHEMA,
        "experiment_id": f"{record.get('run_id', '')}:{record_cell_id(record)}",
        "generation_id": generation_id,
        "code_commit": native.get("code_commit"),
        "created_utc": record.get("provenance", {}).get("started"),
        "environment": native.get("environment", {}),
        "data": {
            "dataset": record["cell"].get("dataset"),
            "encoder": record["cell"].get("encoder"),
            "cache_sha256": native["data"]["cache_sha256"],
            "split_sha256": split_hash,
            "source_ids": sorted(dstate["q"], key=str),
            "source_candidate_counts": dstate["A"],
        },
        "design": {
            "target_source": row["target"],
            "lambda": float(row["lam"]),
            "pi": dstate["pi"],
            "q": dstate["q"],
            "total_budget": int(row["T"]),
            "fit_budget": int(dstate["T_tot"]),
            "pilot_budget": int(row["T"]) - int(dstate["n2"]),
            "pilot_fit_count": int(dstate["n1_ks"]),
            "arm_id": arm,
            "rank": int(record["config"]["rank"]),
            "model_feature_dimension": expected_model_dimension(record),
            "basis_sha256": basis_hash if is_sha256(basis_hash) else None,
            "source_lower_bounds": dstate["h"],
            "source_upper_bounds": {k: int(dstate["h"][k]) + int(dstate["A"][k]) for k in dstate["h"]},
            "continuous_batch_mixture": continuous_batch_mixture,
            "realized_batch_counts": realized_batch,
            "realized_final_counts": realized_final,
            "q_continuously_feasible": bool(dstate["feasibility"]["q_continuously_feasible"]),
            "q_integer_exact": bool(dstate["feasibility"]["q_integer_exact"]),
            "q_l1_residual": float(dstate["feasibility"]["l1"]),
            "cap_sources": info.get("cap_hit", []),
        },
        "estimation": {
            "ridge_C": float(row["C"]),
            "effective_fit_ridge": dstate.get("fit_ridge_strength"),
            "ridge_selection_metric": native["design"].get("ridge_selection_metric"),
            "score_crossfit_folds": native["design"].get("score_crossfit_folds"),
            "spectrum_diagnostic_threshold_relative": native["design"]["spectrum_diagnostic_threshold_relative"],
            "raw_spectrum_below_threshold_fraction": dstate["hessian_floor_fraction"],
            "source_shrinkage": native["design"].get("source_shrinkage"),
            "a_hat": dstate.get("a_hat", {}),
            "a_tilde": dstate.get("a_tilde", {}),
            "a_pool": dstate.get("a_pool"),
            "a_ref": dstate.get("a_ref", {}),
            "objective": allocation.get("objective", {}),
            "objective_components": allocation.get("components", {}),
        },
        "weights": {
            "definition": info.get("weight_definition"),
            "selection_scheme": info.get("selection_scheme"),
            "raw_sum": (float(weights["mean_raw"]) * int(dstate["T_tot"])
                        if weights.get("mean_raw") is not None else None),
            "normalization_factor": (1.0 / float(weights["mean_raw"])
                                     if weights.get("mean_raw") not in (None, 0) else None),
            "ess": weights.get("ess"),
            "ess_fraction": weights.get("ess_fraction"),
            "max": weights.get("max"),
            "p99": weights.get("p99"),
            "cv": weights.get("cv"),
            "raw_sha256": weights.get("raw_sha256"),
            "normalized_sha256": weights.get("normalized_sha256"),
        },
        "rng": {
            "base_seed": int(row["seed"]),
            "split_stream": native["rng"].get("splits"),
            "pilot_stream": native["rng"].get("pilot"),
            "allocation_stream": native["rng"].get("added_arms"),
            "outcome_stream": native["rng"].get("outcome", "fixed observed labels"),
        },
        "fit": {
            "converged": None if model_missing else model_meta["converged"],
            "iterations": None if model_missing else model_meta["iterations"],
            "gradient_norm": None if model_missing else model_meta["gradient_norm"],
            "gradient_norm_per_weight": (None if model_missing else
                                           model_meta["gradient_norm_per_weight"]),
            "sample_weight_sum": None if model_missing else model_meta["sample_weight_sum"],
            "effective_ridge": None if model_missing else model_meta["effective_ridge"],
            "coefficient_sha256": None if model_missing else model_meta["coefficient_sha256"],
            "status": ("invalid_by_declared_support_rule" if invalid_by_design
                       else "not_recorded_by_native_driver" if model_missing
                       else "verified_sidecar"),
        },
        "metrics": {
            "q_logloss": entry.get("q_ll"),
            "q_accuracy": entry.get("q_acc"),
            "placement_proxy": info.get("common_reference_design_score"),
            "design_objective_cont": allocation.get("objective", {}).get("continuous"),
            "design_objective_rounded": allocation.get("objective", {}).get("rounded"),
            "design_objective_final": allocation.get("objective", {}).get("final"),
        },
        "artifacts": {
            "pilot_indices_sha256": panel["pilot_fit_sha256"],
            "batch_indices_sha256": entry["selection_sha256"],
            "test_indices_sha256": panel["test_sha256"],
            "selection_dump_sha256": (selection_meta or {}).get("dump_sha256"),
            "basis_sidecar_sha256": (basis_meta or {}).get("sidecar_sha256"),
            "model_sidecar_sha256": (model_meta or {}).get("sidecar_sha256"),
            "design_state_sidecar_sha256": design_meta["sidecar_sha256"],
            "native_result_sha256": sha256_file(record_path),
            "native_script_sha256": native["script_sha256"],
            "native_base_script_sha256": native["base_script_sha256"],
            "exporter_sha256": exporter_hash,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, nargs="+", required=True,
                        help="run_allocation.py JSON records (schema 2.4)")
    parser.add_argument("--out", type=Path, required=True,
                        help="new output directory; existing paths are refused")
    parser.add_argument("--selection-map", action="append", default=[], metavar="RECORD=DIR",
                        help="selection-only NPZ directory for one exact record")
    parser.add_argument("--model-map", action="append", default=[], metavar="RECORD=DIR",
                        help="fit-state NPZ sidecar directory for one exact record")
    parser.add_argument("--basis-map", action="append", default=[], metavar="RECORD=DIR",
                        help="basis NPZ sidecar directory for one exact record")
    parser.add_argument("--design-map", action="append", required=True, metavar="RECORD=DIR",
                        help="required design-state NPZ sidecar directory for one exact record")
    parser.add_argument("--allow-incomplete-artifacts", action="store_true",
                        help="explicit provisional waiver for absent selection/model/basis artifacts")
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--primary-lambda", type=float, default=0.8)
    parser.add_argument(
        "--descriptive", action="store_true",
        help="export absolute metrics and artifacts without hypothesis tests",
    )
    args = parser.parse_args()
    result = export_bundle(
        args.records,
        args.out,
        _parse_path_map(args.selection_map),
        _parse_path_map(args.model_map),
        _parse_path_map(args.basis_map),
        _parse_path_map(args.design_map),
        allow_incomplete_artifacts=args.allow_incomplete_artifacts,
        bootstrap_reps=args.bootstrap_reps,
        primary_lambda=args.primary_lambda,
        inferential=not args.descriptive,
    )
    print(f"PASS: normalized export written to {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
