"""Bounded, restartable Round3 experiment registration (no training on import).

The plan records choices; it is not an approval workflow. New combinations and
confirmation choices are registered from development evidence through this CLI.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
SCHEMA = "CASE69_ROUND3_JOB_V1"
PLAN_SCHEMA = "CASE69_ROUND3_PLAN_V1"
BASE_CONFIG = {
    "federation_mode": "none", "federation_step": 0.1, "proximal_mu": 0.001,
    "graph_mode": "original", "safety_mode": "off", "fixed_lambda": 10.0,
    "entropy_mode": "shared", "cost_encoder_hidden_dim": 64,
}
CANDIDATE_OVERRIDES = {
    "ANCHOR000": {},
    "F_small_step": {"federation_mode": "small_step"},
    "F_proximal": {"federation_mode": "proximal"},
    "G_fixed": {"graph_mode": "fixed_electrical"},
    "G_boundary_mlp": {"graph_mode": "boundary_mlp"},
    "G_boundary_gat": {"graph_mode": "boundary_gat"},
    "S_fixed": {"safety_mode": "fixed"},
    "S_independent": {"safety_mode": "independent_encoder"},
    "E_per_region": {"entropy_mode": "per_region"},
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n"); out.flush(); os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def register_once(path, value):
    """Idempotent registration, with no silent reuse of an experiment identity."""
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Registered identity differs: {path}; use a new experiment root")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".register.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n"); out.flush(); os.fsync(out.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if read(path) != value:
                raise ValueError(f"Concurrent registration differs: {path}")
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def valid_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", value):
        raise ValueError("Invalid candidate/job identity")
    return value


def validate_config(value):
    if set(value) != set(BASE_CONFIG):
        raise ValueError("Candidate config requires exactly the registered mechanism fields")
    choices = {
        "federation_mode": {"none", "small_step", "proximal"},
        "graph_mode": {"original", "fixed_electrical", "boundary_mlp", "boundary_gat"},
        "safety_mode": {"off", "lagrangian", "fixed", "independent_encoder"},
        "entropy_mode": {"shared", "per_region"},
    }
    for key, allowed in choices.items():
        if value[key] not in allowed:
            raise ValueError(f"Unsupported {key}: {value[key]}")
    for key in ("federation_step", "proximal_mu", "fixed_lambda"):
        if isinstance(value[key], bool) or not isinstance(value[key], (int, float)) or not math.isfinite(value[key]):
            raise ValueError(f"{key} must be finite")
    if not 0 < value["federation_step"] <= 1 or value["proximal_mu"] < 0 or value["fixed_lambda"] < 0:
        raise ValueError("Invalid mechanism strength")
    if type(value["cost_encoder_hidden_dim"]) is not int or value["cost_encoder_hidden_dim"] <= 0:
        raise ValueError("cost_encoder_hidden_dim must be a positive integer")
    return copy.deepcopy(value)


def full_config(candidate):
    if candidate not in CANDIDATE_OVERRIDES:
        raise ValueError(f"Unknown initial candidate: {candidate}")
    return validate_config({**BASE_CONFIG, **CANDIDATE_OVERRIDES[candidate]})


def seeded_values(namespace, count, excluded=()):
    excluded = set(excluded); result = []; index = 0
    while len(result) < count:
        seed = int.from_bytes(hashlib.sha256(f"{namespace}-{index}".encode()).digest()[:8], "big") % (2**31 - 1000)
        index += 1
        if seed not in excluded and seed not in result:
            result.append(seed)
    return result


def load_plan(root):
    plan = read(Path(root) / "plan_lock.json")
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("Wrong Round3 plan schema")
    if digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan.get("plan_sha256"):
        raise ValueError("Plan hash mismatch")
    return plan


def job_record(plan, candidate, config, seed, stage):
    root = Path(plan["root"])
    config = validate_config(config)
    cid = valid_id(candidate)
    ident = f"R3_{stage}_{cid}_s{seed}"
    gate = root / "gates" / "runtime.json"
    job = {
        "schema": SCHEMA, "job_id": ident, "candidate_id": cid,
        "candidate_config": config, "candidate_config_sha256": digest(config),
        "job_kind": "train", "stage": stage, "seed_role": stage, "seed": int(seed),
        "context": True, "bus": True, "cost_sidecar": True,
        "g": config["graph_mode"] in ("fixed_electrical", "boundary_gat"),
        "f": config["federation_mode"] != "none", "s": config["safety_mode"] != "off",
        "init_alpha": 0.05, "epochs": 200, "steps_per_epoch": 96,
        "backend": plan["module_backend"], "power_flow_backend": plan["module_power_flow_backend"],
        "python_executable": plan["module_python"],
        "root": str(root), "output_root": str(root / "runs" / ident),
        "recipe_source": str(PACKAGE / "13_causal_followup_20261114/references/full111_completed_summary.json"),
        "gate_receipt": str(gate), "requires_gates": [{"path": str(gate), "status": "PASS"}],
        "backup_target": plan["backup_target"],
        "backup_gate_receipt": str(root / "gates" / "backup.json"),
        "plan_lock_path": str(root / "plan_lock.json"), "plan_lock_sha256": plan["plan_sha256"],
        "evaluation_splits": ["development"] + (["holdout"] if stage == "confirmation" else []),
        "evaluation_noise_k": [0.0, 0.5, 1.0], "primary_mode": "deterministic",
        "evaluation_scene_manifest": str(root / "inputs" / "scene_registration.json"),
        "stage_final_test": stage == "confirmation", "training_budget_reservation_steps": 19200,
        "control_budget": stage == "control", "depends_on": [],
    }
    job["job_lock_sha256"] = digest(job)
    return job


def put_jobs(plan, jobs):
    paths = []
    existing = all_jobs(plan["root"])
    by_id = {job["job_id"]: job for job in existing}
    for job in jobs:
        previous = by_id.get(job["job_id"])
        if previous is not None and previous != job:
            raise ValueError("Existing job identity cannot change")
        by_id[job["job_id"]] = job
    counts = {stage: sum(x["stage"] == stage for x in by_id.values())
              for stage in ("control", "development", "combination", "confirmation")}
    limits = {"control": 2, "development": 16, "combination": 4, "confirmation": 12}
    if any(counts[s] > limits[s] for s in counts):
        raise ValueError(f"Registered job budget exceeded: {counts}")
    for job in jobs:
        path = Path(plan["root"]) / job["stage"] / "jobs" / (job["job_id"] + ".json")
        paths.append(str(register_once(path, job)))
    return paths


def all_jobs(root):
    return [read(path) for path in sorted(Path(root).glob("*/jobs/*.json"))]


def initialize(root, *, backend="cpu", pf_backend=None, python=None, backup_target=None):
    root = Path(root).expanduser().resolve()
    spec = read(HERE / "experiment_plan.json")
    pf_backend = pf_backend or "pandapower_cpu"
    if backend not in ("cpu", "cuda") or pf_backend not in ("pandapower_cpu", "cuda"):
        raise ValueError("Unknown neural or power-flow backend")
    if backend == "cpu" and pf_backend == "cuda":
        raise ValueError("CUDA power flow requires the CUDA neural runtime")
    python = os.path.abspath(python or sys.executable)  # preserve virtualenv symlink
    if not Path(python).is_file() or not os.access(python, os.X_OK):
        raise ValueError("Python executable is unavailable")
    if not isinstance(backup_target, str) or not backup_target.strip():
        raise ValueError("Provide a remote backup target; local-only storage cannot complete a formal job")
    previous = read(PACKAGE / "13_causal_followup_20261114/experiment_plan.json")
    excluded = sorted(set(previous["development_seeds"] + previous["structural_replication_seeds"] + previous["confirmation_seeds"]))
    confirm = seeded_values("case69-round3-20261115-confirm", 3, excluded)
    holdout = seeded_values("case69-round3-20261115-holdout-profile", 5, excluded + confirm)
    spec.update(root=str(root), code_root=str(HERE), module_backend=backend,
                module_power_flow_backend=pf_backend, module_python=python,
                cpu_python=python, backup_target=backup_target,
                confirmation_seeds=confirm, excluded_previous_training_seeds=excluded,
                registered_candidates={cid: full_config(cid) for cid in CANDIDATE_OVERRIDES})
    spec["plan_sha256"] = digest(spec)
    register_once(root / "plan_lock.json", spec)
    for directory in ("inputs", "gates", "selections", "analysis", "evaluations", "backups", "queue"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    scene_registration = {
        "schema": "CASE69_ROUND3_SCENE_REGISTRATION_V1", "plan_sha256": spec["plan_sha256"],
        "development": {"source": "same five Round2 validation profiles", "scene_count": 5,
                        "noise_repeat_seeds": [2026111401, 2026111402, 2026111403]},
        "holdout": {"source": "new synthetic profiles from the same environment generator; not external measured data",
                    "scenes": [{"scene_id": f"R3_HOLDOUT_{i + 1:02d}", "profile_seed": seed}
                               for i, seed in enumerate(holdout)],
                    "noise_repeat_seeds": [2026111501, 2026111502, 2026111503]},
        "required_preflight": "materialize profile arrays; verify unique hashes and no development-profile duplicates",
        "holdout_outcomes_available_after": "selections/confirmation_selection.json",
    }
    register_once(root / "inputs" / "scene_registration.json", scene_registration)
    jobs = []
    for seed in spec["development_seeds"]:
        jobs.append(job_record(spec, "ANCHOR000", full_config("ANCHOR000"), seed, "control"))
        for cid in CANDIDATE_OVERRIDES:
            if cid != "ANCHOR000":
                jobs.append(job_record(spec, cid, full_config(cid), seed, "development"))
    paths = put_jobs(spec, jobs)
    return {"status": "INITIALIZED_NOT_RUNNING", "plan": str(root / "plan_lock.json"),
            "initial_jobs": len(paths), "research_jobs_max": 32, "same_backend_controls": 2,
            "formal_trainings_max": 34, "confirmation_seeds": confirm,
            "remaining_adaptive_stages": ["combination", "confirmation"]}


def development_evidence(root):
    path = Path(root) / "analysis" / "development" / "selection.json"
    evidence = read(path)
    plan = load_plan(root)
    if evidence.get("plan_sha256") != plan["plan_sha256"] or evidence.get("status") != "DEVELOPMENT_REVIEW_READY":
        raise ValueError("Run development analysis before registering follow-up configurations")
    snapshot = Path(root) / "analysis" / "development" / "snapshots" / (file_digest(path) + ".json")
    register_once(snapshot, evidence)
    return evidence, snapshot


def merged_combination(sources, registry):
    merged = dict(BASE_CONFIG)
    for source in sources:
        if source == "ANCHOR000" or source not in registry:
            raise ValueError("Combination source must be a registered non-anchor candidate")
        config = registry[source]
        for key, value in config.items():
            if value == BASE_CONFIG[key]:
                continue
            if merged[key] != BASE_CONFIG[key] and merged[key] != value:
                raise ValueError(f"Combination has incompatible {key}")
            merged[key] = value
    return validate_config(merged)


def register_combinations(root, combinations):
    plan = load_plan(root)
    evidence, source = development_evidence(root)
    if not isinstance(combinations, list) or not 1 <= len(combinations) <= 2:
        raise ValueError("Register one or two complementary combinations")
    registry = plan["registered_candidates"]
    reviewed = set(evidence["complete_candidates"])
    records, jobs, seen = [], [], set()
    for row in combinations:
        cid = valid_id(row["candidate_id"])
        if cid in registry or cid in seen:
            raise ValueError("Combination ID must be new and unique")
        seen.add(cid)
        sources = row.get("sources", [])
        if not isinstance(sources, list) or len(set(sources)) < 2 or any(c not in reviewed for c in sources):
            raise ValueError("Combination requires at least two fully reviewed sources")
        if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
            raise ValueError("State the complementary mechanism being tested")
        config = merged_combination(sources, registry)
        if digest(config) in {digest(c) for c in registry.values()}:
            raise ValueError("Combination duplicates an existing configuration")
        records.append({"candidate_id": cid, "sources": sources, "rationale": row["rationale"],
                        "candidate_config": config, "candidate_config_sha256": digest(config)})
        jobs.extend(job_record(plan, cid, config, seed, "combination") for seed in plan["development_seeds"])
    binding = {"schema": "CASE69_ROUND3_COMBINATIONS_V1", "plan_sha256": plan["plan_sha256"],
               "development_evidence": str(source), "development_evidence_sha256": file_digest(source),
               "combinations": records}
    register_once(Path(root) / "selections" / "combinations.json", binding)
    return {"status": "COMBINATIONS_REGISTERED", "jobs": put_jobs(plan, jobs)}


def register_confirmation(root, candidates, rationale):
    plan = load_plan(root)
    evidence, source = development_evidence(root)
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Record why these trade-offs were selected before viewing holdout results")
    candidates = list(dict.fromkeys(c for c in candidates if c != "ANCHOR000"))
    if not 1 <= len(candidates) <= 3:
        raise ValueError("Choose one to three candidates, plus the mandatory anchor")
    registry = dict(plan["registered_candidates"])
    combinations = Path(root) / "selections" / "combinations.json"
    if combinations.exists():
        for row in read(combinations)["combinations"]:
            registry[row["candidate_id"]] = row["candidate_config"]
    if any(cid not in registry or cid not in evidence["complete_candidates"] for cid in candidates):
        raise ValueError("Every confirmation candidate requires complete two-seed development results")
    selected, seen = ["ANCHOR000"], {digest(registry["ANCHOR000"])}
    for cid in candidates:
        identity = digest(registry[cid])
        if identity not in seen:
            selected.append(cid); seen.add(identity)
    binding = {"schema": "CASE69_ROUND3_CONFIRMATION_SELECTION_V1", "plan_sha256": plan["plan_sha256"],
               "development_evidence": str(source), "development_evidence_sha256": file_digest(source),
               "rationale": rationale, "candidates": selected,
               "candidate_configs": {cid: registry[cid] for cid in selected},
               "confirmation_seeds": plan["confirmation_seeds"], "holdout_used_for_selection": False}
    binding["selection_sha256"] = digest(binding)
    register_once(Path(root) / "selections" / "confirmation_selection.json", binding)
    jobs = [job_record(plan, cid, registry[cid], seed, "confirmation")
            for cid in selected for seed in plan["confirmation_seeds"]]
    return {"status": "CONFIRMATION_REGISTERED", "candidates": selected, "jobs": put_jobs(plan, jobs)}


def validate_job(path, *, allow_engineering=False):
    job = read(path)
    if job.get("schema") != SCHEMA or digest({k: v for k, v in job.items() if k != "job_lock_sha256"}) != job.get("job_lock_sha256"):
        raise ValueError("Invalid Round3 job schema or content hash")
    plan = load_plan(job["root"])
    if job.get("plan_lock_sha256") != plan["plan_sha256"]:
        raise ValueError("Job belongs to a different plan")
    validate_config(job["candidate_config"])
    if digest(job["candidate_config"]) != job["candidate_config_sha256"]:
        raise ValueError("Candidate mechanism hash mismatch")
    expected = Path(job["root"]) / job["stage"] / "jobs" / (job["job_id"] + ".json")
    if job["stage"] == "engineering" and allow_engineering:
        return job, plan
    if Path(path).resolve() != expected.resolve() or read(expected) != job:
        raise ValueError("Formal job was not registered at its campaign path")
    if job["epochs"] != 200:
        raise ValueError("Formal training endpoint is 200 epochs")
    return job, plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--root", required=True); p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--power-flow-backend", choices=["pandapower_cpu", "cuda"], default="pandapower_cpu")
    p.add_argument("--python"); p.add_argument("--backup-target", required=True)
    p = sub.add_parser("combinations")
    p.add_argument("--root", required=True); p.add_argument("--file", required=True)
    p = sub.add_parser("confirm")
    p.add_argument("--root", required=True); p.add_argument("--candidates", nargs="+", required=True)
    p.add_argument("--rationale", required=True)
    p = sub.add_parser("show"); p.add_argument("--root", required=True)
    args = parser.parse_args(argv)
    if args.command == "init":
        result = initialize(args.root, backend=args.backend, pf_backend=args.power_flow_backend,
                            python=args.python, backup_target=args.backup_target)
    elif args.command == "combinations":
        result = register_combinations(args.root, read(args.file))
    elif args.command == "confirm":
        result = register_confirmation(args.root, args.candidates, args.rationale)
    else:
        result = {"plan": load_plan(args.root), "registered_jobs": len(all_jobs(args.root))}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
