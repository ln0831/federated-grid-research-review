"""Register the fixed Twin-Q x independent-safety factorial, without training.

Eight development runs and twelve confirmation runs use paired fresh seeds.
Engineering runs have separate identities and do not change the 200-epoch
scientific budget. No adaptive candidate selection is part of this campaign.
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
SCHEMA = "CASE69_ROUND4_JOB_V1"
PLAN_SCHEMA = "CASE69_ROUND4_PLAN_V1"
BASE_CONFIG = {
    "federation_mode": "none", "federation_step": 0.1, "proximal_mu": 0.001,
    "graph_mode": "original", "safety_mode": "off", "fixed_lambda": 10.0,
    "entropy_mode": "shared", "cost_encoder_hidden_dim": 64,
}
CELLS = {
    "SINGLE_ANCHOR": {"reward_critic_mode": "single", "safety_mode": "off"},
    "TWIN_ANCHOR": {"reward_critic_mode": "twin", "safety_mode": "off"},
    "SINGLE_S_INDEPENDENT": {"reward_critic_mode": "single", "safety_mode": "independent_encoder"},
    "TWIN_S_INDEPENDENT": {"reward_critic_mode": "twin", "safety_mode": "independent_encoder"},
}
CANDIDATE_OVERRIDES = {cid: {"safety_mode": cell["safety_mode"]} for cid, cell in CELLS.items()}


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
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def register_once(path, value):
    """Idempotent, race-safe registration that cannot replace an identity."""
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Registered identity differs: {path}; use a new campaign root")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".register.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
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
    """Keep the inherited r3_config schema exact; Twin-Q is a separate factor."""
    if not isinstance(value, dict) or set(value) != set(BASE_CONFIG):
        raise ValueError("Candidate config requires exactly the inherited mechanism fields")
    if value["safety_mode"] not in ("off", "independent_encoder"):
        raise ValueError("Round4 safety mode must be off or independent_encoder")
    for key, expected in BASE_CONFIG.items():
        if key == "safety_mode":
            continue
        if type(value[key]) is not type(expected) or value[key] != expected:
            raise ValueError(f"Round4 holds {key} fixed at {expected!r}")
    return copy.deepcopy(value)


def full_config(candidate):
    if candidate not in CELLS:
        raise ValueError(f"Unknown fixed factorial cell: {candidate}")
    return validate_config({**BASE_CONFIG, **CANDIDATE_OVERRIDES[candidate]})


def seeded_values(namespace, count, excluded=()):
    excluded = set(excluded)
    result, index = [], 0
    while len(result) < count:
        seed = int.from_bytes(hashlib.sha256(f"{namespace}-{index}".encode()).digest()[:8], "big") % (2**31 - 1000)
        index += 1
        if seed not in excluded and seed not in result:
            result.append(seed)
    return result


def previous_seeds():
    excluded = {689509, 689512, 689513}
    for relative in ("13_causal_followup_20261114/experiment_plan.json",
                     "14_module_screening_20261115/experiment_plan.json"):
        path = PACKAGE / relative
        if not path.is_file():
            raise ValueError("Missing archived seed registration: " + str(path))
        spec = read(path)
        for key, value in spec.items():
            if "seed" in key and isinstance(value, list):
                excluded.update(x for x in value if type(x) is int)
    # Round3 generated confirmation seeds from the Round2 exclusions.
    old = read(PACKAGE / "13_causal_followup_20261114/experiment_plan.json")
    old_training = [s for k in ("development_seeds", "structural_replication_seeds", "confirmation_seeds")
                    for s in old[k]]
    excluded.update(seeded_values("case69-round3-20261115-confirm", 3, old_training))
    return sorted(excluded)


def load_plan(root):
    plan = read(Path(root) / "plan_lock.json")
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("Wrong Round4 plan schema")
    if digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan.get("plan_sha256"):
        raise ValueError("Plan hash mismatch")
    if plan.get("registered_candidates") != {cid: full_config(cid) for cid in CELLS}:
        raise ValueError("Round4 factorial candidate registry changed")
    if plan.get("factor_cells") != CELLS:
        raise ValueError("Round4 Twin-Q factor registry changed")
    return plan


def job_record(plan, candidate, config, seed, stage):
    if candidate not in CELLS or stage not in ("development", "confirmation", "engineering"):
        raise ValueError("Unknown fixed factorial candidate or stage")
    if config != full_config(candidate):
        raise ValueError("Candidate mechanism does not match its fixed factorial cell")
    root = Path(plan["root"])
    cid = valid_id(candidate)
    ident = f"R4_{stage}_{cid}_s{seed}"
    gate = root / "gates" / "runtime.json"
    job = {
        "schema": SCHEMA, "job_id": ident, "candidate_id": cid,
        "candidate_config": copy.deepcopy(config), "candidate_config_sha256": digest(config),
        "reward_critic_mode": CELLS[cid]["reward_critic_mode"],
        "job_kind": "train", "stage": stage, "seed_role": stage, "seed": int(seed),
        "context": True, "bus": True, "cost_sidecar": True,
        "g": False, "f": False, "s": config["safety_mode"] != "off",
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
        "control_budget": False, "depends_on": [],
    }
    job["job_lock_sha256"] = digest(job)
    return job


def all_jobs(root):
    return [read(path) for path in sorted(Path(root).glob("*/jobs/*.json"))]


def put_jobs(plan, jobs):
    by_id = {job["job_id"]: job for job in all_jobs(plan["root"])}
    for job in jobs:
        previous = by_id.get(job["job_id"])
        if previous is not None and previous != job:
            raise ValueError("Existing job identity cannot change")
        by_id[job["job_id"]] = job
    limits = {"development": 8, "confirmation": 12, "engineering": 4}
    counts = {stage: sum(x["stage"] == stage for x in by_id.values()) for stage in limits}
    if any(counts[s] > limits[s] for s in counts):
        raise ValueError(f"Registered factorial budget exceeded: {counts}")
    return [str(register_once(Path(plan["root"]) / j["stage"] / "jobs" / (j["job_id"] + ".json"), j))
            for j in jobs]


def initialize(root, *, backend="cpu", pf_backend=None, python=None, backup_target=None):
    root = Path(root).expanduser().resolve()
    spec = read(HERE / "experiment_plan.json")
    pf_backend = pf_backend or "pandapower_cpu"
    if backend not in ("cpu", "cuda") or pf_backend not in ("pandapower_cpu", "cuda"):
        raise ValueError("Unknown neural or power-flow backend")
    if backend == "cpu" and pf_backend == "cuda":
        raise ValueError("CUDA power flow requires the CUDA neural runtime")
    python = os.path.abspath(python or sys.executable)
    if not Path(python).is_file() or not os.access(python, os.X_OK):
        raise ValueError("Python executable is unavailable")
    if not isinstance(backup_target, str) or not backup_target.strip():
        raise ValueError("Provide a remote backup target; local-only storage cannot complete a formal job")
    excluded = previous_seeds()
    development = seeded_values("case69-round4-20261126-development", 2, excluded)
    confirm = seeded_values("case69-round4-20261126-confirm", 3, excluded + development)
    holdout = seeded_values("case69-round4-20261126-holdout-profile", 5, excluded + development + confirm)
    engineering = seeded_values("case69-round4-20261126-engineering", 1, excluded + development + confirm + holdout)
    spec.update(schema=PLAN_SCHEMA, root=str(root), code_root=str(HERE), module_backend=backend,
                module_power_flow_backend=pf_backend, module_python=python, cpu_python=python,
                backup_target=backup_target, development_seeds=development, confirmation_seeds=confirm,
                engineering_seed=engineering[0], excluded_previous_training_seeds=excluded,
                registered_candidates={cid: full_config(cid) for cid in CELLS}, factor_cells=CELLS)
    spec["plan_sha256"] = digest(spec)
    register_once(root / "plan_lock.json", spec)
    for directory in ("inputs", "gates", "selections", "analysis", "evaluations", "backups", "queue"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    scenes = {
        "schema": "CASE69_ROUND4_SCENE_REGISTRATION_V1", "plan_sha256": spec["plan_sha256"],
        "development": {"source": "same five Round2/Round3 validation profiles", "scene_count": 5,
                        "noise_repeat_seeds": [2026111401, 2026111402, 2026111403]},
        "holdout": {"source": "new synthetic profiles from the same environment generator; not external measured data",
                    "scenes": [{"scene_id": f"R4_HOLDOUT_{i + 1:02d}", "profile_seed": seed}
                               for i, seed in enumerate(holdout)],
                    "noise_repeat_seeds": [2026112601, 2026112602, 2026112603]},
        "required_preflight": "materialize arrays; verify unique hashes and no development duplicates",
        "holdout_outcomes_available_after": "selections/confirmation_selection.json",
    }
    register_once(root / "inputs" / "scene_registration.json", scenes)
    jobs = [job_record(spec, cid, full_config(cid), seed, "development")
            for seed in development for cid in CELLS]
    paths = put_jobs(spec, jobs)
    return {"status": "INITIALIZED_NOT_RUNNING", "plan": str(root / "plan_lock.json"),
            "initial_jobs": len(paths), "formal_trainings_max": 20, "development_seeds": development,
            "confirmation_seeds": confirm, "engineering_seed": engineering[0],
            "holdout_profile_seeds": holdout, "fixed_cells": list(CELLS)}


def register_confirmation(root):
    """Register all four cells; confirmation cannot select only favorable cells."""
    plan = load_plan(root)
    binding = {"schema": "CASE69_ROUND4_CONFIRMATION_SELECTION_V1", "plan_sha256": plan["plan_sha256"],
               "rationale": "Preregistered complete 2x2 factorial confirmation; no outcome-based cell selection",
               "candidates": list(CELLS), "candidate_configs": plan["registered_candidates"],
               "factor_cells": CELLS, "confirmation_seeds": plan["confirmation_seeds"],
               "holdout_used_for_selection": False}
    binding["selection_sha256"] = digest(binding)
    register_once(Path(root) / "selections" / "confirmation_selection.json", binding)
    jobs = [job_record(plan, cid, full_config(cid), seed, "confirmation")
            for seed in plan["confirmation_seeds"] for cid in CELLS]
    return {"status": "CONFIRMATION_REGISTERED", "candidates": list(CELLS), "jobs": put_jobs(plan, jobs)}


def register_engineering(root):
    plan = load_plan(root)
    jobs = [job_record(plan, cid, full_config(cid), plan["engineering_seed"], "engineering") for cid in CELLS]
    return {"status": "ENGINEERING_REGISTERED", "jobs": put_jobs(plan, jobs),
            "required_stop_epochs": [22, 23, 24], "scientific_results": False}


def validate_job(path, *, allow_engineering=False):
    job = read(path)
    if job.get("schema") != SCHEMA or digest({k: v for k, v in job.items() if k != "job_lock_sha256"}) != job.get("job_lock_sha256"):
        raise ValueError("Invalid Round4 job schema or content hash")
    plan = load_plan(job["root"])
    if job.get("plan_lock_sha256") != plan["plan_sha256"]:
        raise ValueError("Job belongs to a different plan")
    validate_config(job["candidate_config"])
    if digest(job["candidate_config"]) != job["candidate_config_sha256"]:
        raise ValueError("Candidate mechanism hash mismatch")
    cid = job["candidate_id"]
    if cid not in CELLS or job["candidate_config"] != full_config(cid):
        raise ValueError("Job is not a registered fixed factorial cell")
    if job.get("reward_critic_mode") != CELLS[cid]["reward_critic_mode"]:
        raise ValueError("Reward-critic mode does not match factorial cell")
    expected = job_record(plan, cid, job["candidate_config"], job["seed"], job["stage"])
    if job != expected:
        raise ValueError("Formal protocol fields differ from registered factorial recipe")
    seeds = {"development": plan["development_seeds"], "confirmation": plan["confirmation_seeds"],
             "engineering": [plan["engineering_seed"]]}
    if job["seed"] not in seeds[job["stage"]]:
        raise ValueError("Unregistered seed for stage")
    if job["stage"] == "engineering" and not allow_engineering:
        raise ValueError("Engineering jobs require an explicit bounded engineering run")
    expected_path = Path(job["root"]) / job["stage"] / "jobs" / (job["job_id"] + ".json")
    if Path(path).resolve() != expected_path.resolve() or read(expected_path) != job:
        raise ValueError("Job was not registered at its campaign path")
    return job, plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--root", required=True)
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--power-flow-backend", choices=["pandapower_cpu", "cuda"], default="pandapower_cpu")
    p.add_argument("--python")
    p.add_argument("--backup-target", required=True)
    for name in ("confirm", "engineering", "show"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True)
    args = parser.parse_args(argv)
    if args.command == "init":
        result = initialize(args.root, backend=args.backend, pf_backend=args.power_flow_backend,
                            python=args.python, backup_target=args.backup_target)
    elif args.command == "confirm":
        result = register_confirmation(args.root)
    elif args.command == "engineering":
        result = register_engineering(args.root)
    else:
        result = {"plan": load_plan(args.root), "registered_jobs": len(all_jobs(args.root))}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
