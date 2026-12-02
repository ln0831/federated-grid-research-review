"""Independent search contract; never relaxes or invokes the frozen run loader."""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import sys


SCHEMA = "SAC_RF_SEPTEMBER_RETUNE_V1"
CLI_PARAMETERS = frozenset({"actor_lr", "critic_lr", "batch_size", "entropy_ratio", "init_alpha", "hidden_dim"})
RETUNE_DEFAULTS = {
    "retune_alpha_min": math.exp(-3.0),
    "actor_lr_floor_ratio": None,
    "critic_lr_floor_ratio": None,
    "retune_execution_state": False,
    "retune_action_parameterization": "absolute_q",
    "retune_gradient_diagnostics": True,
}
SAFETY_PARAMETERS = frozenset({"initial_lambda", "lambda_lr", "development_constraint_budget"})
ALLOWED_PARAMETERS = CLI_PARAMETERS | frozenset(RETUNE_DEFAULTS) | SAFETY_PARAMETERS
_CONTEXT = None


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")).hexdigest()


def context():
    if _CONTEXT is None:
        raise RuntimeError("Search runtime context is not configured")
    return _CONTEXT


def _relative_file(package, value):
    path = Path(value)
    if path.is_absolute():
        raise ValueError("project_rel and template_rel must be relative to the package directory")
    resolved = (package / path).resolve()
    if package not in resolved.parents:
        raise ValueError("Source paths must stay inside the selected package")
    return resolved


def validate_job_structure(job, package, *, resume=False):
    required = {
        "schema", "job_id", "candidate_id", "case", "arm", "seed", "seed_role", "stage",
        "project_rel", "template_rel", "source_sha256", "template_sha256", "parameters",
        "stop_epochs", "validation_scene_count", "output_root", "stage_final_test",
    }
    optional = {"helper_source_sha256", "rung_epochs", "promotion_dir", "promotion_timeout_seconds",
                "protected_candidate", "selection_frozen", "development_reference",
                "resume_interval_epochs", "keep_completed_resume"}
    if not isinstance(job, dict) or not required <= set(job) or set(job) - required - optional:
        raise ValueError("Search job has missing or unsupported fields")
    if job["schema"] != SCHEMA:
        raise ValueError("Unsupported search schema")
    for field in ("job_id", "candidate_id", "stage", "seed_role"):
        if not isinstance(job[field], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,180}", job[field]):
            raise ValueError(f"Invalid identifier: {field}")
    case, arm = job["case"], job["arm"]
    if type(case) is not int or case != 69 or arm not in ("S0", "P0"):
        raise ValueError("Unsupported feeder/arm")
    if type(job["seed"]) is not int or not 0 <= job["seed"] < 2**31 - 1:
        raise ValueError("seed must be an integer in [0, 2**31-1)")
    for field in ("source_sha256", "template_sha256"):
        if not isinstance(job[field], str) or not re.fullmatch(r"[0-9a-f]{64}", job[field]):
            raise ValueError(f"Invalid SHA256: {field}")
    parameters = job["parameters"]
    if not isinstance(parameters, dict) or set(parameters) - ALLOWED_PARAMETERS:
        raise ValueError("Unsupported September-retune parameter")
    if arm == "S0" and set(parameters) & SAFETY_PARAMETERS:
        raise ValueError("S0 has no safety multiplier or cost budget")
    for name, value in parameters.items():
        if name in {"retune_execution_state", "retune_gradient_diagnostics"}:
            if type(value) is not bool:
                raise ValueError(f"{name} must be boolean")
        elif name == "retune_action_parameterization":
            if value not in {"absolute_q", "feasible_interval"}:
                raise ValueError("Unsupported action parameterization")
        elif name in {"actor_lr_floor_ratio", "critic_lr_floor_ratio"}:
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{name} must be null or a fraction in [0,1]")
        elif name == "retune_alpha_min":
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("retune_alpha_min must be in [0,1]")
        elif name == "hidden_dim":
            if type(value) is not int or value not in (128, 256, 512):
                raise ValueError("hidden_dim must be an explicitly registered width: 128, 256 or 512")
        elif name == "batch_size":
            if type(value) is not int or not 1 <= value <= 100000:
                raise ValueError("batch_size must be a positive integer within replay capacity")
        elif type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if (parameters.get("retune_action_parameterization", "absolute_q") == "feasible_interval"
            and not parameters.get("retune_execution_state", False)):
        raise ValueError("The reachable-interval action candidate requires explicit execution state")
    if type(job["stop_epochs"]) is not int or job["stop_epochs"] not in (22, 24, 60, 80, 120, 140, 200):
        raise ValueError("stop_epochs must be 22/24 for smoke, or 60, 80, 120, 140, 200 for search")
    if type(job["stage_final_test"]) is not bool:
        raise ValueError("stage_final_test must be an explicit boolean")
    if type(job.get("protected_candidate", False)) is not bool:
        raise ValueError("protected_candidate must be boolean")
    if type(job.get("selection_frozen", False)) is not bool:
        raise ValueError("selection_frozen must be boolean")
    if job.get("selection_frozen", False) and job["stage"] != "confirm":
        raise ValueError("Selection can only be frozen for confirmation")
    if "development_reference" in job and not isinstance(job["development_reference"], dict):
        raise ValueError("development_reference must be a structured provenance object")
    if type(job.get("resume_interval_epochs", 5)) is not int or not 1 <= job.get("resume_interval_epochs", 5) <= 20:
        raise ValueError("resume_interval_epochs must be an integer from 1 through 20")
    if type(job.get("keep_completed_resume", True)) is not bool:
        raise ValueError("keep_completed_resume must be boolean")
    count = job["validation_scene_count"]
    if type(count) is not int:
        raise ValueError("validation_scene_count must be an integer")
    if job["stage"] == "confirm":
        if not job["stage_final_test"] or job["stop_epochs"] != 200 or count != 10 or not job.get("selection_frozen", False):
            raise ValueError("confirm requires 200 epochs, 10 validation scenes, and final-test evaluation")
    elif job["stage_final_test"]:
        raise ValueError("Final-test scenes cannot be used during search or smoke")
    elif job["stage"] == "smoke":
        if job["stop_epochs"] not in (22, 24) or count != 1:
            raise ValueError("smoke requires 22 or 24 epochs and one validation scene; it is never ranked")
    elif job["stop_epochs"] < 51 or count not in (3, 5):
        raise ValueError("Ranked search requires at least 60 epochs and 3 or 5 validation scenes")
    rungs = job.get("rung_epochs") or []
    if (not isinstance(rungs, list) or any(type(x) is not int for x in rungs)
            or rungs != sorted(set(rungs))):
        raise ValueError("rung_epochs must be sorted unique integers")
    if rungs:
        if job["stage"] in {"smoke", "confirm"} or rungs[-1] != job["stop_epochs"] or rungs[0] < 51:
            raise ValueError("Live rungs require search, a full GAT ramp, and a final rung equal to stop_epochs")
    timeout = job.get("promotion_timeout_seconds", 3600)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("promotion_timeout_seconds must be finite and positive")
    output = Path(job["output_root"])
    if not output.is_absolute() or output.is_symlink():
        raise ValueError("output_root must be an absolute non-symlink path")
    if resume:
        if not output.is_dir() or not (output / "resume/latest.json").is_file():
            raise ValueError("--resume requires a complete-state resume/latest.json; old policy weights are insufficient")
        if (output / "trial_summary.json").is_file():
            raise ValueError("A completed or pruned trial must not be resumed")
    elif output.exists():
        raise ValueError("Output already exists; use --resume only with a valid complete-state manifest")
    for protected in (package / "01_training_code", package / "02_final_results"):
        if output.resolve() == protected or protected in output.resolve().parents:
            raise ValueError("Search outputs must not be written into archived source or results")
    folder = "02_case69实验原版" if case == 69 else "03_case33_141原生SAC实验版" if arm.startswith("S") else "01_最新完整方法"
    project = _relative_file(package, job["project_rel"])
    if project != (package / "01_training_code" / folder / "project").resolve():
        raise ValueError("Job selects the wrong historical training source for this feeder/arm")
    template = _relative_file(package, job["template_rel"])
    if template.parent != project.parent / "frozen_run_configs" or not template.is_file():
        raise ValueError("Template must be a bundled frozen profile belonging to the selected source")
    return project, template


def _verify_calibration_and_budget(package, project, template, base):
    group = "case69" if template["case"] == 69 else "native33_141" if template["arm"].startswith("S") else "full33_141"
    inputs = package / "02_final_results/evidence/prior_closeout/frozen_inputs" / group
    scale = inputs / "child_scale.json"
    if sha256_file(scale) != template["reward_config"]["calibration_sha256"]:
        raise ValueError("Frozen reward calibration file hash differs from the template")
    if hasattr(base, "validate_child_scale"):
        base.validate_child_scale(scale)
    result = {"reward_scale_path": str(scale), "reward_scale_sha256": sha256_file(scale),
              "historical_execution_authorization_replayed": False}
    if template["full_safety"] and template["case"] != 69:
        binding = template["budget_binding"]["verification"]
        files = {}
        for name, key in (("budget", "budget_sha256"), ("protocol", "calibration_protocol_sha256"),
                          ("raw_data", "raw_calibration_data_sha256"), ("authorization", "authorization_sha256")):
            path = inputs / f"budget_case{template['case']}" / f"{name}.json"
            digest = sha256_file(path)
            if digest != binding[key]:
                raise ValueError(f"Frozen budget source hash mismatch: {name}")
            files[name] = {"path": str(path), "sha256": digest}
        budget = json.loads(Path(files["budget"]["path"]).read_text(encoding="utf-8"))
        if budget["value"] != template["development_constraint_budget"] or budget["value"] != binding["value"]:
            raise ValueError("Inherited numerical safety budget differs from the frozen template")
        result["budget"] = {"value": budget["value"], "files": files,
                            "scope": "NUMERICAL_BUDGET_FOR_NEW_SEARCH_ONLY",
                            "historical_execution_authorization_replayed": False}
    return result


def configure(*, job, job_path, package, project, template_path, helper_identity, transform, device, threads):
    global _CONTEXT
    if _CONTEXT is not None:
        raise RuntimeError("Run each search job in its own process")
    if sys.platform != "linux" or importlib.metadata.version("numpy") != "2.2.6":
        raise ValueError("This runtime requires registered Linux / NumPy 2.2.6 scenes")
    base = importlib.import_module("sac_rf_200e_profile")
    if Path(base.__file__).resolve() != project / "source/sac_rf_200e_profile.py":
        raise ValueError("Wrong source profile module was imported")
    source = base.execution_source_identity()
    if source["sha256"] != job["source_sha256"] or sha256_file(template_path) != job["template_sha256"]:
        raise ValueError("Base source or frozen template changed after job planning")
    requested_helper = job.get("helper_source_sha256")
    if requested_helper and requested_helper != helper_identity["sha256"]:
        raise ValueError("Search helper source changed after job planning")
    template = json.loads(template_path.read_text(encoding="utf-8"))
    expected_entry = "train_fmasac" if job["arm"].startswith("S") else "train_gnn"
    required_template = {
        "case": job["case"], "arm": job["arm"], "entrypoint": expected_entry,
        "engineering_only": False, "full_safety": expected_entry == "train_gnn",
        "epochs": 200, "steps_per_epoch": 96,
        "scene_runtime_id": "cloud_linux_numpy226",
        "initialization": "fresh_random_no_model_or_replay_import",
        "confirmation_authorized": False,
        "update_schedule": {"start_steps": 2000, "update_after": 2000, "update_every": 50, "update_times": 50},
    }
    if any(template.get(key) != value for key, value in required_template.items()):
        raise ValueError("Frozen template does not match the declared base method")
    baseline = base.effective_options(template)
    if template.get("effective_options") != baseline:
        raise ValueError("Frozen template options differ from its original source recipe")
    if baseline["partition_seed"] != 0 or not baseline["contiguous_partition"]:
        raise ValueError("The fixed regional partition must be retained")
    from q1_vvc_protocol import EPISODE_SEED_STRIDE, build_seeded_daily_profile
    registered = base.scene_identities(template["scene_runtime_id"])
    for label, expected_count in (("validation", 10), ("final", 20), ("engineering", 1)):
        scenes = template["scenes"][label]
        if len(scenes) != expected_count:
            raise ValueError("Frozen scene count differs from the original protocol")
        for index, scene in enumerate(scenes):
            if (scene["profile_seed"], scene["profile_arrays_sha256"]) != tuple(registered[label][index]):
                raise ValueError("Frozen scene identity differs from the registered runtime")
            if job["seed"] % EPISODE_SEED_STRIDE == scene["profile_seed"] % EPISODE_SEED_STRIDE:
                raise ValueError("Training seed overlaps an evaluation episode-seed family")
            generated = build_seeded_daily_profile(seed=scene["profile_seed"], horizon_steps=96, scenario="nominal")
            digest = hashlib.sha256()
            for array in (generated.load_scale, generated.pv_available_ratio, generated.upstream_voltage_pu):
                digest.update(array.astype("<f8").tobytes())
            if digest.hexdigest() != scene["profile_arrays_sha256"]:
                raise ValueError("Actual runtime scene arrays differ from the frozen template")
    input_identity = _verify_calibration_and_budget(package, project, template, base)
    execution_sha = canonical_sha256({"base_source_sha256": source["sha256"],
                                      "helper_source_sha256": helper_identity["sha256"],
                                      "entrypoint_transform": transform})
    profile = copy.deepcopy(template)
    profile.pop("p_execution_lineage", None)
    profile.pop("budget_binding", None)
    profile.update({
        "schema": SCHEMA, "experiment_id": SCHEMA,
        "experiment_arm_id": f"SEPTEMBER_RETUNE_{template['experiment_arm_id']}",
        "cell_id": job["job_id"], "seed": job["seed"], "output_root": job["output_root"],
        "profile_path": str(job_path), "profile_sha256": sha256_file(job_path),
        "execution_source_sha256": execution_sha, "base_source_sha256": source["sha256"],
        "helper_source_sha256": helper_identity["sha256"],
        "engineering_only": True, "engineering_stop_steps": job["stop_epochs"] * 96,
        "execution_kind": "SEARCH_NOT_HISTORICAL_ENGINEERING", "historical_execution_authorization_replayed": False,
        "checkpoint_epochs": [job["stop_epochs"]], "checkpoint_policy": "actual_stop_or_pruning_endpoint",
        "validation_interval": None, "validation_epochs": job.get("rung_epochs") or [job["stop_epochs"]],
        "reward_scale_source": input_identity["reward_scale_path"],
        "job_id": job["job_id"], "candidate_id": job["candidate_id"], "stage": job["stage"],
        "seed_role": job["seed_role"], "stop_epochs": job["stop_epochs"],
        "stage_final_test": job["stage_final_test"], "scheduler_horizon_epochs": 200,
    })
    if "budget" in input_identity:
        profile["budget_binding"] = input_identity["budget"]
    effective = dict(baseline)
    effective.update(RETUNE_DEFAULTS)
    effective.update(job["parameters"])
    effective.update(topology_seed=job["seed"], dist_seed=job["seed"])
    if profile["full_safety"]:
        effective["safe_rl_protocol_id"] = SCHEMA
        profile["development_constraint_budget"] = effective["development_constraint_budget"]
    profile["effective_options"] = effective
    _CONTEXT = {"job": copy.deepcopy(job), "job_path": job_path, "template": template,
                "template_path": template_path, "profile": profile, "base": base,
                "base_identity": source, "helper_identity": helper_identity, "transform": transform,
                "execution_sha256": execution_sha, "inputs": input_identity,
                "project": project, "package": package, "device": device, "threads": threads,
                "job_sha256": sha256_file(job_path),
                "parameter_sha256": canonical_sha256(job["parameters"])}


def load_profile(path, entrypoint):
    ctx = context()
    if Path(path).resolve() != ctx["job_path"] or entrypoint != ctx["profile"]["entrypoint"]:
        raise ValueError("Search entrypoint/job binding mismatch")
    if sha256_file(path) != ctx["profile"]["profile_sha256"]:
        raise ValueError("Job changed after validation")
    return copy.deepcopy(ctx["profile"])


def validate_profile_arguments(args, profile):
    # This pure original check only rejects legacy formal/engineering/resume flags.
    context()["base"].validate_profile_arguments(args, profile)


def development_r2_config(profile):
    ctx = context()
    config = ctx["base"].development_r2_config(profile)
    if not config.get("enabled"):
        return config
    config.update({
        "phase": "september_original_retune", "safe_rl_protocol_id": SCHEMA,
        "safe_rl_protocol_hash": profile["profile_sha256"],
        "authorization": {"scope": "NEW_SEARCH_ONLY", "formal_evidence": False,
                          "historical_execution_authorization_replayed": False,
                          "job_id": ctx["job"]["job_id"], "profile_sha256": profile["profile_sha256"],
                          "source_sha256": ctx["execution_sha256"]},
        "constraint_budget_status": "EXPLICIT_DEVELOPMENT_CANDIDATE_BUDGET",
        **{name: profile["effective_options"][name] for name in SAFETY_PARAMETERS},
    })
    return config


def validate_effective_options(opts, profile):
    ctx = context()
    job, base = ctx["job"], ctx["base"]
    from q1_vvc_protocol import protocol_sha256
    expected = {
        "case_name": str(job["case"]), "seed": job["seed"], "epochs": 200,
        "steps_per_epoch": 96, "gamma": ctx["template"]["reward_config"]["gamma"],
        "start_steps": 2000, "update_after": 2000, "update_every": 50, "update_times": 50,
        "action_protocol": "reactive_only_vvc", "protocol_id": base.PHYSICS_ID,
        "topology_mode": "static", "safety_mode": "metrics", "profile_seed": job["seed"],
        "profile_scenario": "nominal", "profile_horizon": 96,
        "profile_load_multiplier": .8 if job["case"] == 33 else 1.,
        "fuzzy_feature_mode": "off", "fuzzy_reward_mode": "off",
        "protocol_hash": protocol_sha256(protocol_id=base.PHYSICS_ID),
        "scenario_protocol": "seeded_daily_v1", "code_hash": ctx["execution_sha256"],
        "exp_name": job["job_id"], "attempt_id": "attempt_001",
    }
    # This separate development contract applies only declared new tuning options.
    # The frozen original validator and original archive remain unchanged.
    for name in RETUNE_DEFAULTS:
        setattr(opts, name, profile["effective_options"][name])
    opts.retune_gradient_trace_path = str(Path(job["output_root"]) / "actor_gradient_diagnostics.jsonl")
    expected.update(profile["effective_options"])
    if profile["full_safety"]:
        expected["safe_rl_protocol_hash"] = profile["profile_sha256"]
    mismatch = {key: {"expected": value, "actual": getattr(opts, key, None)}
                for key, value in expected.items() if getattr(opts, key, None) != value}
    if mismatch:
        raise ValueError(f"Search effective options differ from the declared method: {mismatch}")


class DevelopmentTraceWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not context().get("resume"):
            raise FileExistsError(f"Search runtime trace already exists: {self.path}")

    def append(self, payload):
        row = {"engineering_status": "SEARCH_ONLY", "formal_science": False, "search_schema": SCHEMA,
               "job_id": context()["job"]["job_id"], "resumed_session": bool(context().get("resume")), **payload}
        with self.path.open("a", encoding="ascii", newline="\n") as stream:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n")
            stream.flush()


def training_arguments():
    ctx = context()
    job, profile, base = ctx["job"], ctx["profile"], ctx["base"]
    from q1_vvc_protocol import protocol_sha256
    output = Path(job["output_root"])
    args = ["--sac_rf_profile", str(ctx["job_path"]), "--case", str(job["case"]),
            "--seed", str(job["seed"]), "--epochs", "200", "--device", ctx["device"],
            "--profile_seed", str(job["seed"]), "--topology_seed", str(job["seed"]),
            "--dist_seed", str(job["seed"]), "--action_protocol", "reactive_only_vvc",
            "--protocol_id", base.PHYSICS_ID, "--protocol_hash", protocol_sha256(protocol_id=base.PHYSICS_ID),
            "--profile_scenario", "nominal", "--profile_horizon", "96",
            "--scenario_protocol", "seeded_daily_v1", "--safety_mode", "metrics",
            "--profile_load_multiplier", ".8" if job["case"] == 33 else "1.0",
            "--code_hash", ctx["execution_sha256"], "--log_dir", str(output / "tensorboard"),
            "--save_dir", str(output / "unused_legacy_checkpoints"), "--exp_name", job["job_id"],
            "--attempt_id", "attempt_001"]
    for name in sorted(CLI_PARAMETERS):
        args += [f"--{name}", str(profile["effective_options"][name])]
    if profile["entrypoint"] == "train_gnn":
        args += ["--portable_device_runtime", "--partition_seed", "0",
                 "--fed_trace_path", str(output / "federation.jsonl"),
                 "--dynamic_actor_method", base.FEDERATION, "--fed_mode", "none",
                 "--fed_round_every", "10", "--fed_alpha", ".3",
                 "--fed_personalized_topo_beta", ".35", "--fed_similarity_temperature", "2",
                 "--fed_self_weight_floor", ".7", "--safe_rl_enabled",
                 "--safe_rl_stage", "lagrangian_constrained",
                 "--cost_value_architecture", "R1_RESIDUAL_FREE_COST_VALUE",
                 "--safe_rl_dual_sampling_semantics", "COMPLETE_EPISODE_START_REPLAY",
                 "--safe_rl_constraint_semantics_id", "EPISODE_START_DISCOUNTED_COST_V1"]
    return args

