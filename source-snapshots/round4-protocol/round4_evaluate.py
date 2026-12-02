"""Evaluate real Case69 policies using the archived, explicit common-noise bank.

No synthetic evaluation metrics are produced.  Actor forward/tanh and the original
feasible-interval environment are used unchanged.  Torch/pandapower are imported
only when an actual rollout is requested, so identity checks remain lightweight.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import types

SCHEMA = "CASE69_ROUND4_EVALUATION_V1"
HERE = Path(__file__).resolve().parent
CONFIG_FIELDS = ("context", "bus", "g", "f", "s", "cost_sidecar", "init_alpha", "reward_critic_mode")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def contract_hash(value):
    """Canonical format used by the plan/job lock producer."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False,
                                     encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        temporary = stream.name
    os.replace(temporary, path)


def configuration_id(job):
    if job.get("candidate_id"):
        return str(job["candidate_id"])
    required = [name for name in CONFIG_FIELDS if name not in job]
    if required:
        raise ValueError("Missing scientific configuration fields: " + ", ".join(required))
    alpha = f"{float(job['init_alpha']):.2f}".replace(".", "")
    return (f"C{int(job['context'])}B{int(job['bus'])}_A{alpha}_"
            f"G{int(job['g'])}F{int(job['f'])}S{int(job['s'])}_COST{int(job['cost_sidecar'])}")


def resolve_checkpoint(path):
    path = Path(path).resolve()
    if path.suffix.lower() != ".json":
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    manifest = json.loads(path.read_text(encoding="utf-8"))
    relative = manifest.get("checkpoint") or manifest.get("path")
    expected_sha = manifest.get("sha256")
    if not relative or not expected_sha:
        raise ValueError("Checkpoint manifests require checkpoint/path and sha256")
    relative = Path(relative)
    candidates = [relative] if relative.is_absolute() else [path.parent / relative, path.parent.parent / relative]
    matches = sorted({candidate.resolve() for candidate in candidates
                      if candidate.is_file() and sha256_file(candidate) == expected_sha})
    if len(matches) != 1:
        raise ValueError("Manifest checkpoint is missing, ambiguous, or fails SHA256 verification")
    expected_size = manifest.get("bytes", manifest.get("size"))
    if expected_size is not None and matches[0].stat().st_size != int(expected_size):
        raise ValueError("Manifest checkpoint size mismatch")
    return matches[0]


def unwrap_module_state(value):
    """Support both weights-only exports and SAC_RF_EPOCH_RESUME_V2 modules."""
    if isinstance(value, (list, tuple)):
        return [unwrap_module_state(item) for item in value]
    if isinstance(value, dict) and "state_dict" in value:
        return value["state_dict"]
    return value


def online_parameter_count(states):
    # The pinned original modules register exactly these non-parameter buffers.
    # Their defining source files are part of each evaluation's identity.
    buffers = {"adj", "adj_norm", "gat_scale", "_r3_mode_code", "_r3_boundary_digest"}
    def count(value):
        if isinstance(value, (list, tuple)):
            return sum(count(item) for item in value)
        if isinstance(value, dict):
            return sum(count(item) for key, item in value.items() if key.rsplit(".", 1)[-1] not in buffers)
        return int(value.numel()) if hasattr(value, "numel") else 0
    return sum(count(state) for name, state in states.items() if "target" not in name)


def checkpoint_flags(opts, states, metadata, event_policy_only=False):
    dynamic = str(getattr(opts, "dynamic_actor_method", "") or "").strip()
    flags = {
        "context": bool(getattr(opts, "use_context", False)),
        "bus": bool(getattr(opts, "use_bus_gnn", False)),
        "g": bool(getattr(opts, "use_bus_gnn", False) or hasattr(opts, "mixer_disable_gat"))
             and not bool(getattr(opts, "mixer_disable_gat", True)),
        "f": dynamic not in ("", "none", "control_none_local")
             or str(getattr(opts, "fed_mode", "none")).strip().lower() not in ("none", ""),
        "s": bool(getattr(opts, "safe_rl_enabled", False))
             and bool(getattr(opts, "safe_rl_r2_enabled", False))
             and bool(getattr(opts, "retune_actor_safety_enabled", False)),
        "cost_sidecar": "cost_critics" in metadata["online_module_roles"] if event_policy_only else bool(states.get("cost_critics")),
    }
    contract = metadata.get("development_profile", {}).get("mechanism_contract", {})
    names = {"context": "context_enabled", "bus": "bus_gcn_enabled", "g": ("regional_branch_enabled" if 'regional_branch_enabled' in contract else "regional_gat_reward_and_cost"),
             "f": "dynamic_actor_federation", "s": "actor_safety_coupling", "cost_sidecar": "cost_estimator_enabled"}
    for flag, name in names.items():
        if name in contract and bool(contract[name]) != flags[flag]:
            raise ValueError(f"Recorded mechanism contract disagrees with actual options/modules: {name}")
    return flags


def validate_reward_chain(opts, states, metadata, expected_mode):
    """Reject mislabeled single/twin policies even though execution uses Actors."""
    if expected_mode not in ("single", "twin") or getattr(opts, "r4_reward_critic_mode", None) != expected_mode:
        raise ValueError("Checkpoint reward critic mode differs from the registered factorial cell")
    twin = expected_mode == "twin"
    roles = ("critics2", "target_critics2", "mixer2", "target_mixer2")
    if any((name in states) != twin for name in roles):
        raise ValueError("Checkpoint second reward value-chain roster differs from its mode")
    if twin and (len(states["critics2"]) != 4 or len(states["target_critics2"]) != 4):
        raise ValueError("Twin-Q checkpoint requires four online and four target second critics")
    contract = metadata.get("development_profile", {}).get("mechanism_contract", {})
    if contract.get("reward_critic_mode") != expected_mode:
        raise ValueError("Checkpoint mechanism metadata disagrees with actual reward chain")


def checkpoint_parts(checkpoint, metadata_override=None):
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a named checkpoint payload; bare actor tensors are insufficient")
    if "module_states" in checkpoint:
        states = checkpoint["module_states"]
        metadata = checkpoint.get("metadata")
        kind = "policy_weights"
    elif "modules" in checkpoint:
        states = checkpoint["modules"]
        metadata = checkpoint.get("metadata")
        kind = "complete_state_policy_extraction"
    else:
        raise ValueError("Checkpoint has neither module_states nor complete-state modules")
    checkpoint_metadata = metadata or {}
    metadata = metadata_override if metadata_override is not None else metadata
    if not isinstance(metadata, dict):
        raise ValueError("Complete states require --metadata eval_metadata.json (or embedded metadata)")
    for name in ("opts", "development_profile", "reward_config", "environment_mapping"):
        if name not in metadata:
            raise ValueError(f"Missing verified evaluation metadata: {name}")
    if not isinstance(states, dict) or not states.get("actors"):
        raise ValueError("Checkpoint does not contain actors")
    states = {name: unwrap_module_state(value) for name, value in states.items()}
    epoch = checkpoint.get("completed_epoch", checkpoint_metadata.get('completed_epoch',
                           checkpoint_metadata.get('completed_epochs', metadata.get("completed_epoch", metadata.get("completed_epochs")))))
    if epoch is None:
        raise ValueError("Checkpoint epoch is not recorded; do not infer it from a filename")
    return states, metadata, int(epoch), kind


def validate_bank_array(bank, scenes, manifest, bank_sha):
    import numpy as np
    if tuple(bank.shape) != (3, 5, 96, 19) or bank.dtype != np.dtype("float32"):
        raise ValueError("Common epsilon bank must be float32 [3,5,96,19]")
    if not np.isfinite(bank).all():
        raise ValueError("Non-finite value in epsilon bank")
    if manifest.get("sha256") != bank_sha:
        raise ValueError("Epsilon bank digest differs from its archived manifest")
    if manifest.get("shape") != [3, 5, 96, 19] or manifest.get("action_dimensions") != [8, 3, 3, 5]:
        raise ValueError("Archived bank action/shape contract differs")
    if manifest.get("scenes") != scenes:
        raise ValueError("Epsilon bank scenes are not exactly the checkpoint's five frozen scenes")


def load_epsilon_bank(path, scenes, manifest_path=None):
    import numpy as np
    path = Path(path)
    if path.is_dir():
        path = path / "epsilon.npy"
    manifest_path = Path(manifest_path) if manifest_path else path.parent / "EPSILON_BANK_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bank = np.load(path, allow_pickle=False)
    validate_bank_array(bank, scenes, manifest, sha256_file(path))
    return bank, manifest


def make_epsilon_bank(path, manifest_path=None):
    """Reconstruct archived bytes and require the already-frozen A-bank SHA256."""
    import numpy as np
    path = Path(path)
    reference_path = Path(manifest_path) if manifest_path else HERE.parent / "13_causal_followup_20261114/references/epsilon_bank_manifest.json"
    manifest = json.loads(reference_path.read_text(encoding="utf-8"))
    if path.exists():
        validate_bank_array(np.load(path, allow_pickle=False), manifest["scenes"], manifest, sha256_file(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        array = np.stack([np.random.Generator(np.random.PCG64(seed)).standard_normal((5, 96, 19)).astype(np.float32)
                          for seed in manifest["repeat_seeds"]])
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        with temporary.open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
        try:
            validate_bank_array(array, manifest["scenes"], manifest, sha256_file(temporary))
        except Exception:
            temporary.unlink()
            raise
        os.replace(temporary, path)
    output_manifest = path.parent / "EPSILON_BANK_MANIFEST.json"
    if output_manifest.exists() and json.loads(output_manifest.read_text()) != manifest:
        raise ValueError("Refusing to replace another epsilon bank's manifest")
    atomic_json(output_manifest, manifest)
    return {"status": "VERIFIED_ARCHIVED_EPSILON_BYTES", "path": str(path.resolve()),
            "sha256": manifest["sha256"], "bytes": path.stat().st_size}


def source_runtime(package):
    """Load the pinned project modules, with the already-reviewed CPU PF adapter."""
    package = Path(package).resolve()
    source = package / "01_training_code/02_case69实验原版/project/source"
    helpers = package / "11_single_gpu_fullcuda/mixed22/adopted_source/runtime"
    corrected = package / "12_causal_diagnostics_corrected_v2"
    for directory in (source, helpers, corrected):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
    inherited_graph = package / '14_module_screening_20261115/runtime'
    sys.path[:0] = [str(HERE / 'runtime'), str(HERE), str(inherited_graph), str(corrected), str(source), str(source.parent), str(helpers)]
    modules = {name: importlib.import_module(name) for name in
               ("torch", "numpy", "networks", "reward_variants", "sac_rf_metrics",
                "retune_evaluation", "cpu_backend", "env_69")}
    expected = {"networks": source / "networks.py", "reward_variants": source / "reward_variants.py",
                "sac_rf_metrics": source / "sac_rf_metrics.py", "env_69": source / "env_69.py",
                "retune_evaluation": helpers / "retune_evaluation.py",
                "cpu_backend": corrected / "cpu_backend.py"}
    for name, expected_path in expected.items():
        if Path(modules[name].__file__).resolve() != expected_path.resolve():
            raise RuntimeError(f"Wrong source module imported: {name}")
    modules["cpu_backend"].install_env(modules["env_69"], modules["cpu_backend"].CONFIG)
    modules["source_hashes"] = {name: sha256_file(path) for name, path in expected.items()}
    modules["source_hashes"].update({name: sha256_file(source / f"{name}.py") for name in
                                   ("networks_gnn", "bus_gnn_encoder", "global_bus_gnn_encoder", "q1_vvc_protocol")})
    modules['source_hashes'].update({path.name: sha256_file(path) for path in (HERE / 'runtime').glob('*.py')})
    modules['source_hashes'].update({'inherited_round3/' + path.name: sha256_file(path)
                                   for path in inherited_graph.glob('r3_*.py')})
    return modules


def install_interval_capture(np):
    import q1_vvc_protocol as protocol
    cls = protocol.PhysicsAlignedVVCState
    if getattr(cls.apply_reactive_actions, "_round4_interval_capture", False):
        return
    original = cls.apply_reactive_actions

    def capture(state, actions):
        intervals, before = [], []
        for area in state.areas:
            for idx in protocol.pv_sgen_indices(state.net, buses=area):
                rating = float(state.net.sgen.at[idx, "sn_mva"])
                active = float(state.net.sgen.at[idx, "p_mw"])
                capability = float(np.sqrt(max(0., rating ** 2 - active ** 2)))
                previous = float(state._pv_prev_q.get(int(idx), 0.))
                ramp = state.pv_q_ramp_ratio * rating
                intervals.append([max(-capability, previous - ramp), min(capability, previous + ramp)])
                before.append(previous)
            for idx in protocol.compensator_sgen_indices(state.net, buses=area):
                capability = protocol.compensator_q_limit_mvar(state.net, int(idx), state.svc_q_limit_mvar)
                previous = float(state._svc_prev_support_q.get(int(idx), 0.))
                ramp = state.svc_q_ramp_ratio * capability
                intervals.append([max(-capability, previous - ramp), min(capability, previous + ramp)])
                before.append(previous)
        state._round4_feasible_intervals = intervals
        state._round4_q_before = before
        return original(state, actions)

    capture._round4_interval_capture = True
    cls.apply_reactive_actions = capture


def load_policy(checkpoint_path, job, runtime, metadata_path=None):
    torch = runtime["torch"]
    path = resolve_checkpoint(checkpoint_path)
    digest = sha256_file(path)
    expected_sha = job.get("checkpoint_sha256")
    if expected_sha and expected_sha != digest:
        raise ValueError("Checkpoint SHA256 does not match the registered evaluation job")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    override = None
    if metadata_path:
        override = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    elif "modules" in payload and not payload.get("metadata"):
        candidates = [path.parent / "eval_metadata.json", path.parent.parent / "eval_metadata.json"]
        present = [candidate for candidate in candidates if candidate.exists()]
        if len(present) != 1:
            raise ValueError("Pass --metadata for this complete state; automatic sidecar is missing/ambiguous")
        override = json.loads(present[0].read_text(encoding="utf-8"))
    states, metadata, epoch, kind = checkpoint_parts(payload, override)
    event = payload.get("event")
    event_policy_only = isinstance(event, dict) and any(value is True for value in
        (event.get("policy_only"), payload.get("policy_only"), metadata.get("policy_only")))
    if event_policy_only:
        if not metadata.get("online_module_roles") or metadata.get("parameter_count") is None:
            raise ValueError("Federation event policy snapshots require original online role inventory and parameter count")
        kind = "federation_event_policy"
    opts = types.SimpleNamespace(**metadata["opts"])
    opts.device = torch.device("cpu")
    from r3_learning import validated_config
    if validated_config(getattr(opts, 'r3_config', {})) != validated_config(job['candidate_config']):
        raise ValueError('Policy Round4 mechanism differs from the registered candidate')
    validate_reward_chain(opts, states, metadata, job['reward_critic_mode'])
    if int(getattr(opts, "seed", -1)) != int(job["seed"]):
        raise ValueError("Checkpoint training seed differs from the registered job")
    flags = checkpoint_flags(opts, states, metadata, event_policy_only)
    mismatches = {key: {"job": bool(job[key]), "checkpoint": value}
                  for key, value in flags.items() if bool(job[key]) != value}
    if mismatches:
        raise ValueError(f"Checkpoint configuration differs from evaluation job: {mismatches}")
    if not math.isclose(float(getattr(opts, "init_alpha", float("nan"))), float(job["init_alpha"]), rel_tol=0, abs_tol=1e-12):
        raise ValueError("Checkpoint initial alpha differs from evaluation job")
    if getattr(opts, "retune_execution_state", None) is not True or getattr(opts, "retune_action_parameterization", None) != "feasible_interval":
        raise ValueError("Evaluation requires the original execution-state feasible-interval protocol")
    if list(getattr(opts, "act_dims", [])) != [8, 3, 3, 5]:
        raise ValueError("Expected Case69 four-region reactive-only action dimensions [8,3,3,5]")
    profile = metadata["development_profile"]
    scenes = profile["scenes"]["validation"]
    if len(scenes) != 5 or len({scene["scene_id"] for scene in scenes}) != 5:
        raise ValueError("Require exactly five distinct, frozen validation scenes")
    env = runtime["retune_evaluation"].build_environment(opts, int(scenes[0]["profile_seed"]))
    mapping = runtime["reward_variants"].environment_mapping_identity(env)
    if mapping != metadata["environment_mapping"]:
        raise ValueError("Checkpoint environment mapping does not match current physical environment")
    if len(env.valid_buses) != 68 or env.num_agents != 4 or any(env.slack_bus in area for area in env.areas):
        raise ValueError("Case69 non-slack regional topology contract differs")
    actors = []
    for state in states["actors"]:
        actor = runtime["networks"].LocalActor(state["l1.weight"].shape[1],
                                               state["mean_layer.weight"].shape[0],
                                               state["l1.weight"].shape[0])
        actor.load_state_dict(state, strict=True)
        actor.eval()
        actors.append(actor)
    if len(actors) != 4:
        raise ValueError("Expected four actors")
    encoder = None
    if states.get("bus_encoders") is not None:
        from global_bus_gnn_encoder import build_global_bus_encoder
        from bus_gnn_encoder import build_bus_encoders
        kw = dict(device=opts.device, embed_dim=opts.bus_gnn_embed_dim,
                  hidden_dim=opts.bus_gnn_hidden_dim, num_layers=opts.bus_gnn_layers,
                  dropout=opts.bus_gnn_dropout,
                  weight_mode=getattr(opts, "bus_gnn_weight_mode", "inv_z"),
                  use_base_topology=getattr(opts, "bus_gnn_use_base_topology", True))
        if getattr(opts, "bus_gnn_scope", "global") == "global":
            encoder = build_global_bus_encoder(env, **kw)
            encoder.load_state_dict(states["bus_encoders"], strict=True)
            encoder.eval()
        else:
            encoder = build_bus_encoders(env.net_orig, env.areas,
                                         observation_tail_dims=env.observation_tail_dims, **kw)
            if len(encoder) != len(states["bus_encoders"]):
                raise ValueError("Regional encoder count mismatch")
            for module, state in zip(encoder, states["bus_encoders"]):
                module.load_state_dict(state, strict=True)
                module.eval()
    if bool(job["bus"]) != (encoder is not None):
        raise ValueError("Job Bus flag does not match policy encoder presence")
    reward_cls = runtime["reward_variants"].RewardConfig
    fields = {field.name for field in dataclasses.fields(reward_cls)}
    reward = reward_cls(**{key: value for key, value in metadata["reward_config"].items() if key in fields}).validated()
    if reward.mode != "R0":
        raise ValueError("Round4 comparisons retain original R0 reward")
    modules = actors + (encoder if isinstance(encoder, list) else [encoder] if encoder is not None else [])
    parameter_count = int(metadata["parameter_count"]) if event_policy_only else online_parameter_count(states)
    if not event_policy_only and metadata.get("parameter_count") is not None and int(metadata["parameter_count"]) != parameter_count:
        raise ValueError("Recorded online parameter count differs from checkpoint state after removing original buffers")
    parameter_count_scope = "online_module_parameters_excluding_target_roles"
    return dict(opts=opts, actors=actors, encoder=encoder, modules=modules, reward=reward,
                scenes=scenes, metadata=metadata, epoch=epoch, checkpoint_sha256=digest,
                checkpoint_kind=kind, parameter_count=int(parameter_count),
                parameter_count_scope=parameter_count_scope, event=event)


def explicit_actions(torch, np, actors, encoder, obs, k, epsilon):
    """Exactly tanh(mu + k*exp(log_std)*epsilon); decoding remains in env.step."""
    if not math.isfinite(k) or k < 0 or k > 1:
        raise ValueError("Execution noise k must be finite and in [0,1]")
    tensors = [torch.as_tensor(item, dtype=torch.float32).unsqueeze(0) for item in obs]
    if encoder is not None:
        embeddings = encoder(tensors) if not isinstance(encoder, list) else [enc(t) for enc, t in zip(encoder, tensors)]
        tensors = [torch.cat([value, embedding], dim=1) for value, embedding in zip(tensors, embeddings)]
    actions, means, log_stds, offset = [], [], [], 0
    for actor, value in zip(actors, tensors):
        mu, log_std = actor(value)  # Original actor.forward supplies its own log_std clamp.
        count = int(mu.shape[-1])
        if k == 0:
            action = torch.tanh(mu)
        else:
            noise = torch.as_tensor(np.array(epsilon[offset:offset + count], copy=True), dtype=mu.dtype).unsqueeze(0)
            action = torch.tanh(mu + k * log_std.exp() * noise)
        actions.append(action.detach().cpu().numpy()[0])
        means.extend(mu.detach().cpu().numpy()[0].tolist())
        log_stds.extend(log_std.detach().cpu().numpy()[0].tolist())
        offset += count
    if offset != 19:
        raise ValueError("Policy consumed an incorrect number of common-noise coordinates")
    return actions, means, log_stds


def evaluate_episode(output, job, loaded, runtime, bank, bank_manifest, scene_index, k, repeat):
    torch, np = runtime["torch"], runtime["numpy"]
    reward_api, metrics, evaluator = (runtime[name] for name in ("reward_variants", "sac_rf_metrics", "retune_evaluation"))
    scene = loaded["scenes"][scene_index]
    mode = "deterministic" if k == 0 else "stochastic" if k == 1 else "noise_diagnostic"
    config = {field: job[field] for field in CONFIG_FIELDS}
    runtime_versions = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandapower", "scipy")}
    identity = dict(schema=SCHEMA, job_id=job["job_id"], candidate_id=configuration_id(job),
                    seed=int(job["seed"]), stage=job.get("stage", "unknown"),
                    seed_role=job.get("seed_role", "unspecified"), config=config,
                    epoch=loaded["epoch"], checkpoint_sha256=loaded["checkpoint_sha256"],
                    checkpoint_kind=loaded["checkpoint_kind"], metadata_sha256=canonical_hash(loaded["metadata"]),
                    job_sha256=canonical_hash(job), scene=scene, scene_index=scene_index,
                    mode=mode, k=float(k), repeat=int(repeat), epsilon_sha256=bank_manifest["sha256"],
                    evaluation_condition=job.get("evaluation_condition", {"id": "federation_event", "event": loaded["event"]}
                                                 if loaded.get("event") is not None else {"id": "nominal"}),
                    evaluation_backend="cpu_torch_pandapower", evaluation_runtime=runtime_versions,
                    training_backend=job.get("backend", "cpu"),
                    power_flow_training_backend=job.get("power_flow_backend", "pandapower_cpu"),
                    training_runtime=loaded["metadata"].get("runtime"),
                    source_hashes=runtime["source_hashes"], evaluator_sha256=sha256_file(__file__),
                    parameter_count=loaded["parameter_count"], parameter_count_scope=loaded["parameter_count_scope"])
    identity['split'] = job.get('evaluation_split', 'development')
    identity['candidate_config'] = job['candidate_config']
    identity['reward_critic_mode'] = job['reward_critic_mode']
    identity_sha = canonical_hash(identity)
    directory = Path(output) / "episodes" / identity_sha
    summary_path = directory / "episode.json"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text())
        if previous["identity"] != identity or sha256_file(directory / "trace.jsonl.gz") != previous["trace_sha256"]:
            raise ValueError("Existing evaluation cache has a different identity or corrupt trace")
        return previous
    directory.mkdir(parents=True, exist_ok=True)
    trace_path = directory / "trace.jsonl.gz"
    temporary = directory / f"trace.{os.getpid()}.partial.gz"
    rows, started = [], time.monotonic()
    with metrics.isolated_evaluation(loaded["modules"]), torch.no_grad():
        env = evaluator.build_environment(loaded["opts"], int(scene["profile_seed"]))
        reset_error = None
        try:
            obs = env.reset()
        except RuntimeError as error:
            # This exact exception is the original static Case69 reset's
            # documented PF-failure path.  Do not relabel other source errors.
            if str(error) != "case69 static initialization power flow failed" or getattr(env, "success", True):
                raise
            reset_error = str(error)
            obs = None
        evaluator.verify_scene_profile(env, scene)
        if reward_api.environment_mapping_identity(env) != loaded["metadata"]["environment_mapping"]:
            raise ValueError("Scene environment/device mapping changed")
        if reset_error is not None or not bool(getattr(env, "success", True)):
            # No transition/action/reward exists here.  Record the actual reset
            # failure, with unknown reward/risk endpoints (never fabricated0).
            with gzip.open(temporary, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps({"record_type": "reset_power_flow_failure", "step_in_scene": 0,
                                         "scene_id": scene["scene_id"], "profile_seed": scene["profile_seed"],
                                         "physical_converged": False, "error": reset_error}, allow_nan=False) + "\n")
            os.replace(temporary, trace_path)
            unknown = ("base_return", "rf_return", "actual_optimized_return", "bus_time_violation_frequency",
                       "cvar90_voltage_cost", "active_loss_mw_mean_normal_pf", "executed_q_mvar_device_delta_l1_sum",
                       "safety_mc_gamma09", "safety_total_cost")
            result = dict(steps=0, completed_horizon=False, normal_pf_sample_count=0,
                          pf_failure_count=1, reset_pf_failure_count=1, pf_failure_rate=None,
                          invalid_action_count=0, scientific_valid=False, termination_reason="reset_power_flow_failure",
                          status="SCIENTIFIC_FAILURE_RECORDED", identity=identity, identity_sha256=identity_sha,
                          trace_path=str(trace_path), trace_sha256=sha256_file(trace_path),
                          elapsed_seconds=time.monotonic() - started, not_recorded_metrics=list(unknown),
                          **{name: None for name in unknown})
            atomic_json(summary_path, result)
            return result
        previous_q = reward_api.flatten_vectors(reward_api.controlled_q_by_agent(env))
        previous_action = [0.] * 19
        scorer = metrics.TransitionScorer(loaded["reward"])
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            for step in range(96):
                state = reward_api.capture_voltage_snapshot(env)
                raw_obs = [np.asarray(item).tolist() for item in obs]
                inference_start = time.monotonic()
                actions, mu, log_std = explicit_actions(torch, np, loaded["actors"], loaded["encoder"],
                                                       obs, k, bank[repeat, scene_index, step])
                inference_seconds = time.monotonic() - inference_start
                step_start = time.monotonic()
                obs, base, done, info = env.step(actions)
                step_seconds = time.monotonic() - step_start
                _, scores = scorer.score(transition_index=step, base_rewards=base, env=env, done=done, info=info, state=state)
                row = metrics.physical_step(env=env, actions=actions, previous_actions=previous_action,
                                            previous_q=previous_q, info=info, rewards=scores,
                                            env_step_seconds=step_seconds, inference_seconds=inference_seconds)
                if int(row["profile_episode_seed"]) != int(scene["profile_seed"]):
                    raise RuntimeError("Evaluation advanced outside the frozen scenario")
                cost = 1. if row["power_flow_failed"] else float(row["violation_l1"]) / 68.
                row.update(step_in_scene=step + 1, scene_id=scene["scene_id"], raw_observation=raw_obs,
                           mu=mu, log_std=log_std, safety_cost_t=cost,
                           discounted_safety_cost=(.9 ** step) * cost,
                           feasible_interval=env._vvc_state._round4_feasible_intervals,
                           execution_q_before_action=env._vvc_state._round4_q_before,
                           delta_q_mvar=(np.asarray(row["executed_q_mvar"]) - np.asarray(previous_q)).tolist())
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                previous_q, previous_action = row["executed_q_mvar"], row["actions"]
                if done:
                    break
        # Physical failures are genuine scientific outcomes, not fabricated
        # successful horizons and not implementation retries.
        result = metrics.summarize_episode(rows)
        scientific_valid = (result["completed_horizon"] is True and result["pf_failure_count"] == 0
                            and result.get("invalid_action_count") == 0)
        termination_reason = ("power_flow_failure" if result["pf_failure_count"] else
                              "invalid_action" if result.get("invalid_action_count") != 0 else
                              "full_96_step_horizon" if result["completed_horizon"] else "early_termination")
        os.replace(temporary, trace_path)
        result.update(identity=identity, identity_sha256=identity_sha,
                      trace_path=str(trace_path), trace_sha256=sha256_file(trace_path),
                      safety_mc_gamma09=sum(row["discounted_safety_cost"] for row in rows),
                      safety_total_cost=sum(row["safety_cost_t"] for row in rows),
                      elapsed_seconds=time.monotonic() - started,
                      scientific_valid=scientific_valid, termination_reason=termination_reason,
                      status="COMPLETE" if scientific_valid else "SCIENTIFIC_FAILURE_RECORDED")
        atomic_json(summary_path, result)
        return result


def evaluate(job, checkpoint, output, epsilon_bank, *, metadata=None, bank_manifest=None,
             package=None, ks=(0., 1.), threads=1, scenes_override=None, condition=None):
    if job.get("job_lock_sha256") and contract_hash({key: value for key, value in job.items() if key != "job_lock_sha256"}) != job["job_lock_sha256"]:
        raise ValueError("Evaluation source job lock SHA256 mismatch")
    package = Path(package) if package else HERE.parent
    runtime = source_runtime(package)
    runtime["torch"].set_num_threads(int(threads))
    try:
        runtime["torch"].set_num_interop_threads(int(threads))
    except RuntimeError:
        if runtime["torch"].get_num_interop_threads() != int(threads):
            raise
    install_interval_capture(runtime["numpy"])
    loaded = load_policy(checkpoint, job, runtime, metadata)
    if scenes_override is not None:
        loaded['scenes'] = scenes_override
    bank, manifest = load_epsilon_bank(epsilon_bank, loaded["scenes"], bank_manifest)
    ks = tuple(float(k) for k in ks)
    if len(set(ks)) != len(ks) or not set((0., 1.)).issubset(ks):
        raise ValueError("Evaluation must include k=0 once and k=1 three repeats, without duplicate k values")
    from contextlib import nullcontext
    scope = stress_context(runtime, condition) if condition else nullcontext()
    results = []
    with scope:
        for scene_index in range(5):
            for k in ks:
                for repeat in range(1 if k == 0 else 3):
                    result = evaluate_episode(output, job, loaded, runtime, bank, manifest, scene_index, k, repeat)
                    results.append(result)
                    print(json.dumps({"job_id": job["job_id"], "epoch": loaded["epoch"],
                                      "scene": scene_index, "k": k, "repeat": repeat,
                                      "status": result["status"]}), flush=True)
    scientific_valid = all(row["scientific_valid"] for row in results)
    summary = {"schema": SCHEMA, "status": "COMPLETE" if scientific_valid
               else "EVALUATED_WITH_SCIENTIFIC_FAILURES", "job_id": job["job_id"],
               "checkpoint_sha256": loaded["checkpoint_sha256"], "epoch": loaded["epoch"],
               "episode_count": len(results), "episodes": results,
               "scientific_valid": scientific_valid,
               "scope": "validation scenes; common-noise repetitions are not training replications"}
    atomic_json(Path(output) / "evaluation_summary.json", summary)
    atomic_json(Path(output) / "run_result.json", {
        "schema": SCHEMA, "status": "COMPLETED", "job_id": job["job_id"],
        "environment_steps": 0, "evaluation_episodes": len(results),
        "PF_steps": sum(int(row["steps"]) for row in results),
        "reset_PF_failures": sum(int(row.get("reset_pf_failure_count", 0)) for row in results),
        "evaluation_status": summary["status"], "summary_path": str(Path(output) / "evaluation_summary.json"),
        "scientific_valid": scientific_valid,
        "termination_reasons": sorted({row["termination_reason"] for row in results}),
        "checkpoint_sha256": loaded["checkpoint_sha256"],
    })
    return summary


def profile_digest(value):
    digest = hashlib.sha256()
    for name in ('load_scale', 'pv_available_ratio', 'upstream_voltage_pu'):
        digest.update(getattr(value, name).astype('<f8').tobytes())
    return digest.hexdigest()


def prepare_inputs(root):
    """Materialize registered physical profiles, never evaluate holdout policies."""
    import numpy as np
    from round4_plan import load_plan
    root = Path(root).resolve()
    plan = load_plan(root)
    source_runtime(HERE.parent)
    from q1_vvc_protocol import build_seeded_daily_profile, EPISODE_SEED_STRIDE
    registration = json.loads((root / 'inputs/scene_registration.json').read_text())
    if registration['plan_sha256'] != plan['plan_sha256']:
        raise ValueError('Scenario registration belongs to another plan')
    template = json.loads((HERE.parent / '01_training_code/02_case69实验原版/frozen_run_configs/case69_S0_seed689509.json').read_text())
    development = template['scenes']['validation'][:5]
    materialized = {'schema': 'CASE69_ROUND4_MATERIALIZED_SCENES_V1',
                    'plan_sha256': plan['plan_sha256'], 'development': development, 'holdout': []}
    training = plan['development_seeds'] + plan['confirmation_seeds']
    hashes = set()
    for scene in development:
        value = build_seeded_daily_profile(seed=int(scene['profile_seed']), horizon_steps=96, scenario='nominal')
        if profile_digest(value) != scene['profile_arrays_sha256']:
            raise ValueError('Development physical profile no longer matches the parent')
        hashes.add(scene['profile_arrays_sha256'])
    for raw in registration['holdout']['scenes']:
        if any(raw['profile_seed'] % EPISODE_SEED_STRIDE == seed % EPISODE_SEED_STRIDE for seed in training):
            raise ValueError('Holdout profile family overlaps a training seed')
        value = build_seeded_daily_profile(seed=int(raw['profile_seed']), horizon_steps=96, scenario='nominal')
        digest = profile_digest(value)
        if digest in hashes:
            raise ValueError('Holdout profile duplicates another scene')
        hashes.add(digest)
        materialized['holdout'].append({**raw, 'profile_arrays_sha256': digest,
                                       'horizon_steps': 96, 'reset_episode_index': 0,
                                       'namespace': 'CASE69_ROUND4_HELDOUT_SYNTHETIC'})
    path = root / 'inputs/scenes_materialized.json'
    if path.exists() and json.loads(path.read_text()) != materialized:
        raise ValueError('Refusing to replace existing scenario identities')
    atomic_json(path, materialized)
    make_epsilon_bank(root / 'inputs/development/epsilon.npy')
    bank_path = root / 'inputs/holdout/epsilon.npy'
    seeds = registration['holdout']['noise_repeat_seeds']
    array = np.stack([np.random.Generator(np.random.PCG64(seed)).standard_normal((5, 96, 19)).astype(np.float32)
                      for seed in seeds])
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    if bank_path.exists():
        if not np.array_equal(np.load(bank_path, allow_pickle=False), array):
            raise ValueError('Registered holdout noise bank differs')
    else:
        with bank_path.open('xb') as stream:
            np.save(stream, array, allow_pickle=False)
    manifest = {'schema': 'CASE69_ROUND4_EPSILON_V1', 'sha256': sha256_file(bank_path),
                'shape': [3, 5, 96, 19], 'dtype': 'float32', 'repeat_seeds': seeds,
                'action_dimensions': [8, 3, 3, 5], 'scenes': materialized['holdout']}
    atomic_json(bank_path.parent / 'EPSILON_BANK_MANIFEST.json', manifest)
    return materialized


def stress_context(runtime, condition):
    """Apply physical scaling before reset, then restore both functions."""
    from contextlib import contextmanager
    @contextmanager
    def scope():
        protocol = importlib.import_module('q1_vvc_protocol')
        original = protocol.build_seeded_daily_profile
        evaluator = runtime['retune_evaluation']
        original_verify = evaluator.verify_scene_profile
        np = runtime['numpy']
        def transform(value):
            return dataclasses.replace(value,
                load_scale=np.asarray(value.load_scale * condition['load_multiplier'], dtype=float),
                pv_available_ratio=np.asarray(np.clip(value.pv_available_ratio * condition['pv_multiplier'], 0., 1.), dtype=float),
                upstream_voltage_pu=value.upstream_voltage_pu.copy())
        def build(**kwargs):
            return transform(original(**kwargs))
        def verify(env, scene):
            nominal = original(seed=int(scene['profile_seed']), horizon_steps=96, scenario='nominal')
            if profile_digest(nominal) != scene['profile_arrays_sha256']:
                raise ValueError('Stress base profile identity differs')
            if profile_digest(env._vvc_state.profile) != profile_digest(transform(nominal)):
                raise ValueError('Stress scaling was not physically applied before reset')
            if env._vvc_state.steps_taken != 0:
                raise ValueError('Stress must begin at reset')
        protocol.build_seeded_daily_profile = build
        evaluator.verify_scene_profile = verify
        try:
            yield
        finally:
            protocol.build_seeded_daily_profile = original
            evaluator.verify_scene_profile = original_verify
    return scope()


def evaluate_job(job_path, output):
    from round4_plan import validate_job, load_plan
    job, plan = validate_job(job_path)
    root, output = Path(job['root']), Path(output)
    if 'holdout' in job['evaluation_splits']:
        selection = json.loads((root / 'selections/confirmation_selection.json').read_text())
        if job['candidate_id'] not in selection['candidate_configs']:
            raise ValueError('Holdout evaluation requires an already selected candidate')
    scenes = prepare_inputs(root)
    result = json.loads((Path(job['output_root']) / 'run_result.json').read_text())
    if result.get('completed_epochs') != 200 or result.get('env_steps') != 19200:
        raise ValueError('Formal evaluation requires a completed e200 model')
    checkpoint = result.get('final_policy') or result['checkpoint_manifest']
    metadata = Path(job['output_root']) / 'eval_metadata.json'
    all_episodes, subresults = [], []
    for split in job['evaluation_splits']:
        conditions = [None]
        if split == 'holdout':
            conditions += plan['evaluation']['stress_after_selection']
        for condition in conditions:
            label = condition['id'] if condition else 'nominal'
            evaluation_job = dict(job)
            parent_lock = evaluation_job.pop('job_lock_sha256')
            evaluation_job.update(parent_job_lock_sha256=parent_lock, evaluation_split=split,
                                  evaluation_condition=condition or {'id': 'nominal'})
            evaluation_job['job_lock_sha256'] = contract_hash(evaluation_job)
            evaluated = evaluate(evaluation_job, checkpoint, output / split / label,
                root / 'inputs' / split / 'epsilon.npy', metadata=metadata,
                scenes_override=scenes[split], ks=(0., 1.) if condition else tuple(job['evaluation_noise_k']),
                condition=condition)
            all_episodes.extend(evaluated['episodes'])
            subresults.append({'split': split, 'condition': label, 'status': evaluated['status'],
                               'episodes': len(evaluated['episodes'])})
    valid = all(row['scientific_valid'] for row in all_episodes)
    summary = {'schema': SCHEMA, 'status': 'COMPLETE' if valid else 'EVALUATED_WITH_SCIENTIFIC_FAILURES',
               'job_id': job['job_id'], 'candidate_id': job['candidate_id'], 'seed': job['seed'],
               'checkpoint_sha256': all_episodes[0]['identity']['checkpoint_sha256'],
               'epoch': 200, 'scientific_valid': valid, 'episode_count': len(all_episodes),
               'episodes': all_episodes, 'subresults': subresults,
               'evaluation_backend': 'cpu_torch_pandapower_reference',
               'scope': 'Training seeds are replications; new holdout profiles are synthetic, not external measured data'}
    atomic_json(output / 'evaluation_summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--prepare-inputs', type=Path)
    args = parser.parse_args(argv)
    if args.prepare_inputs:
        result = prepare_inputs(args.prepare_inputs)
        print(json.dumps({'status': 'SCENES_AND_COMMON_NOISE_VERIFIED',
                          'development_scenes': len(result['development']),
                          'holdout_scenes': len(result['holdout'])}))
        return
    if args.job is None or args.output is None:
        parser.error('--job and --output are required')
    summary = evaluate_job(args.job, args.output)
    print(json.dumps({key: summary[key] for key in ('status', 'job_id', 'episode_count', 'scientific_valid')}))


if __name__ == '__main__':
    main()

