"""Passive training audit and checkpointing for the explicit SAC/RF profile."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from typing import Any, Mapping

import numpy as np
import torch

from fmasac_utils import atomic_torch_save
from execution_device import device_metadata
from reward_variants import (
    GzipJsonlWriter,
    RewardConfig,
    capture_voltage_snapshot,
    controlled_q_by_agent,
    environment_mapping_identity,
    flatten_vectors,
)
from sac_rf_evaluation import evaluate_scenes
from sac_rf_metrics import TransitionScorer, physical_step, summarize_episode


CHECKPOINT_SCHEMA_VERSION = 2
MILESTONES = (100, 150, 200)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        tensor = value.detach().cpu()
        return {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "values": tensor.tolist(),
        }
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _array_sha256(values: Any) -> str:
    digest = hashlib.sha256()
    arrays = values if isinstance(values, (list, tuple)) else [values]
    for value in arrays:
        array = np.asarray(value)
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(json.dumps(list(array.shape)).encode("ascii"))
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _state_sha256(state: Any) -> str:
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        if isinstance(value, Mapping):
            for key in sorted(value, key=str):
                digest.update(str(key).encode("utf-8"))
                update(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(str(len(value)).encode("ascii"))
            for item in value:
                update(item)
        elif torch.is_tensor(value):
            tensor = value.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(json.dumps(list(tensor.shape)).encode("ascii"))
            digest.update(tensor.numpy().tobytes())
        elif isinstance(value, np.ndarray):
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(json.dumps(list(value.shape)).encode("ascii"))
            digest.update(np.ascontiguousarray(value).tobytes())
        else:
            digest.update(json.dumps(_jsonable(value), sort_keys=True).encode("utf-8"))

    update(state)
    return digest.hexdigest()


def _module_state(module_or_modules: Any) -> Any:
    if isinstance(module_or_modules, (list, tuple)):
        return [module.state_dict() for module in module_or_modules]
    return module_or_modules.state_dict()


class TrainingRecorder:
    """Observe the existing update loop without owning any learning operation."""

    def __init__(self, opts, env, *, modules: dict, optimizers: dict,
                 schedulers: dict, bus_encoders=None, extra_state=None):
        profile = getattr(opts, "sac_rf_profile", None)
        if not isinstance(profile, dict):
            raise ValueError("TrainingRecorder requires an explicit SAC/RF profile")
        self.opts = opts
        self.env = env
        self.env._sac_rf_pf_timing = True
        self.profile = profile
        self.modules = dict(modules)
        self.optimizers = dict(optimizers)
        self.schedulers = dict(schedulers)
        self.bus_encoders = bus_encoders
        self.extra_state = extra_state
        self.reward_config = RewardConfig(**profile["reward_config"]).validated()
        self.scorer = TransitionScorer(self.reward_config)
        self.environment_mapping = environment_mapping_identity(env)
        self.output_root = Path(profile["output_root"])
        # The unchanged entrypoints initialize TensorBoard below this root first.
        # Every recorder-owned child remains exclusive/write-once.
        if self.output_root.exists():
            existing = list(self.output_root.iterdir())
            if any(path.name != "tensorboard" or not path.is_dir() for path in existing):
                raise FileExistsError(
                    "recorder output root contains content other than the precreated tensorboard directory"
                )
        else:
            self.output_root.mkdir(parents=True)
        (self.output_root / "checkpoints").mkdir()
        (self.output_root / "validation").mkdir()
        (self.output_root / "epoch_scalars").mkdir()

        self.transition_trace = GzipJsonlWriter(self.output_root / "training_transitions.jsonl.gz")
        self.optimizer_trace = GzipJsonlWriter(self.output_root / "optimizer_steps.jsonl.gz")
        self.epoch_trace = GzipJsonlWriter(self.output_root / "epoch_scalars.jsonl.gz")
        self.csv_stream = (self.output_root / "epoch_scalars.csv").open(
            "x", encoding="utf-8", newline=""
        )
        self.csv_fields = [
            "completed_epochs", "env_steps", "steps", "base_return", "rf_return",
            "actual_optimized_return", "bus_time_violation_frequency",
            "severe_bus_time_violation_frequency", "mean_violation_magnitude_pu_normal_pf",
            "active_loss_mw_mean_normal_pf", "pf_failure_count", "cvar90_voltage_cost",
            "normalized_action_l1_sum", "normalized_action_device_delta_l1_sum",
            "executed_q_mvar_abs_sum", "executed_q_mvar_device_delta_l1_sum",
            "optimizer_counts_json", "optimizer_lrs_json", "scheduler_states_json",
        ]
        self.csv_writer = csv.DictWriter(self.csv_stream, fieldnames=self.csv_fields)
        self.csv_writer.writeheader()

        self.optimizer_counts = {name: 0 for name in self.optimizers}
        self.optimizer_last_lrs = {
            name: [float(group["lr"]) for group in optimizer.param_groups]
            for name, optimizer in self.optimizers.items()
        }
        self.first_parameter_change = {name: None for name in self.optimizers}
        self._pre_step_parameters = {}
        self._last_trigger = {name: None for name in self.optimizers}
        self._steps_in_trigger = {name: 0 for name in self.optimizers}
        self._latest_transition = None
        self._hook_handles = []
        self._rows = []
        self._closed = False
        self._checkpoint_paths = {}
        self.previous_actions = []
        self.previous_q = []
        self.initial_role_sha256 = self._role_hashes()
        self.runtime_metadata = self._runtime_metadata()
        self._register_optimizer_hooks()
        self._write_json_exclusive(
            self.output_root / "training_identity.json",
            {
                "profile": self._profile_identity(),
                "environment_mapping": self.environment_mapping,
                "initial_role_sha256": self.initial_role_sha256,
                "optimizer_names": list(self.optimizers),
                "scheduler_names": list(self.schedulers),
                "architecture": self._architecture_identity(),
                "runtime": self.runtime_metadata,
                "exact_resume_supported": False,
            },
        )

    def _register_optimizer_hooks(self) -> None:
        for name, optimizer in self.optimizers.items():
            def pre_hook(opt, args, kwargs, optimizer_name=name):
                if self.first_parameter_change[optimizer_name] is None:
                    self._pre_step_parameters[optimizer_name] = self._optimizer_parameters(opt)

            def post_hook(opt, args, kwargs, optimizer_name=name):
                self.optimizer_counts[optimizer_name] += 1
                lrs = [float(group["lr"]) for group in opt.param_groups]
                self.optimizer_last_lrs[optimizer_name] = lrs
                changed = None
                if self.first_parameter_change[optimizer_name] is None:
                    before_parameters = self._pre_step_parameters.pop(optimizer_name, None)
                    after_parameters = self._optimizer_parameters(opt)
                    before = None if before_parameters is None else _state_sha256(before_parameters)
                    after = _state_sha256(after_parameters)
                    deltas = (
                        [] if before_parameters is None else
                        [torch.abs(right - left) for left, right
                         in zip(before_parameters, after_parameters)]
                    )
                    delta_l1 = float(sum(delta.sum().item() for delta in deltas))
                    delta_max = float(max((delta.max().item() for delta in deltas), default=0.0))
                    changed = before is not None and delta_max > 0.0
                    if changed:
                        self.first_parameter_change[optimizer_name] = {
                            "step_count": self.optimizer_counts[optimizer_name],
                            "before_sha256": before,
                            "after_sha256": after,
                            "parameter_delta_l1": delta_l1,
                            "parameter_delta_max_abs": delta_max,
                        }
                context = self._latest_transition or {}
                trigger = context.get("env_steps")
                if self._last_trigger[optimizer_name] == trigger:
                    self._steps_in_trigger[optimizer_name] += 1
                else:
                    self._last_trigger[optimizer_name] = trigger
                    self._steps_in_trigger[optimizer_name] = 1
                self.optimizer_trace.append({
                    "optimizer": optimizer_name,
                    "step_count": self.optimizer_counts[optimizer_name],
                    "param_group_lrs": lrs,
                    "first_change_observed": changed,
                    "completed_epoch": context.get("completed_epoch"),
                    "step_in_epoch": context.get("step_in_epoch"),
                    "env_steps": trigger,
                    "update_trigger_env_steps": trigger,
                    "optimizer_step_in_trigger": self._steps_in_trigger[optimizer_name],
                })

            self._hook_handles.append(optimizer.register_step_pre_hook(pre_hook))
            self._hook_handles.append(optimizer.register_step_post_hook(post_hook))

    @staticmethod
    def _optimizer_parameters(optimizer) -> list[torch.Tensor]:
        return [
            parameter.detach().cpu().clone() for group in optimizer.param_groups
            for parameter in group["params"]
        ]

    def _current_optimizer_lrs(self) -> dict[str, list[float]]:
        return {
            name: [float(group["lr"]) for group in optimizer.param_groups]
            for name, optimizer in self.optimizers.items()
        }

    def _role_hashes(self) -> dict[str, str]:
        return {role: _state_sha256(_module_state(value))
                for role, value in self.modules.items()}

    def _profile_identity(self) -> dict:
        keys = (
            "experiment_id", "arm", "experiment_arm_id", "algorithm_method_id",
            "profile_path", "profile_sha256", "execution_source_sha256", "case", "seed",
            "engineering_only", "engineering_stop_steps",
        )
        return {key: self.profile.get(key) for key in keys}

    def _architecture_identity(self) -> dict:
        def names(value):
            values = value if isinstance(value, (list, tuple)) else [value]
            return [f"{item.__class__.__module__}.{item.__class__.__name__}" for item in values]

        return {
            "family": str(self.profile.get("entrypoint", "unknown")),
            "module_roles": {role: names(value) for role, value in self.modules.items()},
            "loader_contract": "module_states_by_role_v1",
        }

    def _runtime_metadata(self) -> dict:
        packages = {}
        for name in ("numpy", "scipy", "pandas", "pandapower", "networkx", "tensorboard"):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = None
        parameter_dtypes = sorted({
            str(parameter.dtype)
            for value in self.modules.values()
            for module in (value if isinstance(value, (list, tuple)) else [value])
            for parameter in module.parameters()
        })
        return {
            **device_metadata(self.opts.device),
            "python_version": sys.version,
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "packages": packages,
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch_default_dtype": str(torch.get_default_dtype()),
            "module_parameter_dtypes": parameter_dtypes,
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        }

    @staticmethod
    def _write_json_exclusive(path: Path, payload: dict) -> None:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(_jsonable(payload), stream, indent=2, sort_keys=True, allow_nan=False)

    def reset_episode(self, env) -> None:
        self.previous_actions = [
            0.0 for space in env.action_space for _ in range(int(space.shape[0]))
        ]
        self.previous_q = flatten_vectors(controlled_q_by_agent(env))

    def before_step(self, env):
        return capture_voltage_snapshot(env)

    def transition(self, *, env, env_steps, completed_epoch, step_in_epoch, actions,
                   base_rewards, done, info, state, obs=None, next_obs=None,
                   env_step_seconds=None):
        actual_rewards, scores = self.scorer.score(
            transition_index=int(env_steps), base_rewards=base_rewards, env=env,
            done=done, info=info, state=state,
        )
        row = physical_step(
            env=env, actions=actions, previous_actions=self.previous_actions,
            previous_q=self.previous_q, info=info, rewards=scores,
            env_step_seconds=env_step_seconds,
        )
        row.update({
            "env_steps": int(env_steps),
            "completed_epoch": int(completed_epoch),
            "step_in_epoch": int(step_in_epoch),
            "done": bool(done),
            "obs_sha256": None if obs is None else _array_sha256(obs),
            "next_obs_sha256": None if next_obs is None else _array_sha256(next_obs),
        })
        self._latest_transition = {
            "env_steps": int(env_steps),
            "completed_epoch": int(completed_epoch),
            "step_in_epoch": int(step_in_epoch),
        }
        self.transition_trace.append(row)
        self._rows.append(row)
        self.previous_actions = list(row["actions"])
        self.previous_q = list(row["executed_q_mvar"])
        return actual_rewards

    def _scheduler_audit(self) -> dict:
        return {
            name: {
                "last_epoch": int(getattr(scheduler, "last_epoch", -1)),
                "last_lrs": [float(value) for value in scheduler.get_last_lr()],
            }
            for name, scheduler in self.schedulers.items()
        }

    def epoch_end(self, completed_epoch, env_steps):
        if not self._rows:
            raise RuntimeError("completed epoch has no recorded transitions")
        summary = summarize_episode(self._rows, expected_steps=int(self.opts.steps_per_epoch))
        self.optimizer_last_lrs = self._current_optimizer_lrs()
        audit = {
            "completed_epochs": int(completed_epoch),
            "env_steps": int(env_steps),
            **summary,
            "optimizer_counts": dict(self.optimizer_counts),
            "optimizer_lrs": dict(self.optimizer_last_lrs),
            "first_parameter_change": dict(self.first_parameter_change),
            "scheduler_states": self._scheduler_audit(),
        }
        self.epoch_trace.append(audit)
        self._write_json_exclusive(
            self.output_root / "epoch_scalars" / f"epoch_{int(completed_epoch):03d}.json",
            audit,
        )
        csv_row = {key: audit.get(key) for key in self.csv_fields}
        csv_row["optimizer_counts_json"] = json.dumps(audit["optimizer_counts"], sort_keys=True)
        csv_row["optimizer_lrs_json"] = json.dumps(audit["optimizer_lrs"], sort_keys=True)
        csv_row["scheduler_states_json"] = json.dumps(audit["scheduler_states"], sort_keys=True)
        self.csv_writer.writerow(csv_row)
        self.csv_stream.flush()
        self.transition_trace.flush()
        self.optimizer_trace.flush()
        self.epoch_trace.flush()
        self._rows.clear()

        if not bool(self.profile.get("engineering_only")):
            if int(completed_epoch) % 10 == 0:
                evaluate_scenes(
                    opts=self.opts, actors=self.modules["actors"],
                    reward_config=self.reward_config,
                    scenes=self.profile["scenes"]["validation"],
                    environment_mapping=self.environment_mapping,
                    output_root=self.output_root / "validation" / f"epoch_{int(completed_epoch):03d}",
                    completed_epoch=int(completed_epoch), bus_encoders=self.bus_encoders,
                )
            if int(completed_epoch) in MILESTONES:
                self._save_checkpoint(int(completed_epoch), int(env_steps), role=(
                    "final200" if int(completed_epoch) == 200 else f"milestone{int(completed_epoch)}"
                ))
        return audit

    def should_stop(self, env_steps):
        return (
            bool(self.profile.get("engineering_only"))
            and int(env_steps) >= int(self.profile["engineering_stop_steps"])
        )

    def finish_engineering(self, env_steps, completed_epochs):
        path = self._save_checkpoint(
            int(completed_epochs), int(env_steps), role="ENGINEERING",
            filename=f"engineering_step_{int(env_steps):06d}.pth",
        )
        scenes = self.profile["engineering_scenes"]
        _, summary = evaluate_scenes(
            opts=self.opts, actors=self.modules["actors"], reward_config=self.reward_config,
            scenes=scenes, environment_mapping=self.environment_mapping,
            output_root=self.output_root / "engineering_validation",
            completed_epoch=int(completed_epochs), bus_encoders=self.bus_encoders,
        )
        self._write_json_exclusive(
            self.output_root / "engineering_summary.json",
            {"checkpoint": str(path), "completed_epochs": int(completed_epochs),
             "env_steps": int(env_steps), "validation": summary},
        )
        self.close()
        return path

    def finish_main(self, env_steps, completed_epochs):
        if int(completed_epochs) != int(self.opts.epochs):
            raise RuntimeError("main profile ended before its requested epoch budget")
        missing = [epoch for epoch in MILESTONES if epoch not in self._checkpoint_paths]
        if missing:
            raise RuntimeError(f"main profile is missing milestone checkpoints: {missing}")
        self._write_json_exclusive(
            self.output_root / "training_complete.json",
            {"completed_epochs": int(completed_epochs), "env_steps": int(env_steps),
             "milestones": {str(k): str(v) for k, v in self._checkpoint_paths.items()}},
        )
        self.close()

    def _save_checkpoint(self, completed_epoch: int, env_steps: int, *, role: str,
                         filename: str | None = None):
        filename = filename or f"checkpoint_epoch_{completed_epoch:03d}.pth"
        path = self.output_root / "checkpoints" / filename
        if path.exists():
            raise FileExistsError(f"refusing to overwrite checkpoint: {path}")
        module_states = {name: _module_state(value) for name, value in self.modules.items()}
        self.optimizer_last_lrs = self._current_optimizer_lrs()
        primitive_opts = {}
        for key, value in vars(self.opts).items():
            if value is None or isinstance(value, (str, int, float, bool)):
                primitive_opts[key] = value
        primitive_opts["obs_dims"] = list(self.environment_mapping["obs_dims"])
        primitive_opts["act_dims"] = list(self.environment_mapping["act_dims"])
        primitive_opts["environment_mapping_sha256"] = self.environment_mapping["sha256"]
        extra = self.extra_state() if callable(self.extra_state) else None
        metadata = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "checkpoint_role": role,
            "completed_epoch": int(completed_epoch),
            "completed_epochs": int(completed_epoch),
            "env_steps": int(env_steps),
            "weights_saved_after_epoch": (
                int(completed_epoch)
                if role != "ENGINEERING" or env_steps % int(self.opts.steps_per_epoch) == 0
                else None
            ),
            "final200": role == "final200" and int(completed_epoch) == 200,
            "exact_resume_supported": False,
            "profile": self._profile_identity(),
            "development_profile": _jsonable(self.profile),
            "execution_source": {
                "sha256": self.profile.get("execution_source_sha256"),
                "profile_path": self.profile.get("profile_path"),
            },
            "reward_config": _jsonable(self.profile["reward_config"]),
            "environment_mapping": self.environment_mapping,
            "opts": primitive_opts,
            "architecture": self._architecture_identity(),
            "runtime": self.runtime_metadata,
            "initial_role_sha256": self.initial_role_sha256,
            "current_role_sha256": {
                name: _state_sha256(state) for name, state in module_states.items()
            },
            "optimizer_counts": dict(self.optimizer_counts),
            "optimizer_lrs": dict(self.optimizer_last_lrs),
            "first_parameter_change": dict(self.first_parameter_change),
            "scheduler_states": self._scheduler_audit(),
        }
        payload = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "module_states": module_states,
            "optimizer_states": {
                name: optimizer.state_dict() for name, optimizer in self.optimizers.items()
            },
            "scheduler_states": {
                name: scheduler.state_dict() for name, scheduler in self.schedulers.items()
            },
            "extra_state": extra,
            "metadata": metadata,
        }
        atomic_torch_save(payload, path)
        if role != "ENGINEERING":
            self._checkpoint_paths[int(completed_epoch)] = path
        return path

    def close(self):
        if self._closed:
            return
        self._closed = True
        for handle in self._hook_handles:
            handle.remove()
        self.transition_trace.close()
        self.optimizer_trace.close()
        self.epoch_trace.close()
        self.csv_stream.close()
