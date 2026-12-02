"""Portable development entry point. Running without a command never trains."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
for item in (ROOT, ROOT / "source"):
    sys.path.insert(0, str(item))

import torch
from execution_device import device_metadata, resolve_torch_device, validate_portable_scope
from runtime_guard import revision_source_identity


def make_train_command(device, run_name, forwarded):
    if not run_name or Path(run_name).name != run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_name):
        raise ValueError("run-name must contain letters, digits, underscore or hyphen only")
    run_root = ROOT / "development_runs" / run_name
    if run_root.exists():
        raise FileExistsError("choose a new run-name; existing outputs are never overwritten")
    args = list(forwarded)
    if args[:1] == ["--"]:
        args.pop(0)
    options = {}
    for index, arg in enumerate(args):
        if not arg.startswith("--"):
            continue
        key, separator, inline = arg.partition("=")
        if key in options:
            raise ValueError(f"duplicate argument: {key}")
        value = inline if separator else (args[index + 1] if index + 1 < len(args) and not args[index + 1].startswith("--") else True)
        options[key] = value
    managed = {"--device", "--gpu", "--portable_device_runtime", "--code_hash", "--log_dir", "--save_dir", "--exp_name", "--result_track"}
    if managed.intersection(options):
        raise ValueError("device/identity/output arguments are managed by this launcher")
    if "--seed" not in options:
        raise ValueError("provide an explicitly chosen development --seed; no seed is selected automatically")
    validate_portable_scope(SimpleNamespace(
        **{key[2:]: value for key, value in options.items()}, portable_device_runtime=True,
    ))
    for key, value in options.items():
        if key.endswith("_trace_path"):
            path = Path(str(value))
            resolved = (run_root / path).resolve()
            if not resolved.is_relative_to(run_root.resolve()):
                raise ValueError("trace outputs must remain inside this new development run")
    source_hash = revision_source_identity(ROOT)["code_sha256"]
    command = [
        sys.executable, "-B", str(ROOT / "source" / "train_gnn.py"),
        "--portable_device_runtime", "--device", str(device),
        "--code_hash", source_hash, "--log_dir", "logs", "--save_dir", "checkpoints",
        "--exp_name", run_name, "--result_track", "PORTABLE_DEVELOPMENT_ONLY", *args,
    ]
    return command, run_root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    check = commands.add_parser("check", help="tensor-only device check; no environment or training")
    check.add_argument("--device", default="auto")
    train = commands.add_parser("train", help="explicit development training, never a frozen matrix")
    train.add_argument("--device", default="auto")
    train.add_argument("--run-name", required=True)
    train.add_argument("training_args", nargs=argparse.REMAINDER)
    evaluate = commands.add_parser("evaluate", help="explicit read-only checkpoint evaluation")
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--training-seed", type=int, required=True)
    evaluate.add_argument("--stage", choices=["baseline", "cost_critic_only", "lagrangian_constrained"], required=True)
    evaluate.add_argument("--expected-source-sha256", required=True)
    evaluate.add_argument("--output-name", required=True)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    device = resolve_torch_device(args.device)
    metadata = device_metadata(device)
    if args.command == "check":
        tensor = torch.ones((2, 2), device=device)
        assert (tensor @ tensor).sum().item() == 8.0
        print(json.dumps({**metadata, "tensor_check": "PASS", "training_started": False}, indent=2))
        return 0
    if args.command == "evaluate":
        if not args.output_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.output_name):
            raise ValueError("output-name must contain letters, digits, underscore or hyphen only")
        output = ROOT / "development_evaluations" / args.output_name
        if output.exists():
            raise FileExistsError(output)
        from runners.evaluate_safe_rl_episode_constraint_r2 import evaluate_checkpoint
        summary = evaluate_checkpoint(
            checkpoint=args.checkpoint.resolve(), training_seed=args.training_seed,
            safe_rl_stage=args.stage, expected_source_sha256=args.expected_source_sha256,
            output_root=output, device=str(device), portable_device_runtime=True,
        )
        print(json.dumps(summary, indent=2))
        return 0
    command, run_root = make_train_command(device, args.run_name, args.training_args)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "source")])
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    run_root.mkdir(parents=True, exist_ok=False)
    with (run_root / "execution_device.json").open("x", encoding="utf-8") as handle:
        json.dump({**metadata, "command": command}, handle, indent=2)
    return subprocess.run(command, cwd=run_root, env=environment, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
