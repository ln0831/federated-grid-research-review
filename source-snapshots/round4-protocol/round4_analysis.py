"""Paired seed/Pareto analysis for the Round4 evaluator's real episode records.

This analyzer never trains, changes a model, silently chooses a winning seed,
or promotes a candidate using confirmation/holdout outcomes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

from round4_plan import CELLS, all_jobs, atomic_write, digest, file_digest, load_plan, read

METRICS = {
    "violation": "bus_time_violation_frequency",
    "depth": "mean_violation_magnitude_pu_normal_pf",
    "cvar": "cvar90_voltage_cost",
    "loss": "active_loss_mw_mean_normal_pf",
    "delta_q": "executed_q_mvar_device_delta_l1_sum",
}
EXTRA_METRICS = ("base_return", "actual_optimized_return", "rf_return", "safety_mc_gamma09", "safety_total_cost")
EXPECTED_MODES = {0.0: "deterministic", 0.5: "noise_diagnostic", 1.0: "stochastic"}


def finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def mean(values):
    return statistics.fmean(values)


def percent_change(value, reference):
    return None if reference == 0 else 100. * (value - reference) / reference


def write_csv(path, rows, columns=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def read_episodes(root, stage, *, verify_traces=False):
    plan = load_plan(root)
    permitted_stages = {stage}
    jobs = {j["job_id"]: j for j in all_jobs(root) if j["stage"] in permitted_stages}
    episodes, sources, missing, seen = [], [], [], {}
    for ident, job in sorted(jobs.items()):
        path = Path(root) / "evaluations" / ident / "evaluation_summary.json"
        if not path.exists():
            missing.append(ident); continue
        payload = read(path)
        rows = payload.get("episodes")
        if not isinstance(rows, list) or len(rows) != payload.get("episode_count"):
            raise ValueError(f"Incomplete episode inventory: {path}")
        if payload.get("job_id", ident) != ident:
            raise ValueError("Evaluation inventory has the wrong job identity")
        sources.append({"path": str(path), "sha256": file_digest(path)})
        for row in rows:
            identity = row.get("identity", {})
            split = identity.get("split", row.get("split", payload.get("split", "development")))
            if stage == "development" and split != "development":
                # Holdout metric values are not inspected during selection.
                continue
            if split not in ("development", "holdout"):
                raise ValueError(f"Unknown evaluation split: {split}")
            if identity.get("candidate_id") != job["candidate_id"] or int(identity.get("seed", -1)) != job["seed"]:
                raise ValueError("Episode configuration/seed differs from the registered job")
            if identity.get("candidate_config") is not None and identity["candidate_config"] != job["candidate_config"]:
                raise ValueError("Episode mechanism config differs from the registered job")
            if identity.get('reward_critic_mode') != job['reward_critic_mode']:
                raise ValueError('Episode reward critic factor differs from the registered job')
            if int(identity.get("epoch", -1)) != 200:
                continue
            if identity.get("training_backend", job["backend"]) != job["backend"]:
                raise ValueError("Mixed training backends in a paired comparison")
            if identity.get("power_flow_training_backend", job["power_flow_backend"]) != job["power_flow_backend"]:
                raise ValueError("Mixed power-flow training backends in a paired comparison")
            if not row.get("trace_sha256"):
                raise ValueError("A real rollout trace SHA is required")
            if verify_traces:
                trace = Path(row["trace_path"])
                if not trace.is_file() or file_digest(trace) != row["trace_sha256"]:
                    raise ValueError("Rollout trace is missing or changed")
            key = digest(identity)
            if row.get("identity_sha256") not in (None, key):
                # The inherited evaluator uses UTF-8 canonicalization, which is
                # byte-identical for the ASCII identities used in this campaign.
                alternate = __import__("hashlib").sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True,
                                                           separators=(",", ":"), allow_nan=False).encode()).hexdigest()
                if row["identity_sha256"] != alternate:
                    raise ValueError("Episode identity SHA mismatch")
            content = digest(row)
            if key in seen:
                if seen[key] != content:
                    raise ValueError("Conflicting results for the same evaluation episode")
                continue
            seen[key] = content
            enriched = dict(row)
            enriched["_split"] = split
            enriched["_stage"] = job["stage"]
            enriched["_candidate_config_sha256"] = job["candidate_config_sha256"]
            episodes.append(enriched)
    return episodes, sources, missing, plan


def seed_endpoints(episodes):
    grouped = defaultdict(list)
    for row in episodes:
        ident = row["identity"]
        k = float(ident.get("k", -1))
        if k not in EXPECTED_MODES or ident.get("mode") != EXPECTED_MODES[k]:
            raise ValueError("Unknown or contradictory execution mode/noise scale")
        condition = ident.get("evaluation_condition", {"id": "nominal"}).get("id", "nominal")
        key = (ident["candidate_id"], int(ident["seed"]), row["_split"], condition, k)
        grouped[key].append(row)
    result = []
    for (candidate, seed, split, condition, k), rows in sorted(grouped.items()):
        scene_groups = defaultdict(list)
        failures = []
        checkpoints = {r["identity"].get("checkpoint_sha256") for r in rows}
        if len(checkpoints) != 1 or None in checkpoints:
            raise ValueError("A seed endpoint must describe exactly one identified policy")
        for row in rows:
            scene = row["identity"].get("scene", {})
            sid = scene.get("scene_id") or str(row["identity"].get("scene_index"))
            scene_groups[sid].append(row)
            if row.get("scientific_valid") is not True or row.get("completed_horizon") is not True:
                failures.append("invalid_or_incomplete_rollout")
            if row.get("steps") != 96 or row.get("pf_failure_count") != 0 or row.get("invalid_action_count") != 0:
                failures.append("physical_validity_or_horizon_failure")
            if any(not finite(row.get(metric)) or row[metric] < 0 for metric in METRICS.values()):
                failures.append("missing_or_invalid_primary_metric")
            if finite(row.get(METRICS["violation"])) and row[METRICS["violation"]] > 1:
                failures.append("violation_frequency_must_be_a_fraction")
        expected_repeats = {0} if k == 0 else {0, 1, 2}
        if len(scene_groups) != 5:
            failures.append("missing_scene")
        for scene_rows in scene_groups.values():
            repeats = [int(r["identity"].get("repeat", -1)) for r in scene_rows]
            if set(repeats) != expected_repeats or len(repeats) != len(expected_repeats):
                failures.append("missing_or_duplicate_noise_repetition")
        endpoint = {
            "candidate_id": candidate, "seed": seed, "epoch": 200, "split": split,
            "condition": condition, "mode": EXPECTED_MODES[k], "k": k,
            "scientific_valid": not failures, "invalid_reasons": ";".join(sorted(set(failures))),
            "episode_count": len(rows), "scene_count": len(scene_groups),
            "checkpoint_sha256": next(iter(checkpoints)),
            "candidate_config_sha256": rows[0]["_candidate_config_sha256"],
        }
        for metric in (*METRICS.values(), *EXTRA_METRICS):
            values = [r.get(metric) for r in rows]
            # Equal weighting of scenes first, then training seeds later.
            endpoint[metric] = mean([mean([r[metric] for r in group]) for group in scene_groups.values()]) if all(finite(x) for x in values) else None
        result.append(endpoint)
    return result


def summarize_candidates(endpoints, seeds, *, split="development", condition="nominal"):
    selected = [row for row in endpoints if row["split"] == split and row["condition"] == condition]
    indexed = {(r["candidate_id"], r["seed"], r["mode"]): r for r in selected}
    candidates = sorted({r["candidate_id"] for r in selected})
    summaries = {}
    required_modes = tuple(EXPECTED_MODES.values()) if condition == 'nominal' else ('deterministic', 'stochastic')
    for cid in candidates:
        complete = all((cid, seed, mode) in indexed and indexed[cid, seed, mode]["scientific_valid"]
                       for seed in seeds for mode in required_modes)
        summary = {"complete": complete, "seeds": seeds, "modes": {}}
        for mode in EXPECTED_MODES.values():
            rows = [indexed[cid, seed, mode] for seed in seeds if (cid, seed, mode) in indexed]
            if len(rows) != len(seeds) or any(not r["scientific_valid"] for r in rows):
                continue
            summary["modes"][mode] = {
                metric: {"mean": mean([r[metric] for r in rows]),
                         "sample_std": statistics.stdev([r[metric] for r in rows]) if len(rows) > 1 else None}
                for metric in METRICS.values()}
        summaries[cid] = summary
    return summaries, indexed


def paired_differences(indexed, candidates, seeds, *, split="development", condition="nominal"):
    rows = []
    for cid in candidates:
        if cid == "SINGLE_ANCHOR":
            continue
        for mode in EXPECTED_MODES.values():
            for metric in METRICS.values():
                pairs = []
                for seed in seeds:
                    left = indexed.get(("SINGLE_ANCHOR", seed, mode)); right = indexed.get((cid, seed, mode))
                    if left and right and left["scientific_valid"] and right["scientific_valid"]:
                        pairs.append((seed, left[metric], right[metric]))
                if not pairs:
                    continue
                reference, candidate = mean([p[1] for p in pairs]), mean([p[2] for p in pairs])
                changes = [p[2] - p[1] for p in pairs]
                rows.append({"candidate_id": cid, "reference_id": "SINGLE_ANCHOR", "split": split,
                             "condition": condition, "mode": mode, "metric": metric, "n_seeds": len(pairs),
                             "anchor_mean": reference, "candidate_mean": candidate,
                             "paired_delta_mean": mean(changes), "relative_change_percent": percent_change(candidate, reference),
                             "lower_seeds": sum(d < -1e-12 for d in changes),
                             "equal_seeds": sum(abs(d) <= 1e-12 for d in changes),
                             "higher_seeds": sum(d > 1e-12 for d in changes),
                             "seed_values": json.dumps([{"seed": s, "anchor": a, "candidate": b, "delta": b-a}
                                                       for s, a, b in pairs], separators=(",", ":"))})
    return rows


def factorial_effects(endpoints, seeds):
    """Compute within-seed factorial effects before averaging across seeds.

    Values are candidate-minus-reference; negative values improve the listed
    lower-is-better metrics. The interaction is TS - TA - SS + SA. Neither
    scene counts nor noise repeats are treated as independent training seeds.
    """
    grouped = defaultdict(dict)
    for row in endpoints:
        if row['candidate_id'] in CELLS and row['seed'] in seeds:
            grouped[(row['split'], row['condition'], row['mode'])][row['candidate_id'], row['seed']] = row
    result = []
    for (split, condition, mode), indexed in sorted(grouped.items()):
        for metric in METRICS.values():
            values = defaultdict(list)
            for seed in seeds:
                quartet = {cid: indexed.get((cid, seed)) for cid in CELLS}
                if any(row is None or not row['scientific_valid'] or not finite(row.get(metric)) for row in quartet.values()):
                    continue
                sa = quartet['SINGLE_ANCHOR'][metric]
                ta = quartet['TWIN_ANCHOR'][metric]
                ss = quartet['SINGLE_S_INDEPENDENT'][metric]
                ts = quartet['TWIN_S_INDEPENDENT'][metric]
                effects = {'twin_at_safety_off': ta - sa, 'twin_at_safety_on': ts - ss,
                           'safety_at_single': ss - sa, 'safety_at_twin': ts - ta,
                           'interaction': ts - ta - ss + sa,
                           'twin_main_effect': (ta - sa + ts - ss) / 2,
                           'safety_main_effect': (ss - sa + ts - ta) / 2}
                for name, effect in effects.items():
                    values[name].append({'seed': seed, 'effect': effect})
            for name, rows in values.items():
                numbers = [row['effect'] for row in rows]
                result.append({'effect': name, 'metric': metric, 'split': split,
                               'condition': condition, 'mode': mode, 'n_seeds': len(rows),
                               'expected_seed_count': len(seeds), 'complete': len(rows) == len(seeds),
                               'paired_mean': mean(numbers),
                               'sample_std': statistics.stdev(numbers) if len(numbers) > 1 else None,
                               'lower_seeds': sum(x < -1e-12 for x in numbers),
                               'higher_seeds': sum(x > 1e-12 for x in numbers),
                               'seed_values': json.dumps(rows, separators=(',', ':'))})
    return result


def pareto_front(summaries, mode="deterministic"):
    values = {cid: [entry["modes"][mode][metric]["mean"] for metric in METRICS.values()]
              for cid, entry in summaries.items() if entry["complete"] and mode in entry["modes"]}
    return sorted(cid for cid, a in values.items() if not any(
        other != cid and all(x <= y + 1e-12 for x, y in zip(b, a)) and any(x < y - 1e-12 for x, y in zip(b, a))
        for other, b in values.items()))


def shortlist_suggestions(summaries, front):
    available = [cid for cid in front if cid != "ANCHOR000"]
    result = []
    # These are transparent, diverse suggestions, not an automatic winning
    # score. Selection still requires a written trade-off rationale.
    for role, metrics in (("safety", (METRICS["violation"], METRICS["cvar"])),
                          ("efficiency", (METRICS["loss"], METRICS["violation"])),
                          ("action_smoothness", (METRICS["delta_q"], METRICS["cvar"]))):
        if available:
            cid = min(available, key=lambda c: tuple(summaries[c]["modes"]["deterministic"][m]["mean"] for m in metrics) + (c,))
            available.remove(cid)
            result.append({"role": role, "candidate_id": cid})
    return result


def analyze(root, *, stage="development", verify_traces=False):
    root = Path(root)
    if stage not in ("development", "confirmation"):
        raise ValueError("Unknown analysis stage")
    if stage == "confirmation" and not (root / "selections/confirmation_selection.json").exists():
        raise ValueError("No registered confirmation selection")
    episodes, sources, missing, plan = read_episodes(root, stage, verify_traces=verify_traces)
    endpoints = seed_endpoints(episodes)
    seeds = plan["development_seeds"] if stage == "development" else plan["confirmation_seeds"]
    summaries, index = summarize_candidates(endpoints, seeds)
    complete = sorted(cid for cid, entry in summaries.items() if entry["complete"])
    paired = paired_differences(index, complete, seeds)
    factorial = factorial_effects(endpoints, seeds)
    front = pareto_front(summaries)
    output = root / "analysis" / stage; output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "seed_endpoints.csv", endpoints)
    write_csv(output / "factorial_effects.csv", factorial)
    sensitivity = []
    for split, condition in sorted({(r["split"], r["condition"]) for r in endpoints}):
        if split == "development" and condition == "nominal":
            continue
        extra_summary, extra_index = summarize_candidates(endpoints, seeds, split=split, condition=condition)
        sensitivity.extend(paired_differences(extra_index, extra_summary, seeds, split=split, condition=condition))
    write_csv(output / "paired_seed_summary.csv", paired + sensitivity)
    queue_path = root / "queue/state.json"
    queue_state = read(queue_path) if queue_path.exists() else {}
    if queue_state and queue_state.get("plan_sha256") != plan["plan_sha256"]:
        raise ValueError("Queue evidence belongs to another plan")
    failed_without_eval = [job for job in missing if queue_state.get("jobs", {}).get(job, {}).get("status") == "FAILED"]
    pending_without_eval = [job for job in missing if job not in failed_without_eval]
    ready = not missing and set(complete) == set(CELLS)
    holdout_summaries, _ = summarize_candidates(endpoints, seeds, split="holdout")
    holdout_complete = sorted(cid for cid, entry in holdout_summaries.items() if entry["complete"])
    confirmation_complete = False
    stress_complete = {}
    if stage == "confirmation":
        expected_candidates = read(root / "selections/confirmation_selection.json")["candidates"]
        for condition in plan['evaluation']['stress_after_selection']:
            stress_summary, _ = summarize_candidates(endpoints, seeds, split='holdout', condition=condition['id'])
            stress_complete[condition['id']] = sorted(cid for cid, entry in stress_summary.items() if entry['complete'])
        confirmation_complete = (not missing
            and all(cid in complete and cid in holdout_complete for cid in expected_candidates)
            and all(all(cid in values for cid in expected_candidates) for values in stress_complete.values()))
    report = {
        "schema": "CASE69_ROUND4_ANALYSIS_V1", "stage": stage, "plan_sha256": plan["plan_sha256"],
        "status": ("DEVELOPMENT_REVIEW_READY" if ready else "INCOMPLETE_DEVELOPMENT") if stage == "development" else ("CONFIRMATION_REPORTED" if confirmation_complete else "INCOMPLETE_CONFIRMATION"),
        "primary_mode": "deterministic", "seeds": seeds, "complete_candidates": complete,
        "incomplete_candidates": sorted(cid for cid in summaries if cid not in complete),
        "missing_evaluation_jobs": missing, "candidate_metrics": summaries,
        "failed_without_evaluation_jobs": failed_without_eval, "pending_evaluation_jobs": pending_without_eval,
        "holdout_complete_candidates": holdout_complete, "holdout_candidate_metrics": holdout_summaries,
        "holdout_stress_complete_candidates": stress_complete,
        "pareto_candidates": front, "shortlist_suggestions": [],
        "factorial_effects": factorial,
        "factorial_interaction_definition": "TWIN_S_INDEPENDENT - TWIN_ANCHOR - SINGLE_S_INDEPENDENT + SINGLE_ANCHOR",
        "paired_results": paired, "sensitivity_results": sensitivity,
        "source_files": sources, "holdout_used_for_selection": False,
        "interpretation": "Pareto membership is descriptive. Two development seeds are a screening signal, not a significance claim. Preserve every trade-off and all stochastic results.",
    }
    report["analysis_sha256"] = digest(report)
    atomic_write(output / ("selection.json" if stage == "development" else "confirmation_report.json"), report)
    lines = ["# Round4 实验分析", "", f"阶段：`{stage}`；主评：确定性执行；训练种子：{seeds}。", "",
             "每个种子先对相同场景及噪声重复求平均，再计算配对差值。随机执行和压力结果保留，未混入确定性主评排名。", "",
             "## 确定性终点", "", "| 配置 | 有效完整 | 越限率 % | 平均越限深度 p.u. | CVaR90 | 网损 MW | ΔQ | Pareto |", "|---|---|---:|---:|---:|---:|---:|---|"]
    for cid, entry in summaries.items():
        values = entry["modes"].get("deterministic")
        fields = ([f"{values[m]['mean'] * (100 if m == METRICS['violation'] else 1):.6g}" for m in METRICS.values()]
                  if values else ["—"] * len(METRICS))
        lines.append("| " + " | ".join([cid, str(entry["complete"]), *fields, "是" if cid in front else "否"]) + " |")
    lines.extend(["", "## 2×2 配对效应", "", "`factorial_effects.csv` 分别报告 Twin-Q 在安全开/关时的收益、安全模块在单/双评价器下的收益，以及交互项。",
                  "交互 = Twin+S − Twin − Single+S + Single；对表中越小越好的指标，负交互表示组合效果优于两项独立变化之和。",
                  "", "## 使用边界", "", "- 四个配置均进入确认，不按开发结果删格或挑选种子。",
                  "- 完整性要求包含两种主要执行方式和 κ=0.5 诊断，避免只留下有利模式。",
                  "- 现有五场景用于开发；确认的新 profile 是合成留出工况，不等同外部真实数据。",
                  "- Pareto、均值或两种子同向都不自动代表统计显著。",
                  f"- 缺少评价的任务：{len(missing)}。", "", "详见 `seed_endpoints.csv`、`paired_seed_summary.csv`、`factorial_effects.csv` 和 JSON 中的逐种子差值。", ""])
    (output / "REPORT_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    return {"status": report["status"], "output": str(output), "complete_candidates": complete,
            "pareto_candidates": front, "shortlist_suggestions": report["shortlist_suggestions"],
            "missing_evaluation_jobs": missing}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--stage", choices=["development", "confirmation"], default="development")
    parser.add_argument("--verify-traces", action="store_true")
    args = parser.parse_args(argv)
    result = analyze(args.root, stage=args.stage, verify_traces=args.verify_traces)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
