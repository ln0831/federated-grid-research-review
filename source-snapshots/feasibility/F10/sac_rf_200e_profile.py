"""Explicit allowlist for this development experiment, independent of formal gates."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

from reward_variants import RewardConfig, canonical_json_sha256
from q1_vvc_protocol import protocol_sha256
from safe_rl_finite_horizon import N_STEP_TD


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "SAC_NATIVE_RF_FACTORIAL_CASE69_200E_DEV_V1"
SEEDS = (689509, 654624, 824148)
ARMS = {
    "S0": ("NATIVE_SAC_BASE_R0", "train_fmasac", "R0"),
    "S1": ("NATIVE_SAC_BASE_RF075", "train_fmasac", "RF"),
    "P0": ("FULL_R2_MEDIUM_R0", "train_gnn", "R0"),
    "P1": ("FULL_R2_MEDIUM_RF075", "train_gnn", "RF"),
}
BETAS = {33: .6037846399418878, 69: 1.0351552910294868, 141: 1.3057703268947594}
GAMMAS = {33: .95, 69: .9, 141: .9}
FULL_METHOD = "J_JOINT_COST_LAGRANGIAN_R2"
FEDERATION = "personalized_dynamic_topomatch_t200_f070_actor_gate"
BUDGET = .013727650777184621
PHYSICS_ID = "q1_physics_aligned_vvc_v3_5_case69_dynamic_actor_v2_topomatch"
FRESH_INITIALIZATION = "fresh_random_no_model_or_replay_import"
CALIBRATION_SHA256 = {
    33: "92742d3f05e52d53fc976935ebc322a9b238d62ba7ff6965827023f3785d0e21",
    69: "6c0abeed2d722c557c50712ee62b6340cdac16e97c4d19ba4f347626d799d2c8",
    141: "92742d3f05e52d53fc976935ebc322a9b238d62ba7ff6965827023f3785d0e21",
}
WINDOWS_SCENE_IDENTITIES = {
    "engineering": (
        (2056518947, "61239a0563f313fecb5b5fd86bf60bf71be628c5427aec75a546ace23d4da1ad"),
    ),
    "validation": (
        (1195236030, "abb9ceb8911d52ff1b139a4b9f4a31a0872ad509671d8f68a95864f9b4ec3a2f"),
        (1943913502, "e35ed97315acac256b3985eec46f4850b64cb835eade6e197be2cde1828040c3"),
        (723703019, "f8ef4443567737e28f16f64380b60bafa538c43b16bcf5464ad460b64eaf067c"),
        (1460966175, "bacd2418a6f9e81d7a1463ba211ec72b048873fa045532b0fcfc9b802cf85c03"),
        (1718074724, "5466b78e8dd22596f6d677dcbc65f0f37df4aeb26feae53494517644e57e00d3"),
        (1394855190, "196ffb0fcd5b5519aa7d0408b8a66561f11f289cc2812ad319665e04ebc795cb"),
        (1992690497, "91354a152bbdffd863be1cdca3012baa3884b372581e38f0d2def727a3d86cae"),
        (266713055, "bdf4b1f8ee2183cf8bde304133d228bf3591fde6c0b9c75d8fb4de3c3b108d91"),
        (589440111, "074b22ecfad5debaa6619d3f11ed12803faba1130ddd82097750729408342c94"),
        (1087486187, "e07f9f7626b2c939924bcb5437198f6e335e42c65c41a9ecf1db48f1ee2c95db"),
    ),
    "final": (
        (188060696, "c57025c1a37b335843064bca86c569f8061c175693d33e141ecd359cae605eb6"),
        (1733593716, "8d07ec7f18112de0f85a54a7fef554b22b2f50768036257538f1be14794ba9e0"),
        (603991398, "53fb3d162b2c92fd0e03d61e43ab645e5419d69a2addfd84247a0c9ae0c159bc"),
        (1119517944, "cf9aea3c80af3697c21a1752cc22a181b75f965f6be368f643c2a0defabdf870"),
        (34574322, "7e402a874018a18445bbdc6166f6bd8d0b50b56e928fd0d8172e420180374e14"),
        (1738621575, "6c764decf824910cf368d045a71e3e8afaf341790594eb8539f12f8458349f02"),
        (70488494, "c9aeb250bff5d76fc5bf5b93e61795c6aa365ecca5648918d0d88dcbddc1eba7"),
        (1324145997, "2c05a1a6c4abade93b35869d1c2a732301cbe3a0a2f692fdfebab6476fce036f"),
        (384295622, "953d3d65603da0d36e1768b49b89f8ba7a297207ddcc695bb21d6edfc2ee7d95"),
        (998538518, "1d5be068766b16bad809ba34ff716ceb2f624b3c7b0258fbd23824ebaa1e2dd6"),
        (51567299, "bcd626da67e8fd1bdf0947ac174188705e20a0763f2697d32cd1412060f90f8e"),
        (1814499473, "304dd7246417ae9690415ac23c9983cb31592b6b4cd64b5e065109573177f5e3"),
        (492197051, "b57c4ee4b169688e7a9d9c11c33fdc39be29ab1ff70178c71b28b707285c718c"),
        (47140221, "08e283b896d93dcdee746e4c5444c9a0d0554746e3b5baf6ba034376f0318bee"),
        (974086718, "faefae5aeea2cb13c3867cdfa67b131227d41ec4f1385b98b60bbeb555907e22"),
        (756088629, "a7fdd3bc6b55bd8bc5a67cfcfbc33d9205fa1eeb33c764581b8413a752a5ee59"),
        (1409223549, "7abe22575ec97d39ba47e4f95e539f67780134cd809c6b34268b0f09d4e0f08a"),
        (544638456, "d77c0403362077b725d815a5b401321e2e0bc205ce24ce78827c2880c01c834a"),
        (1772845700, "49dbfbadfc9cbd355e8f593f490b3b3aa134d765f773a62a3b1f3146004290bf"),
        (422813552, "c0c7e3ee5c556b271e7647a00c5f6c9db4163ebce8a620a7f62fee6d724c2d49"),
    ),
}

CLOUD_SCENE_IDENTITIES = {
    "engineering": (
        (2056518947, "0d5ddec789a912899139c5bad492507db1d1793c36b2770ac2e8b697fcdd63db"),
    ),
    "validation": (
        (1195236030, "089e09d8c3b1a60b349dce242ef5764211ef95f57a22a86ee9247a771a3db5d1"),
        (1943913502, "161fda943dac721f891c61a1302ff40683439287c4d539b995bfea0b1f9d2782"),
        (723703019, "917354608a0aed26f07d5cb6ea089790076dc56193492ca70b339d845de28236"),
        (1460966175, "3845b18626f0ec542ed0c36afa8faa948a8e71abd6f216fd932f5f9fa1ac632a"),
        (1718074724, "7890ef72d4a63e338e4861b0be75e8b6d9a70e168bb32274a605c6357f0af700"),
        (1394855190, "531b7a8db54d9d91540f11bcafc046411fb05b6a57d893bb9d2bc361b3255c96"),
        (1992690497, "a9b64c2d7dc910a33ca585f91eeb067bf7209d10f2c743db04cb26bd4a41e2c7"),
        (266713055, "7ac1564cf17fbe5367e3c999144b6df68b805044f33a974ee8771a93b81c97d1"),
        (589440111, "acfbb05a358759d905df3a26df903ff93227c1846e5bf93b6fd9ce66ea2b9905"),
        (1087486187, "347bedc6b2375f74bfe7b90d31071bac86b4296072476ca1fc17cd8b55ce5857"),
    ),
    "final": (
        (188060696, "b040b9a8257e9366b0322fa20d843cf335b1e26197b8dc063d4d6c5943b57159"),
        (1733593716, "c4445c141b2376081ae9052131af84c96fe28951c6c59d4dc70f0ab521f3fc52"),
        (603991398, "77f4e321d7b7c77f3243785aa1f3a3afe95296475762fb949d12f0d393cc0877"),
        (1119517944, "96aca81bb3c815b39c599e3549d0005931e70254dd02643833718b55cb50468d"),
        (34574322, "03ec566d67d2c96ac7e531e145987d4d23e0e805d58a2efb0cb143dd8ac079b6"),
        (1738621575, "69ba0fc214199bed24aec8a39038929a0cadd2a02aa4ad30cae6eef2b5c8f054"),
        (70488494, "0c72340cc9e26877159290cafb4824b7625a12d7d27895b28ea7421c7871c5a7"),
        (1324145997, "17f83905f66c30bb10432ec807f1704c0f92c8dcf4c843213dae74b0b520a39c"),
        (384295622, "8227693516c9f6c57e968802a9be8a2380e256ce8411d7bb37dc3211e247e09f"),
        (998538518, "67b89aaa61c9d4db30752e4b0c864b66efd9582c2ec1328686426ee60e616fd3"),
        (51567299, "8d9624a3828dd4797e88506b514c415176070d9ffe9b8ab1905b8bf395e7415b"),
        (1814499473, "4a5747bab599f16544884ca65237e02380cb5a6aafb266a059806efb1e6a42b7"),
        (492197051, "1eae4232af4d595de2be1e45c94fc613b35dce26939e2381478e60ea7e74e474"),
        (47140221, "8845744af3a99697d33e9c0d665f40cd72bc125679e739e88ba5b84861a17aa5"),
        (974086718, "0618d879b7b2fa5fbeb7c9656be45639da64e38ab687f202aacbf009745bb27c"),
        (756088629, "f1aae1c97040a8d00c11555eba1f26d1c67fa7fc28d9855d34facb531e73da4f"),
        (1409223549, "dea5c6f43742c0146ed3b866eed0c8840eb8c1077db38b67fff3b8dd844a292b"),
        (544638456, "7e1e6c9bb7d7326af9d90cd4be8c9ef2e4a8234048d09127d79afb8712efed6a"),
        (1772845700, "0e5b459f96320ef568d6ad2d343c76c244d3a6328bf43f74fce2f1df4a216031"),
        (422813552, "9f2648fa6eed961d2c9f3e0bc405f5abf6dd2612bfbf0857d6a277fb01d223c1"),
    ),
}

SCENE_RUNTIME_REGISTRY = {
    "windows_numpy223": {
        "sys_platform": "win32",
        "numpy_version": "2.2.3",
        "diagnostic_file_sha256": "2188c1e0607101dbfc56f34033c30cbb73c75ac2ce9f05b89872c967ffbf697c",
        "scene_identities": WINDOWS_SCENE_IDENTITIES,
    },
    "cloud_linux_numpy226": {
        "sys_platform": "linux",
        "numpy_version": "2.2.6",
        "diagnostic_file_sha256": "bcf07f70caa4c7722ea99b10eafea80e1c0d98d50cd662b549c46d5ac00ef349",
        "scene_identities": CLOUD_SCENE_IDENTITIES,
    },
}


def current_scene_runtime_id():
    numpy_version = importlib.metadata.version("numpy")
    matches = [
        runtime_id for runtime_id, record in SCENE_RUNTIME_REGISTRY.items()
        if (record["sys_platform"], record["numpy_version"]) == (sys.platform, numpy_version)
    ]
    if len(matches) != 1:
        raise ValueError(f"unregistered scene runtime: platform={sys.platform}, numpy={numpy_version}")
    return matches[0]


def scene_identities(scene_runtime_id):
    try:
        return SCENE_RUNTIME_REGISTRY[scene_runtime_id]["scene_identities"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unknown scene runtime: {scene_runtime_id!r}") from exc


SCENE_IDENTITIES = scene_identities(current_scene_runtime_id())


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execution_source_identity(root=ROOT):
    paths = set(Path(root).glob("*.py"))
    for directory in ("source", "runners"):
        paths.update((Path(root) / directory).rglob("*.py"))
    paths.update((Path(root) / "protocols").glob("*.json"))
    paths.update((Path(root) / "source/analysis_workspace/protocols").glob("*.json"))
    ordered = sorted(paths, key=lambda p: p.relative_to(root).as_posix())
    rows = [{"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p)}
            for p in ordered]
    return {"files": rows, "sha256": canonical_json_sha256({"files": rows})}


def load_profile(path, entrypoint):
    if not str(path).strip():
        return None
    path = Path(path).resolve()
    profile = json.loads(path.read_text(encoding="utf-8"))
    if profile.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("unknown SAC/RF development experiment")
    arm = ARMS.get(profile.get("arm"))
    if arm is None or profile.get("entrypoint") != arm[1] or entrypoint != arm[1]:
        raise ValueError("experiment arm/entrypoint mismatch")
    case, seed = int(profile["case"]), int(profile["seed"])
    arm_identity = (f"GRAPH_FED_ENGINEERING_{arm[2]}" if case != 69 and entrypoint == "train_gnn" else arm[0])
    if profile.get("experiment_arm_id") != arm_identity:
        raise ValueError("ambiguous experiment arm identity")
    if type(profile.get("engineering_only")) is not bool:
        raise ValueError("engineering_only must be an explicit boolean")
    engineering = profile["engineering_only"]
    if case not in GAMMAS or seed not in SEEDS:
        raise ValueError("unregistered feeder or development seed")
    if case != 69 and not engineering:
        raise ValueError("case33/141 main training is not authorized")
    expected_full_safety = entrypoint == "train_gnn" and case == 69
    if type(profile.get("full_safety")) is not bool or profile["full_safety"] is not expected_full_safety:
        raise ValueError("full Safety is required on P69 and unsupported on 33/141")
    expected_method = (FULL_METHOD if profile["full_safety"] else
                       "NATIVE_SAC_BASE" if entrypoint == "train_fmasac" else
                       "GRAPH_FED_ENGINEERING_NO_SAFETY")
    if profile.get("algorithm_method_id") != expected_method:
        raise ValueError("algorithm dispatch must be separate from experiment arm")
    if profile.get("epochs") != 200 or profile.get("steps_per_epoch") != 96:
        raise ValueError("only the registered 200x96 budget is allowed")
    budget = {"start_steps": 2000, "update_after": 2000, "update_every": 50, "update_times": 50}
    if profile.get("update_schedule") != budget:
        raise ValueError("main warmup/update rules must remain unchanged")
    if profile.get("checkpoint_epochs") != [100, 150, 200]:
        raise ValueError("checkpoint schedule mismatch")
    if profile.get("validation_interval") != 10:
        raise ValueError("validation must use completed epochs at interval ten")
    identities = scene_identities(profile.get("scene_runtime_id"))
    scenes = profile.get("scenes", {})
    for label, count in (("validation", 10), ("final", 20), ("engineering", 1)):
        group = scenes.get(label, [])
        expected = [
            {
                "scene_id": f"{label}_{index:02d}",
                "profile_seed": seed_value,
                "namespace": f"{EXPERIMENT_ID}/{label}/{index:02d}/0",
                "horizon_steps": 96,
                "reset_episode_index": 0,
                "profile_arrays_sha256": arrays_sha,
            }
            for index, (seed_value, arrays_sha) in enumerate(identities[label])
        ]
        if len(group) != count or group != expected:
            raise ValueError("fixed scenario identity differs from the registered manifest")
    if set(r["profile_seed"] for r in scenes["validation"]) & set(r["profile_seed"] for r in scenes["final"]):
        raise ValueError("validation and final scenarios overlap")
    all_main_seeds = {
        row["profile_seed"] for label in ("validation", "final") for row in scenes[label]
    }
    if profile.get("engineering_scenes") != scenes["engineering"] or any(
        row["profile_seed"] in all_main_seeds for row in scenes["engineering"]
    ):
        raise ValueError("engineering scene must be the distinct registered scene")
    reward = RewardConfig(**profile["reward_config"]).validated()
    if reward.mode != arm[2] or reward.gamma != GAMMAS[case] or reward.beta_f != BETAS[case]:
        raise ValueError("Reward candidate differs from frozen lineage")
    expected_scale = "../inputs/child_scale.json" if case == 69 else "../inputs/reward_calibration.json"
    if profile.get("reward_scale_source") != expected_scale:
        raise ValueError("Reward calibration path differs from the portable registered layout")
    scale = (path.parent / expected_scale).resolve()
    if (reward.calibration_sha256 != CALIBRATION_SHA256[case]
            or sha256_file(scale) != CALIBRATION_SHA256[case]):
        raise ValueError("Reward calibration source hash mismatch")
    expected_cell = f"case{case}_{profile['arm']}_seed{seed}"
    expected_role = "engineering" if engineering else "cells"
    if profile.get("cell_id") != expected_cell:
        raise ValueError("cell identity differs from the registered matrix")
    if profile.get("output_root") != f"../{expected_role}/{expected_cell}/attempt_001":
        raise ValueError("output root differs from the registered portable layout")
    if profile.get("initialization") != FRESH_INITIALIZATION:
        raise ValueError("development cell must use fresh initialization")
    if profile.get("confirmation_authorized") is not False:
        raise ValueError("development profile cannot authorize confirmation")
    if profile.get("execution_source_sha256") != execution_source_identity()["sha256"]:
        raise ValueError("development execution source changed after profile freeze")
    if engineering:
        steps = int(profile.get("engineering_stop_steps", 0))
        if not 1 <= steps <= 2112:
            raise ValueError("engineering test must have an explicit bounded step limit")
        if case == 69 and steps < 2050:
            raise ValueError("case69 engineering smoke must cross original warmup")
    elif profile.get("engineering_stop_steps") is not None:
        raise ValueError("main cell cannot carry an engineering stop")
    profile["profile_path"] = str(path)
    profile["profile_sha256"] = sha256_file(path)
    profile["output_root"] = str((path.parent / profile["output_root"]).resolve())
    return profile


def validate_effective_options(opts, profile):
    if profile is None:
        return
    expected = {
        "case_name": str(profile["case"]), "seed": profile["seed"], "epochs": 200,
        "steps_per_epoch": 96, "gamma": GAMMAS[int(profile["case"])],
        "start_steps": 2000, "update_after": 2000, "update_every": 50, "update_times": 50,
        "action_protocol": "reactive_only_vvc", "protocol_id": PHYSICS_ID,
        "topology_mode": "static", "safety_mode": "metrics",
        "profile_seed": profile["seed"], "profile_scenario": "nominal", "profile_horizon": 96,
        "profile_load_multiplier": .8 if int(profile["case"]) == 33 else 1.,
        "fuzzy_feature_mode": "off", "fuzzy_reward_mode": "off",
        "protocol_hash": protocol_sha256(protocol_id=PHYSICS_ID),
        "scenario_protocol": "seeded_daily_v1",
        "code_hash": profile["execution_source_sha256"],
        "exp_name": profile["cell_id"], "attempt_id": "attempt_001",
    }
    expected.update(effective_options(profile))
    if profile.get("effective_options") != effective_options(profile):
        raise ValueError("profile effective options differ from the registered recipe")
    if profile.get("full_safety"):
        expected["safe_rl_protocol_hash"] = profile["profile_sha256"]
    mismatch = {k: {"expected": v, "actual": getattr(opts, k, None)}
                for k, v in expected.items() if getattr(opts, k, None) != v}
    if mismatch:
        raise ValueError(f"effective development option mismatch: {mismatch}")


def effective_options(profile):
    case, seed = int(profile["case"]), int(profile["seed"])
    expected = {
        "num_agents": 2 if case == 33 else 4, "partition_seed": 0,
        "contiguous_partition": True, "topology_seed": seed, "dist_seed": seed,
        "hidden_dim": 512 if case == 69 else 256,
        "batch_size": {33: 256, 69: 128, 141: 64}[case],
        "tau": .005, "buffer_size": 100000, "actor_lr": .0003, "critic_lr": .0003,
        "auto_alpha": True, "init_alpha": .2, "entropy_ratio": .9, "grad_clip": 1.,
        "outage_k": 0, "disturbance": "none", "reset_load_mode": "keep",
        "obs_noise_std": 0., "obs_dropout_ratio": 0., "upstream_voltage_amp": 0.,
    }
    if profile["entrypoint"] == "train_gnn":
        expected.update({
            "use_bus_gnn": True, "bus_gnn_scope": "global", "bus_gnn_embed_dim": 32,
            "bus_gnn_hidden_dim": 64, "bus_gnn_layers": 2, "bus_gnn_dropout": 0.,
            "bus_gnn_weight_mode": "inv_z", "bus_gnn_lr_scale": .1,
            "bus_gnn_use_base_topology": True, "use_context": True,
            "mixer_node_feat": True, "mixer_disable_gat": False, "edge_drop": .1,
            "mixer_use_base_topology": True, "mixer_gate_init_bias": -5.,
            "mixer_gat_ramp_epochs": 50, "mixer_gate_reg": 0.,
            "mixer_gnn_lr_scale": .1, "mixer_gate_lr_scale": .1, "mixer_weight_decay": .0001,
            "adj_mode": "inv_z", "dynamic_actor_smoke_override": False,
            "dynamic_actor_e2_real_backprop": False,
            "safe_rl_enabled": case == 69,
            "safe_rl_stage": "lagrangian_constrained" if case == 69 else "baseline",
        })
        if case == 69:
            expected.update({
                "fed_mode": "none", "dynamic_actor_method": FEDERATION,
                "fed_round_every": 10, "fed_alpha": .3, "fed_personalized_topo_beta": .35,
                "fed_similarity_temperature": 2., "fed_self_weight_floor": .7,
                "fed_mix_scope": "shared_actor_only", "safe_rl_r2_enabled": True,
                "cost_value_architecture": "R1_RESIDUAL_FREE_COST_VALUE",
                "cost_target_type": N_STEP_TD, "cost_n_step_horizon": 3,
                "cost_data_control_horizon": 3,
                "cost_time_context_enabled": False, "cost_time_context_definition": "NONE",
                "safe_rl_cost_temporal_enabled": True,
                "safe_rl_dual_sampling_semantics": "COMPLETE_EPISODE_START_REPLAY",
                "safe_rl_constraint_semantics_id": "EPISODE_START_DISCOUNTED_COST_V1",
                "development_constraint_budget": BUDGET, "initial_lambda": .1, "lambda_lr": .001,
                "safe_rl_method_identity": FULL_METHOD, "lagrangian_constrained": True,
                "r2_local_cost_only": False, "r2_actor_safety_enabled": True,
                "safe_rl_protocol_id": EXPERIMENT_ID, "safe_rl_schema_version": 2,
            })
        else:
            expected.update({"fed_mode": "topo", "dynamic_actor_method": "",
                             "fed_round_every": 1, "fed_alpha": 1., "safe_rl_r2_enabled": False})
    return expected


def validate_profile_arguments(args, profile):
    if profile is None:
        return
    forbidden = (
        "safe_rl_formal_protocol_id", "safe_rl_goal04a_protocol_id",
        "safe_rl_goal04b_protocol_id", "safe_rl_goal04c_protocol_id", "safe_rl_goal04e_protocol_id",
        "safe_rl_episode_r2_protocol_id", "safe_rl_episode_r2_authorization_path",
        "safe_rl_episode_r2_arm", "safe_rl_episode_r2_phase", "safe_rl_checkpoint_path",
        "dynamic_actor_smoke_override", "dynamic_actor_e2_real_backprop",
    )
    present = [name for name in forbidden if getattr(args, name, "")]
    if present or getattr(args, "reward_dev_mode", "off") != "off":
        raise ValueError(f"new development cannot reuse legacy execution identities: {present}")


class DevelopmentTraceWriter:
    def __init__(self, path):
        from safe_rl_engineering import EngineeringTraceWriter
        self.writer = EngineeringTraceWriter(path)

    def append(self, payload):
        self.writer.append({"engineering_status": EXPERIMENT_ID, **payload})


def development_r2_config(profile):
    """Inherit C-M mathematics with a new truthful development authorization identity."""
    if not profile or not profile["full_safety"]:
        return {"enabled": False}
    if profile["case"] != 69 or profile["entrypoint"] != "train_gnn":
        raise ValueError("R2 development remains case69-only")
    return {
        "enabled": True, "phase": "sac_rf_200e_development",
        "authorization": {"experiment_id": EXPERIMENT_ID, "formal_evidence": False,
                          "profile_sha256": profile["profile_sha256"],
                          "source_sha256": profile["execution_source_sha256"]},
        "safe_rl_enabled": True, "safe_rl_stage": "lagrangian_constrained",
        "safe_rl_protocol_id": EXPERIMENT_ID,
        "safe_rl_protocol_hash": profile["profile_sha256"],
        "safe_rl_schema_version": 2, "method_identity": FULL_METHOD,
        "policy_coupling": "global_lagrangian", "local_cost_only": False,
        "fixed_penalty_eta": None, "development_constraint_budget": BUDGET,
        "constraint_budget_status": "INHERITED_MEDIUM_DEVELOPMENT_ONLY",
        "diagnostic_budget_value": None, "lambda_lr": .001, "initial_lambda": .1,
        "cost_value_architecture": "R1_RESIDUAL_FREE_COST_VALUE",
        "time_context_enabled": False, "time_context_definition": "NONE",
        "cost_target_type": N_STEP_TD, "n_step_horizon": 3,
        "cost_data_control_horizon": 3,
        "constraint_semantics_id": "EPISODE_START_DISCOUNTED_COST_V1",
    }
