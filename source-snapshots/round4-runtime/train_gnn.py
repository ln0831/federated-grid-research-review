import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import os
import time
import importlib
import argparse 
import atexit
import hashlib
from contextlib import nullcontext
import json
import re
import random
import sys
from pathlib import Path
from tqdm import tqdm

TRAINING_REVISION_ROOT = Path(__file__).resolve().parents[1]
if str(TRAINING_REVISION_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_REVISION_ROOT))

from execution_device import (
    device_metadata, fork_device_rng, resolve_torch_device, validate_portable_scope,
)
from reward_variants import (
    GzipJsonlWriter,
    REWARD_MODES,
    RewardConfig,
    RewardController,
    capture_voltage_snapshot,
    controlled_q_by_agent,
    discounted_shaping_sum,
    environment_mapping_identity,
    flatten_vectors,
    vector_l1_delta,
)
from sac_rf_200e_profile import (
    DevelopmentTraceWriter, development_r2_config, load_profile, validate_effective_options,
    validate_profile_arguments,
)

# ==========================================
# 导入 GNN 相关模块
# ==========================================
from networks import LocalActor, LocalCritic 
from r3_graph import Round3GraphMixer as GraphMixer, configure_graph, node_features as round3_node_features
from r3_learning import (
    apply_round3_options, build_cost_critic, entropy_targets, alpha_for_region,
    weighted_entropy, temperature_loss, Round3FederationController, mechanism_state,
)
from r4_twinq import (
    actor_complete_reward_value, build_secondary_checkpoint_state,
    clipped_complete_reward, complete_reward_value, independent_critic_rng,
    mean_twin_td_loss, replay_reward_components,
    reward_critic_mode, secondary_critic_seed, twin_value_diagnostics,
)
from legacy_update_utils import (
    LEGACY_ALPHA_MIN,
    actor_gradient_statistics,
    append_actor_gradient_record,
    build_cosine_scheduler,
    clamp_log_alpha_,
    cosine_lr_floor,
    detached_temperature,
    deterministic_modules,
    frozen_evaluating_modules,
    parameter_update_norm,
    prepare_target_modules,
    refresh_actor_observations,
    replay_critic_reference,
)
from gnn_utils import get_agent_adjacency
from fmasac_utils import (
    CHECKPOINT_SCHEMA_VERSION,
    CompleteEpisodeStartUnavailable,
    CostHorizonUnavailable,
    MultiAgentReplayBuffer,
    apply_fed_mix_scope,
    atomic_torch_save,
    build_personalized_fed_weights,
    build_personalized_fed_weights_v2,
    checkpoint_output_paths,
    capture_floating_state,
    complete_checkpoint_metadata,
    measure_parameter_drift,
    soft_update,
    hard_update,
    load_torch_checkpoint,
    topology_weighted_mix,
    reset_optimizers_state,
)
from context_utils import context_from_obs_list

# Local bus-level encoder (variable-length obs -> fixed embedding)
from bus_gnn_encoder import build_bus_encoders
from global_bus_gnn_encoder import build_global_bus_encoder, GlobalBusGCNEncoder
from q1_vvc_protocol import (
    LEGACY_ACTION_PROTOCOL,
    REACTIVE_ACTION_PROTOCOL,
    CONSTANT_Q_PROTOCOL_IDS,
    CASE69_DYNAMIC_ACTOR_V2_TOPOMATCH_PROTOCOL_ID,
    CASE69_PERSONALIZED_V2_DEBUG_STAGE2_PROTOCOL_ID,
    profile_load_multiplier_for_case,
    protocol_sha256,
    require_explicit_reactive_protocol_id,
)
from dynamic_actor_federation import METHOD_IDS
from dynamic_actor_runtime import DynamicActorFederationController
from runtime_guard import assert_runtime_paths
from safe_rl_cost_critic import (
    COST_CRITIC_ONLY_STAGE,
    R0_COST_VALUE_ARCHITECTURE,
    R1_COST_VALUE_ARCHITECTURE,
    LocalCostCritic,
    build_cost_critic_checkpoint_state,
    cost_value_update,
)
from safe_rl_cost_revision import (
    validate_runtime_config as validate_goal04c_runtime_config,
)
from safe_rl_cost_value_revision import (
    validate_runtime_config as validate_goal04e_runtime_config,
)
from safe_rl_formal_protocol import (
    apply_formal_checkpoint_identity,
    formal_safe_mode_config,
    validate_runtime_config as validate_formal_runtime_config,
)
from lagrangian_constraint import (
    LAGRANGIAN_CONSTRAINED_STAGE,
    GlobalLagrangianConstraint,
    build_lagrangian_checkpoint_state,
    build_lambda_optimizer,
    constrained_actor_objective,
    joint_cost_for_actor,
    load_cost_checkpoint_for_lagrangian_transition,
    load_lagrangian_checkpoint_state,
    validate_safe_rl_mode_config,
)
from safety_cost import SAFETY_COST_DEFINITION_ID
from safe_rl_stage_contract import SAFE_RL_STAGE_BASELINE
from safe_rl_episode_constraint import (
    CONSTRAINT_SEMANTICS_ID,
    DUAL_SAMPLING_COMPLETE_EPISODE_START,
    DUAL_SAMPLING_REPLAY_OCCUPANCY,
)
from safe_rl_r2_runtime import (
    FIXED_PENALTY_ETA,
    LocalMeanCostAggregator,
    fixed_penalty_actor_objective,
    local_cost_value_update,
    validate_r2_runtime_config,
)
from safe_rl_engineering import (
    EngineeringTraceWriter,
    action_statistics,
    build_engineering_training_state,
    calibration_payload,
    evaluating_modules,
    load_engineering_training_state,
    modules_gradient_norm,
    modules_parameters_finite,
    realized_safety_cost_from_info,
    sha256_file,
    tensor_statistics,
    validate_goal04a_runtime_config,
    write_json_with_sha,
)
from safe_rl_cost_diagnosis import (
    collect_calibration_dataset,
    evaluate_calibration_dataset,
    preserve_global_rng_state,
    save_calibration_dataset,
    validate_runtime_config as validate_goal04b_runtime_config,
    write_csv_no_overwrite,
)


def modules_state_sha256(modules):
    digest = hashlib.sha256()
    for module_index, module in enumerate(modules):
        for key, value in sorted(module.state_dict().items()):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(str(module_index).encode('ascii'))
            digest.update(b'\0')
            digest.update(key.encode('utf-8'))
            digest.update(b'\0')
            digest.update(str(array.dtype).encode('ascii'))
            digest.update(b'\0')
            digest.update(str(tuple(array.shape)).encode('ascii'))
            digest.update(b'\0')
            digest.update(array.tobytes(order='C'))
    return digest.hexdigest()


ROUND4_RUNTIME_ROOT = Path(__file__).resolve().parent
DYNAMIC_ACTOR_REVISION_ROOT = Path(__file__).resolve().parents[2]
INHERITED_ROUND3_RUNTIME_ROOT = DYNAMIC_ACTOR_REVISION_ROOT / '14_module_screening_20261115/runtime'
DYNAMIC_ACTOR_SOURCE_ROOT = DYNAMIC_ACTOR_REVISION_ROOT / '01_training_code/02_case69实验原版/project/source'
ROUND4_LEGACY_PROJECT = DYNAMIC_ACTOR_SOURCE_ROOT.parent


def dynamic_actor_runtime_origin_evidence(env_module):
    module_names = (
        "networks",
        "networks_gnn",
        "gnn_utils",
        "fmasac_utils",
        "q1_vvc_protocol",
        "dynamic_actor_federation",
        "dynamic_actor_optimizer",
        "dynamic_actor_runtime",
        "dynamic_actor_window",
        "runtime_guard",
    )
    module_files = {
        "train_gnn": Path(__file__).resolve(),
        "env_module": Path(env_module.__file__).resolve(),
    }
    for name in module_names:
        module = sys.modules.get(name)
        module_path = getattr(module, "__file__", None)
        if module_path is None:
            raise RuntimeError(f"required runtime module has no source path: {name}")
        module_files[name] = Path(module_path).resolve()
    for name, path in module_files.items():
        expected = ROUND4_RUNTIME_ROOT if name == 'train_gnn' else ROUND4_LEGACY_PROJECT
        if not path.is_relative_to(expected):
            raise RuntimeError(f'Round4 runtime module {name} is outside its declared source: {path}')
    for name, expected in (('r3_learning', INHERITED_ROUND3_RUNTIME_ROOT),
                           ('r3_graph', INHERITED_ROUND3_RUNTIME_ROOT),
                           ('r4_twinq', ROUND4_RUNTIME_ROOT)):
        path = Path(sys.modules[name].__file__).resolve()
        if not path.is_relative_to(expected):
            raise RuntimeError(f'Round4 extension {name} is outside its declared source: {path}')
        module_files[name] = path
    result = assert_runtime_paths(
        revision_root=DYNAMIC_ACTOR_REVISION_ROOT,
        source_root=DYNAMIC_ACTOR_SOURCE_ROOT,
        entry_script=Path(__file__).resolve(),
        pythonpath=[
            DYNAMIC_ACTOR_REVISION_ROOT,
            DYNAMIC_ACTOR_SOURCE_ROOT,
            ROUND4_RUNTIME_ROOT,
            INHERITED_ROUND3_RUNTIME_ROOT,
            ROUND4_LEGACY_PROJECT,
        ],
        module_files=module_files,
    )
    result['extension_source'] = 'ROUND4_TWIN_Q_WITH_INHERITED_ROUND3_EXTENSIONS'
    result['module_sha256'] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for name, path in module_files.items()}
    return result


def build_federation_weight_matrix(opts, net, areas, topology_weights):
    """Build the requested federation matrix without applying parameter updates."""

    mode = str(getattr(opts, "fed_mode", "none")).strip().lower()
    if isinstance(topology_weights, torch.Tensor):
        weights = topology_weights.detach().float().clone()
    else:
        weights = torch.tensor(topology_weights, dtype=torch.float32)
    if mode == "fedavg":
        return torch.ones_like(weights)
    if mode == "personalized":
        return build_personalized_fed_weights(
            net,
            areas,
            weights,
            topo_beta=float(
                getattr(opts, "fed_personalized_topo_beta", 0.7)
            ),
        )
    if mode == "personalized_v2_debug":
        return build_personalized_fed_weights_v2(
            net,
            areas,
            weights,
            topo_beta=float(
                getattr(opts, "fed_personalized_topo_beta", 0.35)
            ),
            similarity_temperature=float(
                getattr(opts, "fed_similarity_temperature", 1.0)
            ),
            self_weight_floor=float(
                getattr(opts, "fed_self_weight_floor", 0.55)
            ),
        )
    return weights


def federation_identity_metadata(opts):
    """Return the complete Stage-2 federation identity for traces/checkpoints."""

    metadata = {
        "fed_mode": str(getattr(opts, "fed_mode", "none")),
        "fed_alpha": float(getattr(opts, "fed_alpha", 0.0)),
        "fed_round_every": int(getattr(opts, "fed_round_every", 0)),
        "fed_personalized_topo_beta": float(
            getattr(opts, "fed_personalized_topo_beta", 0.35)
        ),
        "fed_similarity_temperature": float(
            getattr(opts, "fed_similarity_temperature", 1.0)
        ),
        "fed_self_weight_floor": float(
            getattr(opts, "fed_self_weight_floor", 0.55)
        ),
        "fed_mix_scope": str(
            getattr(opts, "fed_mix_scope", "shared_actor_and_critic")
        ),
    }
    dynamic_method = str(
        getattr(opts, "dynamic_actor_method", "")
    ).strip()
    if dynamic_method:
        metadata.update(
            {
                "dynamic_actor_method": dynamic_method,
                "dynamic_actor_formal_fed_round_every": 10,
                "dynamic_actor_smoke_override": bool(
                    getattr(opts, "dynamic_actor_smoke_override", False)
                ),
                "dynamic_actor_actor_scope": "l2_l3_only",
                "dynamic_actor_critic_scope": "fully_local",
                "dynamic_actor_bus_encoder_federation": "forbidden",
                "dynamic_actor_runtime_origin": dict(
                    getattr(opts, "dynamic_actor_runtime_origin", {})
                ),
            }
        )
    return metadata


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, and Torch RNGs for reproducible experiment runs."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def append_federation_trace(path: str, record: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass


def agent_node_features_from_obs_list(obs_list_tensors, clip_val=5.0, *, bus_counts=None, boundary_schema=None):
    return round3_node_features(obs_list_tensors, clip_val, bus_counts=bus_counts,
                               boundary_schema=boundary_schema)


def refresh_adjacency(env, mixer, target_mixer, opts):
    """Recompute agent adjacency and push into mixers.

    ⚠️  Off-policy + topology randomization note
    ------------------------------------------
    When topology_mode=random_reset, the replay buffer contains transitions from
    many different outage topologies. If we always use the *current episode*
    adjacency to train on a mixed batch, it creates a topology/transition
    mismatch that can hurt learning and make the GNN mixer underperform.

    Therefore, by default we use the **base (pre-outage) topology** to build the
    agent adjacency for the GraphMixer. You can switch to the current topology
    via:
        --no_mixer_use_base_topology
    """
    if getattr(opts, 'mixer_disable_gat', False):
        adj_matrix = torch.eye(opts.num_agents, device=opts.device, dtype=torch.float32)
        mixer.set_adjacency(adj_matrix)
        target_mixer.set_adjacency(adj_matrix)
        return adj_matrix

    be = _base_env(env)
    if getattr(opts, 'mixer_use_base_topology', True) and hasattr(be, 'net_orig'):
        net_for_adj = be.net_orig
    else:
        net_for_adj = be.net
    adj_matrix = get_agent_adjacency(net_for_adj, be.areas, device=opts.device, mode=opts.adj_mode)
    mixer.set_adjacency(adj_matrix)
    target_mixer.set_adjacency(adj_matrix)
    return adj_matrix


def _base_env(env):
    """Unwrap ScenarioWrapper if present."""
    return getattr(env, 'env', env)


def seed_env_spaces(env, seed: int) -> None:
    """Seed Gym-style action/observation spaces, including wrapped envs."""
    seen = set()
    cur = env
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        try:
            if hasattr(cur, 'seed'):
                cur.seed(int(seed))
        except Exception:
            pass
        for attr, offset in (('action_space', 0), ('observation_space', 1000)):
            spaces = getattr(cur, attr, None)
            if spaces is None:
                continue
            if not isinstance(spaces, (list, tuple)):
                spaces = [spaces]
            for idx, space in enumerate(spaces):
                try:
                    if hasattr(space, 'seed'):
                        space.seed(int(seed) + offset + idx)
                except Exception:
                    pass
        cur = getattr(cur, 'env', None)


def refresh_bus_encoders(env, bus_encoders, target_bus_encoders=None):
    """Refresh bus adjacency for encoder(s) after topology/outage changes.

    - For legacy local encoders: refresh each area's adjacency.
    - For global encoder: refresh only if it is configured to use current topology.
    """
    if bus_encoders is None:
        return
    be = _base_env(env)
    try:
        net_cur = be.net
        net_base = getattr(be, 'net_orig', net_cur)
    except Exception:
        return

    def _refresh_one(enc, net_to_use):
        try:
            enc.refresh(net_to_use)
        except Exception:
            pass

    if isinstance(bus_encoders, GlobalBusGCNEncoder):
        net_to_use = net_base if getattr(bus_encoders, 'use_base_topology', True) else net_cur
        _refresh_one(bus_encoders, net_to_use)
    else:
        for enc in bus_encoders:
            net_to_use = net_base if getattr(enc, 'use_base_topology', True) else net_cur
            _refresh_one(enc, net_to_use)

    if target_bus_encoders is not None:
        if isinstance(target_bus_encoders, GlobalBusGCNEncoder):
            net_to_use = net_base if getattr(target_bus_encoders, 'use_base_topology', True) else net_cur
            _refresh_one(target_bus_encoders, net_to_use)
        else:
            for enc in target_bus_encoders:
                net_to_use = net_base if getattr(enc, 'use_base_topology', True) else net_cur
                _refresh_one(enc, net_to_use)
def compute_bus_embeddings(bus_encoders, obs_list_tensors, *, detach: bool = False):
    """Compute per-agent bus-GNN embeddings for a list of observations.

    Supports:
      - list[AreaBusGCNEncoder]   (legacy local-per-area)
      - GlobalBusGCNEncoder       (Scheme-B global shared encoder)

    Args:
        bus_encoders: encoder object(s) or None
        obs_list_tensors: list of tensors, each [B, D_i]
        detach: if True, detach the resulting embeddings (no gradient)

    Returns:
        z_list: list of tensors, each [B, embed_dim]
    """
    if bus_encoders is None:
        return None
    if isinstance(bus_encoders, GlobalBusGCNEncoder):
        z_list = bus_encoders(obs_list_tensors)
    else:
        # legacy: compute one by one
        z_list = [enc(o) for enc, o in zip(bus_encoders, obs_list_tensors)]
    if detach:
        z_list = [z.detach() for z in z_list]
    return z_list


def episode_start_dual_prediction(
    *,
    buffer,
    batch_size,
    opts,
    actors,
    bus_encoders,
    cost_critics,
    cost_mixer,
):
    """Evaluate Qc(s0, pi(s0)) on complete replay episodes only."""

    batch = buffer.sample_complete_episode_starts(
        batch_size,
        return_indices=True,
    )
    start_obs = [value.to(opts.device) for value in batch[0]]
    start_indices = batch[-1].cpu().numpy()
    if not np.all(buffer.cost_timesteps[start_indices] == 0):
        raise RuntimeError("episode-start dual batch contains a nonzero timestep")
    start_node_features = (
        agent_node_features_from_obs_list(start_obs, bus_counts=getattr(opts, 'retune_bus_counts', None), boundary_schema=getattr(opts, 'r3_boundary_schema', None))
        if getattr(opts, 'mixer_node_feat', False)
        else None
    )
    start_states = refresh_actor_observations(
        start_obs, bus_encoders if opts.use_bus_gnn else None, compute_bus_embeddings
    )
    start_time_context = None
    if opts.cost_time_context_enabled:
        start_time_context = buffer.cost_time_context(start_indices)[0].to(opts.device)
        if torch.any(start_time_context != 0.0):
            raise RuntimeError("episode-start Cost time context must equal zero")
    with fork_device_rng(opts.device):
        with torch.no_grad():
            start_actions = [
                actor.sample(state)[0].detach()
                for actor, state in zip(actors, start_states)
            ]
            prediction = joint_cost_for_actor(
                cost_critics=cost_critics,
                cost_mixer=cost_mixer,
                states=start_states,
                current_actions=start_actions,
                node_features=start_node_features,
                time_context=start_time_context,
            )
    episode_ids = buffer.cost_episode_ids[start_indices]
    return prediction, {
        'dual_sampling_semantics': DUAL_SAMPLING_COMPLETE_EPISODE_START,
        'sample_count': int(start_indices.size),
        'unique_episode_count': int(np.unique(episode_ids).size),
        'minimum_timestep': int(buffer.cost_timesteps[start_indices].min()),
        'maximum_timestep': int(buffer.cost_timesteps[start_indices].max()),
    }

def add_bool_arg(parser: argparse.ArgumentParser, name: str, default: bool, help: str):
    """Add a boolean flag with both positive and negative forms.

    Example:
        add_bool_arg(parser, '--mixer_node_feat', default=True, help='...')
    will add:
        --mixer_node_feat         (set True)
        --no_mixer_node_feat      (set False)

    This keeps Windows/PowerShell usage simple and avoids relying on
    argparse.BooleanOptionalAction (for Python < 3.9 compatibility).
    """
    dest = name.lstrip('-').replace('-', '_')
    grp = parser.add_mutually_exclusive_group(required=False)
    grp.add_argument(name, dest=dest, action='store_true', help=help + ' (enable)')
    grp.add_argument(f'--no_{dest}', dest=dest, action='store_false', help=help + ' (disable)')
    parser.set_defaults(**{dest: bool(default)})

class Opts:
    def __init__(self):
        parser = argparse.ArgumentParser(description="GNN-FMASAC: Topology-Aware Voltage Control (Fair Compare)")

        # [环境选择]
        parser.add_argument('--case', type=str, default='33',
                            choices=['33', '69', '141', 'ober'],
                            help="Select grid case")
        parser.add_argument('--gpu', type=str, default='0', help="GPU ID")
        parser.add_argument('--portable_device_runtime', action='store_true',
                            help='Independent development device mode; not frozen formal execution.')
        parser.add_argument('--device', type=str, default='auto',
                            help="Torch device: auto, cpu, cuda, or cuda:<id>. 'cuda' uses --gpu.")
        parser.add_argument('--seed', type=int, default=0,
                            help='Global random seed for Python, NumPy, Torch, initialization, and replay sampling.')
        parser.add_argument('--log_dir', type=str, default='./logs', help='TensorBoard log root directory')
        parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Checkpoint output directory')
        parser.add_argument('--exp_name', type=str, default='', help='Optional experiment name for log/checkpoint naming')
        parser.add_argument('--result_track', type=str, default='')
        parser.add_argument('--representation_graph_label', type=str, default='')
        parser.add_argument('--value_mixer_label', type=str, default='')
        parser.add_argument(
            '--action_protocol',
            type=str,
            default=LEGACY_ACTION_PROTOCOL,
            choices=[LEGACY_ACTION_PROTOCOL, REACTIVE_ACTION_PROTOCOL],
        )
        parser.add_argument('--protocol_id', type=str, default='')
        parser.add_argument('--protocol_hash', type=str, default='')
        parser.add_argument('--profile_seed', type=int, default=None)
        parser.add_argument(
            '--profile_scenario',
            type=str,
            default='nominal',
            choices=['nominal', 'high_load_low_pv', 'rapid_cloud', 'upstream_sag'],
        )
        parser.add_argument('--profile_horizon', type=int, default=96)
        parser.add_argument('--profile_load_multiplier', type=float, default=None)
        parser.add_argument('--scenario_protocol', type=str, default='unspecified')
        parser.add_argument('--code_hash', type=str, default='')
        parser.add_argument('--attempt_id', type=str, default=os.environ.get('Q1_ATTEMPT_ID', ''))

        # Reward-only development. The default remains the untouched historical path.
        parser.add_argument('--reward_dev_mode', default='off', choices=REWARD_MODES)
        parser.add_argument('--reward_beta_f', type=float, default=None)
        parser.add_argument('--reward_beta_phi', type=float, default=None)
        parser.add_argument('--reward_s_phi', type=float, default=None)
        parser.add_argument('--reward_calibration_sha256', type=str, default='')
        parser.add_argument('--reward_manifest_sha256', type=str, default='')
        parser.add_argument('--reward_transition_trace', type=str, default='')
        parser.add_argument('--reward_update_trace', type=str, default='')
        parser.add_argument('--reward_final_checkpoint', type=str, default='')
        parser.add_argument('--reward_cell_id', type=str, default='')
        parser.add_argument('--reward_steps_per_epoch', type=int, default=None)

        # [训练超参]
        parser.add_argument('--sac_rf_profile', type=str, default='')
        parser.add_argument('--epochs', type=int, default=None)
        parser.add_argument('--batch_size', type=int, default=None)
        parser.add_argument('--hidden_dim', type=int, default=None)

        # [学习率分离] —— 与 train_fmasac.py 对齐
        parser.add_argument('--actor_lr', type=float, default=None)
        parser.add_argument('--critic_lr', type=float, default=None)

        # [高级特性开关]
        add_bool_arg(parser, '--auto_alpha', default=True, help='Auto temperature tuning (SAC)')
        parser.add_argument('--init_alpha', type=float, default=0.2)
        parser.add_argument('--entropy_ratio', type=float, default=0.9)
        parser.add_argument('--grad_clip', type=float, default=1.0)
        parser.add_argument('--val_episodes', type=int, default=5)


        # [Topology partition & adjacency options]
        parser.add_argument('--no_contiguous_partition', action='store_true', default=False,
                    help="Disable topology-contiguous area partition (fallback to np.array_split).")
        parser.add_argument('--partition_seed', type=int, default=0, help="Seed for contiguous partition.")
        parser.add_argument('--adj_mode', type=str, default='inv_z', choices=['inv_z','count','binary','sensitivity_proxy'],
                    help="Inter-area adjacency weighting mode for GNN mixer.")

        # [GNN mixer stabilization / capacity]
        add_bool_arg(parser, '--mixer_node_feat', default=True,
                     help='Use per-agent node features (derived from observations) as GAT inputs.')
        parser.add_argument('--edge_drop', type=float, default=0.10,
                            help='DropEdge probability for the GAT branch (helps topology generalization).')
        add_bool_arg(parser, '--mixer_use_base_topology', default=True,
                     help='Use base (pre-outage) topology to build agent adjacency for GraphMixer (recommended with replay).')
        parser.add_argument('--mixer_gate_init_bias', type=float, default=-5.0,
                            help='Initial gate bias for GraphMixer (more negative => closer to MLP-only at start).')
        parser.add_argument('--mixer_gat_ramp_epochs', type=int, default=50,
                            help='Linear ramp epochs for GAT branch scale from 0->1. Set 0 to disable.')
        parser.add_argument('--mixer_gate_reg', type=float, default=0.0,
                            help='Regularization on mean gate value (encourages staying near baseline).')
        add_bool_arg(parser, '--mixer_disable_gat', default=False,
                     help='Force GAT branch contribution to 0 (MLP-only mixer ablation).')
        parser.add_argument('--mixer_gnn_lr_scale', type=float, default=0.1,
                            help='LR scale for GAT branch parameters relative to critic_lr.')
        parser.add_argument('--mixer_gate_lr_scale', type=float, default=0.1,
                            help='LR scale for gate parameters relative to critic_lr.')
        parser.add_argument('--mixer_weight_decay', type=float, default=1e-4,
                            help='Weight decay applied to GAT branch parameters (not MLP/gate).')

        # [Bus-level GNN encoder] (variable-length obs -> fixed embedding)
        parser.add_argument('--no_bus_gnn', action='store_true', default=False,
                            help='Disable bus-level local GNN encoder (bus_gnn).')
        parser.add_argument('--bus_gnn_embed_dim', type=int, default=32, help='Bus-GNN embedding dimension appended to obs.')
        parser.add_argument('--bus_gnn_hidden_dim', type=int, default=64, help='Bus-GNN hidden dimension.')
        parser.add_argument('--bus_gnn_layers', type=int, default=2, help='Bus-GNN message passing layers.')
        parser.add_argument('--bus_gnn_dropout', type=float, default=0.0, help='Bus-GNN dropout.')
        parser.add_argument('--bus_gnn_weight_mode', type=str, default='inv_z', choices=['inv_z','binary','count','sensitivity_proxy'],
                            help='Bus-GNN intra-area edge weights.')
        parser.add_argument('--bus_gnn_lr_scale', type=float, default=0.1,
                            help='LR scale for bus-GNN parameters relative to critic_lr.')
        # [Bus-level GNN scope]
        # 'global' = Scheme-B: shared full-graph encoder + per-agent readout (recommended)
        # 'local'  = old behavior: per-area encoders (each agent only sees its subgraph)
        parser.add_argument('--bus_gnn_scope', type=str, default='global', choices=['global','local'],
                            help="Bus-GNN scope: global(shared full graph) or local(per-area).")
        add_bool_arg(parser, '--bus_gnn_use_base_topology', default=True,
                     help='Use base (pre-outage) topology to build bus-GNN adjacency (more stable with replay + outages).')

        # [Topology-aware federated aggregation]
        parser.add_argument('--fed_mode', type=str, default='none', choices=['topo','fedavg','personalized','personalized_v2_debug','none'],
                            help='Federated mixing of shared parameters across agents.')
        parser.add_argument('--fed_round_every', type=int, default=1, help='Federated aggregation frequency (epochs).')
        parser.add_argument('--fed_alpha', type=float, default=1.0, help='Aggregation strength (0..1).')
        parser.add_argument('--fed_personalized_topo_beta', type=float, default=0.7,
                            help='Personalized Fed weight blend: beta*topology + (1-beta)*area profile similarity.')
        parser.add_argument('--fed_similarity_temperature', type=float, default=1.0,
                            help='Stage-2 profile similarity temperature; must be positive.')
        parser.add_argument('--fed_self_weight_floor', type=float, default=0.55,
                            help='Stage-2 minimum diagonal weight in the final pre-alpha federation matrix.')
        parser.add_argument('--fed_mix_scope', type=str, default='shared_actor_and_critic',
                            choices=['shared_actor_only','shared_actor_and_critic'],
                            help='Stage-2 shared hidden-layer scope.')
        parser.add_argument('--fed_trace_path', type=str, default='',
                            help='Optional JSONL path for per-round federation weight and parameter-drift evidence.')
        add_bool_arg(parser, '--fed_use_base_topology', default=True,
                     help='Use base topology (pre-outage) for weight matrix W. Recommended for stability.')
        parser.add_argument(
            '--dynamic_actor_method',
            type=str,
            default='',
            choices=['', *METHOD_IDS],
            help='Frozen case69 Dynamic Actor-Only Federation method ID.',
        )
        parser.add_argument(
            '--dynamic_actor_smoke_override',
            action='store_true',
            default=False,
            help='Allow fed_round_every=1 only for preregistered E2 smoke.',
        )
        parser.add_argument(
            '--dynamic_actor_e2_real_backprop',
            action='store_true',
            default=False,
            help='Enable the locked short E2 schedule with real optimizer steps.',
        )
        parser.add_argument(
            '--dynamic_actor_e2_steps_per_epoch',
            type=int,
            default=0,
            help='E2-only steps per epoch; forbidden outside the real-backprop smoke.',
        )

        # [Topology change / outage settings]
        # NOTE: default to 'static' so running without flags reproduces the original (no-topology-shift) setting.
        parser.add_argument('--topology_mode', type=str, default='static', choices=['static','random_reset','reconfig_reset','island_reset'],
                            help="Network topology mode. 'random_reset' applies connected line outages when feasible; 'island_reset' allows outage-created unsupplied islands; 'reconfig_reset' applies curated connected branch exchanges for case141.")
        parser.add_argument('--outage_k', type=int, default=None,
                            help="Number of line outages per episode when topology_mode=random_reset. If omitted, use paper-style defaults per case.")
        parser.add_argument('--outage_policy', type=str, default='local', choices=['global','local'],
            help="Outage sampling policy when topology_mode=random_reset. 'local' samples k line faults within an r-hop neighborhood (paper-style).")
        parser.add_argument('--outage_radius', type=int, default=2,
            help="Neighborhood radius (in hops) for outage_policy=local.")
        parser.add_argument('--avoid_slack_hops', type=int, default=1,
            help="Avoid faulting lines within <= this hop distance from the slack bus (reduces system-wide collapse).")
        parser.add_argument('--topology_seed', type=int, default=0,
                            help="Base seed for deterministic outage sampling (seed + episode_idx).")

        # [Safety metrics / optional rule shield]
        parser.add_argument('--safety_mode', type=str, default='metrics', choices=['off','metrics','rule_shield'],
                            help="Safety handling: metrics only by default; rule_shield is an explicit ablation.")
        parser.add_argument('--shield_low_v', type=float, default=0.94)
        parser.add_argument('--shield_high_v', type=float, default=1.06)
        parser.add_argument('--shield_min_q_action', type=float, default=0.5)
        parser.add_argument('--shield_p_cap_ratio', type=float, default=0.85)
        add_bool_arg(
            parser,
            '--safe_rl_enabled',
            default=False,
            help='Enable the development-only independent Cost Critic path.',
        )
        parser.add_argument(
            '--safe_rl_stage',
            type=str,
            default=SAFE_RL_STAGE_BASELINE,
            choices=[
                SAFE_RL_STAGE_BASELINE,
                COST_CRITIC_ONLY_STAGE,
                LAGRANGIAN_CONSTRAINED_STAGE,
            ],
        )
        parser.add_argument('--safe_rl_protocol_id', type=str, default='')
        parser.add_argument('--safe_rl_protocol_hash', type=str, default='')
        parser.add_argument(
            '--development_constraint_budget',
            type=float,
            default=None,
            help=(
                'Explicit development-only budget for lagrangian_constrained; '
                'no formal or implicit default exists.'
            ),
        )
        parser.add_argument('--safe_rl_goal04a_protocol_id', type=str, default='')
        parser.add_argument('--safe_rl_goal04a_protocol_hash', type=str, default='')
        parser.add_argument('--safe_rl_engineering_trace_path', type=str, default='')
        parser.add_argument('--safe_rl_engineering_calibration_path', type=str, default='')
        parser.add_argument(
            '--safe_rl_checkpoint_mode',
            type=str,
            default='fresh',
            choices=['fresh', 'constrained_resume', 'cost_to_constrained_transition'],
        )
        parser.add_argument('--safe_rl_checkpoint_path', type=str, default='')
        parser.add_argument('--safe_rl_goal04b_protocol_id', type=str, default='')
        parser.add_argument('--safe_rl_goal04b_protocol_hash', type=str, default='')
        parser.add_argument('--safe_rl_goal04b_output_root', type=str, default='')
        parser.add_argument('--safe_rl_goal04b_calibration_seed', type=int, default=-1)
        parser.add_argument(
            '--cost_value_architecture',
            type=str,
            default=R0_COST_VALUE_ARCHITECTURE,
            choices=[R0_COST_VALUE_ARCHITECTURE, R1_COST_VALUE_ARCHITECTURE],
        )
        parser.add_argument('--safe_rl_goal04c_protocol_id', type=str, default='')
        parser.add_argument('--safe_rl_goal04c_protocol_hash', type=str, default='')
        parser.add_argument('--safe_rl_goal04c_output_root', type=str, default='')
        parser.add_argument('--safe_rl_goal04c_calibration_seed', type=int, default=-1)
        parser.add_argument('--safe_rl_goal04e_protocol_id', type=str, default='')
        parser.add_argument('--safe_rl_goal04e_protocol_hash', type=str, default='')
        parser.add_argument('--safe_rl_goal04e_output_root', type=str, default='')
        parser.add_argument('--safe_rl_goal04e_cell_id', type=str, default='')
        parser.add_argument('--safe_rl_goal04e_calibration_seed', type=int, default=-1)
        parser.add_argument('--safe_rl_formal_protocol_id', type=str, default='')
        parser.add_argument('--safe_rl_formal_protocol_hash', type=str, default='')
        parser.add_argument('--safe_rl_formal_output_root', type=str, default='')
        parser.add_argument('--safe_rl_formal_cell_id', type=str, default='')
        parser.add_argument('--safe_rl_formal_authorization_path', type=str, default='')
        parser.add_argument('--formal_constraint_budget', type=float, default=None)
        parser.add_argument('--safe_rl_formal_n_step_horizon', type=int, default=3)
        parser.add_argument('--safe_rl_formal_evaluation_seed', type=int, default=-1)
        parser.add_argument(
            '--safe_rl_dual_sampling_semantics',
            type=str,
            default=DUAL_SAMPLING_REPLAY_OCCUPANCY,
            choices=[
                DUAL_SAMPLING_REPLAY_OCCUPANCY,
                DUAL_SAMPLING_COMPLETE_EPISODE_START,
            ],
        )
        parser.add_argument(
            '--safe_rl_constraint_semantics_id',
            type=str,
            default='',
        )
        parser.add_argument('--safe_rl_episode_r2_protocol_id', type=str, default='')
        parser.add_argument('--safe_rl_episode_r2_protocol_hash', type=str, default='')
        parser.add_argument('--safe_rl_episode_r2_authorization_path', type=str, default='')
        parser.add_argument('--safe_rl_episode_r2_arm', type=str, default='')
        parser.add_argument(
            '--safe_rl_episode_r2_phase',
            type=str,
            default='',
            choices=['', 'engineering_pilot', 'calibration', 'confirmation'],
        )
        parser.add_argument('--safe_rl_episode_r2_budget_name', type=str, default='')
        parser.add_argument('--safe_rl_episode_r2_budget_value', type=float, default=None)
        parser.add_argument('--safe_rl_episode_r2_trace_path', type=str, default='')
        parser.add_argument(
            '--safe_rl_episode_r2_fixed_penalty_eta',
            type=float,
            default=FIXED_PENALTY_ETA,
        )

        # [Disturbance scenarios (A/B/C): tidal / step / combined]
        parser.add_argument('--disturbance', type=str, default='none',
                            choices=['none','tidal','step','tidal_step'],
                            help="Disturbance mode: A=tidal, C=tidal_step. B is controlled by topology_mode/outages.")
        parser.add_argument('--reset_load_mode', type=str, default='keep', choices=['keep','base'],
                            help="Load reset mode: keep env.reset random jitter, or force base loads (deterministic).")
        # tidal params
        parser.add_argument('--tidal_period', type=int, default=96, help='Period (steps) for tidal profile.')
        parser.add_argument('--tidal_load_base', type=float, default=1.0, help='Baseline load scale for tidal.')
        parser.add_argument('--tidal_load_amp', type=float, default=0.2, help='Amplitude for tidal load scale.')
        parser.add_argument('--tidal_pv_base', type=float, default=1.0, help='Baseline PV availability scale for tidal.')
        parser.add_argument('--tidal_pv_amp', type=float, default=0.5, help='Amplitude for tidal PV availability scale.')
        parser.add_argument('--tidal_phase', type=float, default=0.0, help='Phase (radians) for tidal sinusoid.')
        # step params
        parser.add_argument('--step_t', type=int, default=24, help='Step time (step index) for step disturbance.')
        parser.add_argument('--step_factor', type=float, default=1.2, help='Multiplicative factor for step disturbance.')
        parser.add_argument('--step_target', type=str, default='random_agent',
                            choices=['all','random_agent','agent0','agent1','agent2','agent3'],
                            help='Where to apply the step disturbance (loads).')
        parser.add_argument('--dist_seed', type=int, default=0, help='Seed for selecting step target per episode (deterministic).')
        parser.add_argument('--obs_noise_std', type=float, default=0.0,
                            help='Gaussian observation noise std applied by ScenarioWrapper; 0 disables.')
        parser.add_argument('--obs_dropout_ratio', type=float, default=0.0,
                            help='Observation element dropout ratio applied by ScenarioWrapper; 0 disables.')
        parser.add_argument('--upstream_voltage_amp', type=float, default=0.0,
                            help='Sinusoidal ext_grid voltage amplitude in pu; 0 disables.')

        # [Fuzzy diagnostics / exploratory enhancement hooks]
        parser.add_argument('--fuzzy_feature_mode', type=str, default='off',
                            choices=['off', 'diagnostic', 'append'],
                            help="Fuzzy feature hook. 'off' preserves the baseline; 'diagnostic' records settings only; 'append' is reserved for small ablations.")
        parser.add_argument('--fuzzy_reward_mode', type=str, default='off',
                            choices=['off', 'diagnostic', 'shaping'],
                            help="Fuzzy reward hook. 'off' preserves the baseline; 'diagnostic' records settings only; 'shaping' is reserved for small ablations.")

        # [Context embedding]
        parser.add_argument('--no_context', action='store_true', default=False,
                            help="Disable global context embedding branch in the mixer.")

        args = parser.parse_args()
        self.sac_rf_profile = load_profile(args.sac_rf_profile, 'train_gnn')
        validate_profile_arguments(args, self.sac_rf_profile)
        seed_all(args.seed)
        self.seed = int(args.seed)
        self.action_protocol = str(args.action_protocol).lower()
        self.protocol_id = require_explicit_reactive_protocol_id(
            self.action_protocol,
            args.protocol_id,
            context="train_gnn",
        )
        self.protocol_hash = str(args.protocol_hash).strip()
        if self.protocol_id in CONSTANT_Q_PROTOCOL_IDS and not str(args.code_hash).strip():
            raise ValueError("--code_hash is required for constant-Q pilot protocols")
        self.profile_seed = int(args.seed if args.profile_seed is None else args.profile_seed)
        self.profile_scenario = str(args.profile_scenario).lower()
        self.profile_horizon = int(args.profile_horizon)
        self.profile_load_multiplier = float(
            profile_load_multiplier_for_case(
                args.case,
                protocol_id=self.protocol_id,
            )
            if args.profile_load_multiplier is None
            and self.action_protocol == REACTIVE_ACTION_PROTOCOL
            else 1.0
            if args.profile_load_multiplier is None
            else args.profile_load_multiplier
        )
        if self.action_protocol == REACTIVE_ACTION_PROTOCOL:
            expected_hash = protocol_sha256(protocol_id=self.protocol_id)
            self.protocol_hash = self.protocol_hash or expected_hash
            if self.protocol_hash != expected_hash:
                raise ValueError("protocol_hash does not match the frozen q1 protocol JSON")

        # Fuzzy hooks are intentionally inert in the paper-main path unless a
        # non-off mode is selected for a controlled ablation.
        self.fuzzy_feature_mode = str(args.fuzzy_feature_mode).lower()
        self.fuzzy_reward_mode = str(args.fuzzy_reward_mode).lower()
        self.use_fuzzy_features = self.fuzzy_feature_mode != 'off'
        self.use_fuzzy_reward = self.fuzzy_reward_mode != 'off'

        # Disturbance settings
        self.disturbance = str(args.disturbance).lower()
        self.reset_load_mode = str(args.reset_load_mode).lower()
        self.tidal_period = int(args.tidal_period)
        self.tidal_load_base = float(args.tidal_load_base)
        self.tidal_load_amp = float(args.tidal_load_amp)
        self.tidal_pv_base = float(args.tidal_pv_base)
        self.tidal_pv_amp = float(args.tidal_pv_amp)
        self.tidal_phase = float(args.tidal_phase)
        self.step_t = int(args.step_t)
        self.step_factor = float(args.step_factor)
        self.step_target = str(args.step_target)
        self.dist_seed = int(args.dist_seed)
        self.obs_noise_std = float(args.obs_noise_std)
        self.obs_dropout_ratio = float(args.obs_dropout_ratio)
        self.upstream_voltage_amp = float(args.upstream_voltage_amp)
        if self.action_protocol == REACTIVE_ACTION_PROTOCOL and (
            str(args.disturbance).lower() != 'none'
            or str(args.reset_load_mode).lower() != 'keep'
            or float(args.upstream_voltage_amp) > 0.0
        ):
            raise ValueError(
                "reactive_only_vvc physical disturbances must be selected with --profile_scenario; "
                "legacy disturbance/reset/upstream flags would double-apply the profile"
            )
        self.case_name = args.case
        self.auto_alpha = args.auto_alpha
        self.init_alpha = args.init_alpha
        self.entropy_ratio = args.entropy_ratio
        self.grad_clip = args.grad_clip

        # Mixer stabilization
        self.mixer_node_feat = bool(args.mixer_node_feat)
        self.edge_drop = float(args.edge_drop)
        self.mixer_gnn_lr_scale = float(args.mixer_gnn_lr_scale)
        self.mixer_gate_lr_scale = float(args.mixer_gate_lr_scale)
        self.mixer_weight_decay = float(args.mixer_weight_decay)
        self.mixer_use_base_topology = bool(getattr(args, 'mixer_use_base_topology', True))
        self.mixer_gate_init_bias = float(getattr(args, 'mixer_gate_init_bias', -5.0))
        self.mixer_gat_ramp_epochs = int(getattr(args, 'mixer_gat_ramp_epochs', 0))
        self.mixer_gate_reg = float(getattr(args, 'mixer_gate_reg', 0.0))
        self.mixer_disable_gat = bool(getattr(args, 'mixer_disable_gat', False))

        # --- 自动配置默认参数 (与 train_fmasac.py 对齐) ---
        base_alr = 3e-4
        base_clr = 3e-4

        if self.case_name == '33':
            self.num_agents = 2; self.env_module = 'env_33'
            default_ep = 400; default_bs = 256; default_hd = 256
            default_alr = 3e-4; default_clr = 3e-4
            self.steps_per_epoch = 96
            self.gamma = 0.95

        elif self.case_name == '69':
            self.num_agents = 4; self.env_module = 'env_69'
            default_ep = 800; default_bs = 128; default_hd = 512
            default_alr = base_alr; default_clr = base_clr
            self.steps_per_epoch = 96
            self.gamma = 0.9

        elif self.case_name == '141':
            self.num_agents = 4; self.env_module = 'env_141'
            default_ep = 500; default_bs = 64; default_hd = 256
            default_alr = base_alr; default_clr = base_clr
            self.steps_per_epoch = 96
            self.gamma = 0.9

        elif self.case_name == 'ober':
            self.num_agents = 4; self.env_module = 'env_oberrhein'
            default_ep = 1000; default_bs = 256; default_hd = 512
            default_alr = base_alr; default_clr = base_clr
            self.steps_per_epoch = 96
            self.gamma = 0.9

        self.epochs = args.epochs if args.epochs is not None else default_ep
        self.batch_size = args.batch_size if args.batch_size is not None else default_bs
        self.hidden_dim = args.hidden_dim if args.hidden_dim is not None else default_hd
        self.actor_lr = args.actor_lr if args.actor_lr is not None else default_alr
        self.critic_lr = args.critic_lr if args.critic_lr is not None else default_clr
        self.val_episodes = args.val_episodes
        self.contiguous_partition = (not args.no_contiguous_partition)
        self.partition_seed = args.partition_seed
        self.adj_mode = args.adj_mode

        self.topology_mode = args.topology_mode
        default_outage_k = 0
        if str(self.topology_mode).lower() in {'random_reset', 'island_reset'}:
            if self.case_name in {'33','69'}:
                default_outage_k = 3
            elif self.case_name in {'141','ober'}:
                default_outage_k = 4
        self.outage_k = int(args.outage_k) if args.outage_k is not None else default_outage_k
        self.outage_policy = str(args.outage_policy).lower()
        self.outage_radius = int(args.outage_radius)
        self.avoid_slack_hops = int(args.avoid_slack_hops)
        self.topology_seed = int(args.topology_seed)
        self.safety_mode = str(args.safety_mode).lower()
        self.shield_low_v = float(args.shield_low_v)
        self.shield_high_v = float(args.shield_high_v)
        self.shield_min_q_action = float(args.shield_min_q_action)
        self.shield_p_cap_ratio = float(args.shield_p_cap_ratio)

        self.use_context = (not args.no_context)

        # Bus-level encoder
        self.use_bus_gnn = (not args.no_bus_gnn)
        self.bus_gnn_embed_dim = int(args.bus_gnn_embed_dim)
        self.bus_gnn_hidden_dim = int(args.bus_gnn_hidden_dim)
        self.bus_gnn_layers = int(args.bus_gnn_layers)
        self.bus_gnn_dropout = float(args.bus_gnn_dropout)
        self.bus_gnn_weight_mode = str(args.bus_gnn_weight_mode)
        self.bus_gnn_lr_scale = float(args.bus_gnn_lr_scale)
        self.bus_gnn_scope = str(args.bus_gnn_scope).lower()
        self.bus_gnn_use_base_topology = bool(args.bus_gnn_use_base_topology)

        # Federated mixing
        self.fed_mode = str(args.fed_mode).lower()
        self.fed_round_every = int(args.fed_round_every)
        self.fed_alpha = float(args.fed_alpha)
        self.fed_personalized_topo_beta = float(args.fed_personalized_topo_beta)
        self.fed_similarity_temperature = float(args.fed_similarity_temperature)
        self.fed_self_weight_floor = float(args.fed_self_weight_floor)
        self.fed_mix_scope = str(args.fed_mix_scope).lower()
        self.fed_trace_path = str(args.fed_trace_path).strip()
        self.fed_use_base_topology = bool(args.fed_use_base_topology)
        self.dynamic_actor_method = str(args.dynamic_actor_method).strip()
        self.dynamic_actor_smoke_override = bool(
            args.dynamic_actor_smoke_override
        )
        self.dynamic_actor_e2_real_backprop = bool(
            args.dynamic_actor_e2_real_backprop
        )
        if self.dynamic_actor_method:
            if self.case_name != '69':
                raise ValueError("dynamic_actor_method is restricted to case69")
            if self.protocol_id != CASE69_DYNAMIC_ACTOR_V2_TOPOMATCH_PROTOCOL_ID:
                raise ValueError(
                    "dynamic_actor_method requires the frozen Dynamic Actor V2 protocol_id"
                )
            if self.fed_mode != 'none':
                raise ValueError(
                    "dynamic_actor_method cannot be combined with legacy fed_mode"
                )
            if self.bus_gnn_scope != 'global' or not self.use_bus_gnn:
                raise ValueError(
                    "dynamic_actor_method requires the existing global bus-GNN"
                )
            expected_round = 1 if self.dynamic_actor_smoke_override else 10
            if self.fed_round_every != expected_round:
                raise ValueError(
                    "dynamic actor fed_round_every must be 10, or 1 with the E2 smoke override"
                )
            locked_values = {
                "fed_alpha": (self.fed_alpha, 0.30),
                "fed_personalized_topo_beta": (
                    self.fed_personalized_topo_beta,
                    0.35,
                ),
                "fed_similarity_temperature": (
                    self.fed_similarity_temperature,
                    2.0,
                ),
                "fed_self_weight_floor": (
                    self.fed_self_weight_floor,
                    0.70,
                ),
            }
            for label, (observed, expected) in locked_values.items():
                if not np.isclose(
                    float(observed),
                    float(expected),
                    rtol=0.0,
                    atol=1e-12,
                ):
                    raise ValueError(
                        f"{label} must equal the frozen value {expected}"
                    )
            if self.dynamic_actor_e2_real_backprop:
                if not self.dynamic_actor_smoke_override:
                    raise ValueError(
                        "E2 real backprop requires dynamic_actor_smoke_override"
                    )
                if int(args.dynamic_actor_e2_steps_per_epoch) <= 0:
                    raise ValueError(
                        "E2 real backprop requires positive E2 steps per epoch"
                    )
            elif int(args.dynamic_actor_e2_steps_per_epoch) != 0:
                raise ValueError(
                    "dynamic_actor_e2_steps_per_epoch is E2-only"
                )
            self.fed_mix_scope = 'shared_actor_only'
        elif self.fed_mode == 'personalized_v2_debug':
            if self.protocol_id != CASE69_PERSONALIZED_V2_DEBUG_STAGE2_PROTOCOL_ID:
                raise ValueError(
                    "personalized_v2_debug requires the frozen Stage-2 protocol_id"
                )
            if not np.isfinite(self.fed_similarity_temperature) or self.fed_similarity_temperature <= 0:
                raise ValueError("fed_similarity_temperature must be finite and positive")
            if not np.isfinite(self.fed_self_weight_floor) or not 0.0 <= self.fed_self_weight_floor <= 1.0:
                raise ValueError("fed_self_weight_floor must be finite and within [0, 1]")
        elif self.fed_mix_scope != 'shared_actor_and_critic':
            raise ValueError(
                "shared_actor_only is restricted to personalized_v2_debug"
            )

        self.tau = 0.005

        self.buffer_size = 100000
        if self.dynamic_actor_e2_real_backprop:
            self.steps_per_epoch = int(args.dynamic_actor_e2_steps_per_epoch)
            self.start_steps = 0
            self.update_after = 0
            self.update_every = 1
            self.update_times = 1
        else:
            self.start_steps = 2000
            self.update_after = 2000
            self.update_every = 50
            self.update_times = 50

        self.log_dir = str(args.log_dir)
        self.save_dir = str(args.save_dir)
        self.exp_name = str(args.exp_name).strip()
        self.exp_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", self.exp_name).strip("._-") if self.exp_name else ''
        self.result_track = str(args.result_track)
        self.representation_graph_label = str(args.representation_graph_label)
        self.value_mixer_label = str(args.value_mixer_label)
        self.scenario_protocol = str(args.scenario_protocol)
        self.code_hash = str(args.code_hash)
        self.attempt_id = str(args.attempt_id).strip()
        self.val_interval = 5
        if self.dynamic_actor_e2_real_backprop:
            self.val_interval = 1

        self.device = resolve_torch_device(args.device, args.gpu)
        self.portable_device_runtime = bool(args.portable_device_runtime)
        validate_portable_scope(args)
        if self.dynamic_actor_method and self.device.type != 'cpu' and not self.portable_device_runtime:
            raise ValueError("dynamic_actor_method is restricted to local CPU")
        r2_config = development_r2_config(self.sac_rf_profile) if self.sac_rf_profile else validate_r2_runtime_config(
            arm=args.safe_rl_episode_r2_arm,
            phase=args.safe_rl_episode_r2_phase,
            protocol_id=args.safe_rl_episode_r2_protocol_id,
            protocol_sha256=args.safe_rl_episode_r2_protocol_hash,
            authorization_path=args.safe_rl_episode_r2_authorization_path,
            source_sha256=args.code_hash,
            budget_name=args.safe_rl_episode_r2_budget_name,
            budget_value=args.safe_rl_episode_r2_budget_value,
            fixed_penalty_eta=args.safe_rl_episode_r2_fixed_penalty_eta,
        )
        self.safe_rl_r2_enabled = bool(r2_config['enabled'])
        self.safe_rl_r2 = r2_config
        self.safe_rl_r2_trace_path = (
            str(Path(self.sac_rf_profile['output_root']) / 'full_runtime.jsonl')
            if self.sac_rf_profile and self.safe_rl_r2_enabled
            else str(args.safe_rl_episode_r2_trace_path)
        )
        if self.safe_rl_r2_enabled and not self.safe_rl_r2_trace_path:
            raise ValueError("R2 runtime requires a write-once trace path")
        formal_config = validate_formal_runtime_config(
            protocol_id=args.safe_rl_formal_protocol_id,
            protocol_hash=args.safe_rl_formal_protocol_hash,
            output_root=args.safe_rl_formal_output_root,
            cell_id=args.safe_rl_formal_cell_id,
            authorization_path=args.safe_rl_formal_authorization_path,
            source_sha256=args.code_hash,
            seed=self.seed,
            evaluation_seed=args.safe_rl_formal_evaluation_seed,
            formal_d=args.formal_constraint_budget,
            n_step_horizon=args.safe_rl_formal_n_step_horizon,
            cost_value_architecture=args.cost_value_architecture,
            case_name=self.case_name,
            topology_mode=self.topology_mode,
            device=str(self.device),
            epochs=self.epochs,
            steps_per_epoch=self.steps_per_epoch,
            profile_horizon=self.profile_horizon,
            batch_size=self.batch_size,
            hidden_dim=self.hidden_dim,
            fed_round_every=self.fed_round_every,
            val_episodes=args.val_episodes,
            action_protocol=self.action_protocol,
            safety_mode=self.safety_mode,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            gamma=self.gamma,
            tau=self.tau,
            fed_alpha=self.fed_alpha,
            topology_beta=self.fed_personalized_topo_beta,
            similarity_temperature=self.fed_similarity_temperature,
            self_weight_floor=self.fed_self_weight_floor,
        )
        self.safe_rl_formal_enabled = bool(formal_config['enabled'])
        self.safe_rl_formal = formal_config
        if self.safe_rl_formal_enabled and self.safe_rl_r2_enabled:
            raise ValueError("R2 and legacy Formal R1 runtimes are mutually exclusive")
        self.formal_evaluation_seed = int(
            formal_config.get('evaluation_seed', self.seed + 10000)
        )
        if self.safe_rl_formal_enabled:
            safe_config = formal_safe_mode_config(formal_config)
            if args.development_constraint_budget is not None:
                raise ValueError("formal runtime forbids development_constraint_budget")
            if bool(args.safe_rl_enabled) != bool(safe_config['safe_rl_enabled']):
                raise ValueError("formal safe_rl_enabled flag mismatch")
            if str(args.safe_rl_stage) != str(safe_config['safe_rl_stage']):
                raise ValueError("formal safe_rl_stage mismatch")
            self.val_interval = self.epochs
        elif self.safe_rl_r2_enabled:
            safe_config = r2_config
            if bool(args.safe_rl_enabled) != bool(safe_config['safe_rl_enabled']):
                raise ValueError("R2 safe_rl_enabled flag mismatch")
            if str(args.safe_rl_stage) != str(safe_config['safe_rl_stage']):
                raise ValueError("R2 safe_rl_stage mismatch")
            self.val_interval = self.epochs
        else:
            safe_config = validate_safe_rl_mode_config(
                enabled=bool(args.safe_rl_enabled),
                stage=str(args.safe_rl_stage),
                protocol_id=str(args.safe_rl_protocol_id),
                protocol_hash=str(args.safe_rl_protocol_hash),
                case_name=self.case_name,
                topology_mode=self.topology_mode,
                action_protocol=self.action_protocol,
                safety_mode=self.safety_mode,
                device=self.device,
                development_constraint_budget=args.development_constraint_budget,
                portable_device_runtime=self.portable_device_runtime,
            )
        self.safe_rl_enabled = bool(safe_config['safe_rl_enabled'])
        self.safe_rl_stage = str(safe_config['safe_rl_stage'])
        self.safe_rl_protocol_id = str(safe_config['safe_rl_protocol_id'])
        self.safe_rl_protocol_hash = str(safe_config['safe_rl_protocol_hash'])
        self.safe_rl_schema_version = int(
            safe_config.get('safe_rl_schema_version', 0)
        )
        self.safe_rl_method_identity = str(
            safe_config.get('method_identity', '')
        )
        self.development_constraint_budget = safe_config.get(
            'development_constraint_budget'
        )
        self.constraint_budget_status = str(
            safe_config.get('constraint_budget_status', '')
        )
        self.lambda_lr = safe_config.get('lambda_lr')
        self.initial_lambda = safe_config.get('initial_lambda')
        self.lagrangian_constrained = (
            self.safe_rl_stage == LAGRANGIAN_CONSTRAINED_STAGE
        )
        self.r2_fixed_penalty = bool(
            self.safe_rl_r2_enabled
            and r2_config.get('policy_coupling') == 'fixed_penalty'
        )
        self.r2_local_cost_only = bool(
            self.safe_rl_r2_enabled and r2_config.get('local_cost_only', False)
        )
        self.r2_actor_safety_enabled = bool(
            self.lagrangian_constrained or self.r2_fixed_penalty
        )
        if self.safe_rl_enabled and (
            not self.use_bus_gnn or self.bus_gnn_scope != 'global'
        ):
            raise ValueError(
                "Safe cost-value modes require the existing global Bus-GCN"
            )
        engineering_config = validate_goal04a_runtime_config(
            protocol_id=args.safe_rl_goal04a_protocol_id,
            protocol_hash=args.safe_rl_goal04a_protocol_hash,
            trace_path=args.safe_rl_engineering_trace_path,
            calibration_path=args.safe_rl_engineering_calibration_path,
            checkpoint_mode=args.safe_rl_checkpoint_mode,
            checkpoint_path=args.safe_rl_checkpoint_path,
            case_name=self.case_name,
            topology_mode=self.topology_mode,
            action_protocol=self.action_protocol,
            safety_mode=self.safety_mode,
            device=self.device,
            seed=self.seed,
            epochs=self.epochs,
            steps_per_epoch=self.steps_per_epoch,
            batch_size=self.batch_size,
            hidden_dim=self.hidden_dim,
            dynamic_actor_method=self.dynamic_actor_method,
            dynamic_actor_e2_real_backprop=self.dynamic_actor_e2_real_backprop,
            dynamic_actor_smoke_override=self.dynamic_actor_smoke_override,
            safe_rl_stage=self.safe_rl_stage,
            development_constraint_budget=self.development_constraint_budget,
        )
        self.safe_rl_goal04a_enabled = bool(engineering_config['enabled'])
        self.safe_rl_goal04a = engineering_config
        goal04b_config = validate_goal04b_runtime_config(
            protocol_id=args.safe_rl_goal04b_protocol_id,
            protocol_hash=args.safe_rl_goal04b_protocol_hash,
            output_root=args.safe_rl_goal04b_output_root,
            case_name=self.case_name,
            topology_mode=self.topology_mode,
            device=self.device,
            safe_rl_stage=self.safe_rl_stage,
            seed=self.seed,
            calibration_seed=args.safe_rl_goal04b_calibration_seed,
            epochs=self.epochs,
            steps_per_epoch=self.steps_per_epoch,
            batch_size=self.batch_size,
            hidden_dim=self.hidden_dim,
            action_protocol=self.action_protocol,
            safety_mode=self.safety_mode,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            gamma=self.gamma,
            tau=self.tau,
            dynamic_actor_method=self.dynamic_actor_method,
            dynamic_actor_e2_real_backprop=self.dynamic_actor_e2_real_backprop,
            dynamic_actor_smoke_override=self.dynamic_actor_smoke_override,
            fed_round_every=self.fed_round_every,
            fed_alpha=self.fed_alpha,
            topology_beta=self.fed_personalized_topo_beta,
            similarity_temperature=self.fed_similarity_temperature,
            self_weight_floor=self.fed_self_weight_floor,
        )
        self.safe_rl_goal04b_enabled = bool(goal04b_config['enabled'])
        self.safe_rl_goal04b = goal04b_config
        goal04c_config = validate_goal04c_runtime_config(
            protocol_id=args.safe_rl_goal04c_protocol_id,
            protocol_hash=args.safe_rl_goal04c_protocol_hash,
            output_root=args.safe_rl_goal04c_output_root,
            cost_value_architecture=args.cost_value_architecture,
            case_name=self.case_name,
            topology_mode=self.topology_mode,
            device=self.device,
            safe_rl_stage=self.safe_rl_stage,
            seed=self.seed,
            calibration_seed=args.safe_rl_goal04c_calibration_seed,
            epochs=self.epochs,
            steps_per_epoch=self.steps_per_epoch,
            batch_size=self.batch_size,
            hidden_dim=self.hidden_dim,
            action_protocol=self.action_protocol,
            safety_mode=self.safety_mode,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            gamma=self.gamma,
            tau=self.tau,
            development_constraint_budget=self.development_constraint_budget,
        )
        self.safe_rl_goal04c_enabled = bool(goal04c_config['enabled'])
        self.safe_rl_goal04c = goal04c_config
        goal04e_config = validate_goal04e_runtime_config(
            protocol_id=args.safe_rl_goal04e_protocol_id,
            protocol_hash=args.safe_rl_goal04e_protocol_hash,
            output_root=args.safe_rl_goal04e_output_root,
            cell_id=args.safe_rl_goal04e_cell_id,
            cost_value_architecture=args.cost_value_architecture,
            case_name=self.case_name,
            topology_mode=self.topology_mode,
            device=self.device,
            safe_rl_stage=self.safe_rl_stage,
            seed=self.seed,
            calibration_seed=args.safe_rl_goal04e_calibration_seed,
            epochs=self.epochs,
            steps_per_epoch=self.steps_per_epoch,
            profile_horizon=self.profile_horizon,
            batch_size=self.batch_size,
            hidden_dim=self.hidden_dim,
            action_protocol=self.action_protocol,
            safety_mode=self.safety_mode,
            actor_lr=self.actor_lr,
            critic_lr=self.critic_lr,
            gamma=self.gamma,
            tau=self.tau,
            development_constraint_budget=self.development_constraint_budget,
        )
        self.safe_rl_goal04e_enabled = bool(goal04e_config['enabled'])
        self.safe_rl_goal04e = goal04e_config
        active_diagnostics = sum((
            self.safe_rl_goal04b_enabled,
            self.safe_rl_goal04c_enabled,
            self.safe_rl_goal04e_enabled,
        ))
        if active_diagnostics > 1:
            raise ValueError("Goal04B/04C/04E runtime contracts are exclusive")
        if self.safe_rl_formal_enabled and active_diagnostics:
            raise ValueError("formal runtime is exclusive with Goal04 diagnostics")
        self.reward_config = RewardConfig(
            mode=str(args.reward_dev_mode),
            gamma=float(self.gamma),
            beta_f=args.reward_beta_f,
            beta_phi=args.reward_beta_phi,
            s_phi=args.reward_s_phi,
            calibration_sha256=str(args.reward_calibration_sha256).strip(),
            manifest_sha256=str(args.reward_manifest_sha256).strip(),
        ).validated()
        self.reward_dev_enabled = self.reward_config.mode != 'off'
        self.reward_cell_id = str(args.reward_cell_id).strip()
        self.reward_transition_trace = str(args.reward_transition_trace).strip()
        self.reward_update_trace = str(args.reward_update_trace).strip()
        self.reward_final_checkpoint = str(args.reward_final_checkpoint).strip()
        if self.reward_dev_enabled:
            expected_gamma = 0.95 if self.case_name == '33' else 0.9
            locked = {
                'case': self.case_name in {'33', '69', '141'},
                'epochs': int(self.epochs) == 100,
                'steps_per_epoch': int(self.steps_per_epoch) == 96,
                'explicit_steps_per_epoch': args.reward_steps_per_epoch == 96,
                'profile_horizon': int(self.profile_horizon) == 96,
                'gamma': bool(np.isclose(self.gamma, expected_gamma, rtol=0.0, atol=0.0)),
                'warmup': int(self.start_steps) == 2000,
                'update_after': int(self.update_after) == 2000,
                'update_every': int(self.update_every) == 50,
                'update_times': int(self.update_times) == 50,
                'action_protocol': self.action_protocol == REACTIVE_ACTION_PROTOCOL,
                'topology_mode': self.topology_mode == 'static',
                'topology_seed': int(self.topology_seed) == int(self.seed),
                'profile_seed': int(self.profile_seed) == int(self.seed),
                'dist_seed': int(self.dist_seed) == int(self.seed),
                'contiguous_partition': bool(self.contiguous_partition),
                'partition_seed': int(self.partition_seed) == 0,
                'profile_scenario': self.profile_scenario == 'nominal',
                'scenario_protocol': self.scenario_protocol == 'seeded_daily_v1',
                'safety_mode': self.safety_mode == 'metrics',
                'safe_rl_disabled': not self.safe_rl_enabled,
                'safe_rl_stage': self.safe_rl_stage == SAFE_RL_STAGE_BASELINE,
                'formal_disabled': not self.safe_rl_formal_enabled,
                'r2_disabled': not self.safe_rl_r2_enabled,
                'diagnostics_disabled': active_diagnostics == 0,
                'carrier_bus_gnn_off': not self.use_bus_gnn,
                'carrier_gat_off': bool(self.mixer_disable_gat),
                'carrier_mixer_node_feat_off': not bool(self.mixer_node_feat),
                'carrier_federation_off': self.fed_mode == 'none',
            }
            failed = [key for key, ok in locked.items() if not ok]
            if failed:
                raise ValueError(f"Reward development carrier contract mismatch: {failed}")
            required_text = {
                'reward_cell_id': self.reward_cell_id,
                'reward_manifest_sha256': self.reward_config.manifest_sha256,
                'reward_transition_trace': self.reward_transition_trace,
                'reward_update_trace': self.reward_update_trace,
                'reward_final_checkpoint': self.reward_final_checkpoint,
            }
            missing = [key for key, value in required_text.items() if not value]
            if missing:
                raise ValueError(f"Reward development identity/output fields missing: {missing}")
            if len(self.reward_config.manifest_sha256) != 64:
                raise ValueError("Reward development requires a 64-character manifest SHA256")
        self.cost_value_architecture = str(args.cost_value_architecture)
        if (
            self.cost_value_architecture == R1_COST_VALUE_ARCHITECTURE
            and not (
                self.safe_rl_goal04c_enabled
                or self.safe_rl_goal04e_enabled
                or self.safe_rl_formal_enabled
                or self.safe_rl_r2_enabled
            )
        ):
            raise ValueError("R1 Cost architecture requires Goal04C, Goal04E, or formal runtime")
        cost_value_config = (
            formal_config if self.safe_rl_formal_enabled
            else r2_config if self.safe_rl_r2_enabled
            else goal04e_config
        )
        self.cost_time_context_enabled = bool(
            cost_value_config.get('time_context_enabled', False)
        )
        self.cost_time_context_definition = str(
            cost_value_config.get('time_context_definition', 'NONE')
        )
        self.cost_target_type = str(
            cost_value_config.get('cost_target_type', '1STEP_TD')
        )
        self.cost_n_step_horizon = int(
            cost_value_config.get('n_step_horizon', 1)
        )
        self.cost_data_control_horizon = int(
            cost_value_config.get('cost_data_control_horizon', 1)
        )
        self.safe_rl_cost_temporal_enabled = bool(
            self.safe_rl_goal04e_enabled
            or (self.safe_rl_formal_enabled and self.safe_rl_enabled)
            or (self.safe_rl_r2_enabled and self.safe_rl_enabled)
        )
        self.safe_rl_dual_sampling_semantics = str(
            args.safe_rl_dual_sampling_semantics
        )
        self.safe_rl_constraint_semantics_id = str(
            args.safe_rl_constraint_semantics_id
        )
        if (
            self.safe_rl_dual_sampling_semantics
            == DUAL_SAMPLING_COMPLETE_EPISODE_START
        ):
            if not self.lagrangian_constrained:
                raise ValueError(
                    'episode-start dual sampling requires lagrangian_constrained'
                )
            if not self.safe_rl_cost_temporal_enabled:
                raise ValueError(
                    'episode-start dual sampling requires Cost temporal replay'
                )
            if self.safe_rl_constraint_semantics_id != CONSTRAINT_SEMANTICS_ID:
                raise ValueError('episode-start constraint semantics ID mismatch')
            if not self.safe_rl_r2_enabled:
                raise ValueError('episode-start R2 runtime identity is absent')
        elif self.safe_rl_constraint_semantics_id:
            raise ValueError(
                'constraint semantics ID requires episode-start dual sampling'
            )
        self.safe_rl_cost_diagnostic_enabled = bool(
            self.safe_rl_goal04b_enabled
            or goal04c_config.get('diagnostic_enabled', False)
            or goal04e_config.get('diagnostic_enabled', False)
        )
        self.safe_rl_cost_diagnostic = (
            goal04b_config if self.safe_rl_goal04b_enabled
            else goal04c_config if self.safe_rl_goal04c_enabled
            else goal04e_config
        )
        validate_effective_options(self, self.sac_rf_profile)

def validate(env, actors, bus_encoders, opts, step, tb_logger):
    """Deterministic evaluation.
    NOTE: LocalActor.forward() returns (mean, log_std). We must tanh(mean) to get a valid action.
    """
    avg_ret = 0.0
    for _ in range(opts.val_episodes):
        obs_list = env.reset()
        refresh_bus_encoders(env, bus_encoders)
        ep_ret = 0

        for _ in range(opts.steps_per_epoch):
            actions = []
            with torch.no_grad():
                obs_tensors = [torch.FloatTensor(obs_list[i]).unsqueeze(0).to(opts.device) for i in range(opts.num_agents)]
                z_list = compute_bus_embeddings(bus_encoders, obs_tensors, detach=True) if (opts.use_bus_gnn and bus_encoders is not None) else None
                for i in range(opts.num_agents):
                    o_raw = obs_tensors[i]
                    if z_list is not None:
                        o = torch.cat([o_raw, z_list[i]], dim=1)
                    else:
                        o = o_raw
                    mean, _ = actors[i].forward(o)
                    a = torch.tanh(mean)  # deterministic action in [-1, 1]
                    actions.append(a.cpu().numpy()[0])

            next_obs, rewards, done, _ = env.step(actions)
            obs_list = next_obs
            ep_ret += sum(rewards)
            if done:
                break

        avg_ret += ep_ret

    avg_ret /= opts.val_episodes

    if tb_logger:
        tb_logger.add_scalar('validate/return', avg_ret, step)
        tb_logger.flush()
    return avg_ret

def main():
    opts = Opts()
    r3_config = apply_round3_options(opts)
    r4_reward_mode = reward_critic_mode(getattr(opts, 'r4_reward_critic_mode', 'single'))
    r4_twin_enabled = r4_reward_mode == 'twin'
    opts.r4_reward_critic_mode = r4_reward_mode
    if r4_twin_enabled and (
        r3_config['federation_mode'] != 'none' or opts.fed_mode != 'none'
    ):
        raise ValueError('Round-4 Twin-Q screening requires federation off')
    if (r4_twin_enabled and opts.safe_rl_goal04a_enabled
            and opts.safe_rl_goal04a['checkpoint_mode'] != 'fresh'):
        raise ValueError('Twin-Q cannot resume a partial Goal04A state; use the R4 complete-state runner')
    r3_per_region_entropy = r3_config['entropy_mode'] == 'per_region'
    
    try:
        dist_net_module = importlib.import_module(opts.env_module)
        DistNetEnv = dist_net_module.DistNetEnv
    except ImportError as e:
        print(f"Error loading {opts.env_module}: {e}")
        return
    if opts.dynamic_actor_method:
        opts.dynamic_actor_runtime_origin = (
            dynamic_actor_runtime_origin_evidence(dist_net_module)
        )

    run_id = time.strftime("%Y%m%d-%H%M%S")
    if opts.exp_tag:
        log_name = f"GNN-FMASAC_{opts.exp_tag}_{run_id}"
    else:
        log_name = f"GNN-FMASAC_{opts.case_name}_{run_id}"
    log_path = os.path.join(opts.log_dir, log_name)
    tb_logger = SummaryWriter(log_path)
    r4_reward_diagnostic_path = Path(getattr(
        opts, 'r4_reward_critic_diagnostics_path',
        os.path.join(log_path, 'r4_reward_critic_diagnostics.jsonl'),
    ))
    actor_gradient_trace_path = getattr(opts, 'retune_gradient_trace_path', None) or os.path.join(
        log_path, 'actor_gradient_diagnostics.jsonl'
    )
    
    print("=" * 60)
    print(f"🚀 Start Training GNN-FMASAC: {opts.case_name}")
    print(f"   Architecture: Graph Convolutional Mixer (Topology Aware)")
    print(f"   Batch={opts.batch_size}, ActorLR={opts.actor_lr}, CriticLR={opts.critic_lr}, Gamma={opts.gamma}")
    print(f"   Seed={opts.seed}, PartitionSeed={opts.partition_seed}, TopologySeed={opts.topology_seed}, DistSeed={opts.dist_seed}")
    print("=" * 60)
    
    env_kwargs = dict(
        num_agents=opts.num_agents,
        topology_mode=opts.topology_mode,
        outage_k=opts.outage_k,
        outage_policy=opts.outage_policy,
        outage_radius=opts.outage_radius,
        avoid_slack_hops=opts.avoid_slack_hops,
        topology_seed=opts.topology_seed,
        safety_mode=opts.safety_mode,
        safe_rl_enabled=opts.safe_rl_enabled,
        safe_rl_stage=opts.safe_rl_stage,
        shield_low_v=opts.shield_low_v,
        shield_high_v=opts.shield_high_v,
        shield_min_q_action=opts.shield_min_q_action,
        shield_p_cap_ratio=opts.shield_p_cap_ratio,
        action_protocol=opts.action_protocol,
        protocol_id=opts.protocol_id,
        protocol_hash=opts.protocol_hash,
        profile_seed=opts.profile_seed,
        profile_scenario=opts.profile_scenario,
        profile_horizon=opts.profile_horizon,
        profile_load_multiplier=opts.profile_load_multiplier,
    )
    try:
        env = DistNetEnv(**env_kwargs, contiguous_partition=opts.contiguous_partition, partition_seed=opts.partition_seed)
    except TypeError:
        env = DistNetEnv(**env_kwargs)
    val_env_kwargs = dict(
        num_agents=opts.num_agents,
        topology_mode=opts.topology_mode,
        outage_k=opts.outage_k,
        outage_policy=opts.outage_policy,
        outage_radius=opts.outage_radius,
        avoid_slack_hops=opts.avoid_slack_hops,
        topology_seed=(
            opts.formal_evaluation_seed
            if opts.safe_rl_formal_enabled else opts.topology_seed
        ),
        safety_mode=opts.safety_mode,
        safe_rl_enabled=opts.safe_rl_enabled,
        safe_rl_stage=opts.safe_rl_stage,
        shield_low_v=opts.shield_low_v,
        shield_high_v=opts.shield_high_v,
        shield_min_q_action=opts.shield_min_q_action,
        shield_p_cap_ratio=opts.shield_p_cap_ratio,
        action_protocol=opts.action_protocol,
        protocol_id=opts.protocol_id,
        protocol_hash=opts.protocol_hash,
        profile_seed=(
            opts.formal_evaluation_seed
            if opts.safe_rl_formal_enabled else opts.profile_seed
        ),
        profile_scenario=opts.profile_scenario,
        profile_horizon=opts.profile_horizon,
        profile_load_multiplier=opts.profile_load_multiplier,
    )
    try:
        val_env = DistNetEnv(**val_env_kwargs, contiguous_partition=opts.contiguous_partition, partition_seed=opts.partition_seed)
    except TypeError:
        val_env = DistNetEnv(**val_env_kwargs)
    
    if getattr(opts, 'mixer_disable_gat', False):
        print("[GNN] GraphMixer GAT disabled; using topology-independent identity adjacency.")
        adj_matrix = torch.eye(opts.num_agents, device=opts.device, dtype=torch.float32)
    else:
        print("[GNN] Building agent adjacency for GraphMixer...")
        be0 = _base_env(env)
        if getattr(opts, 'mixer_use_base_topology', True) and hasattr(be0, 'net_orig'):
            net_for_adj0 = be0.net_orig
        else:
            net_for_adj0 = be0.net
        adj_matrix = get_agent_adjacency(net_for_adj0, be0.areas, device=opts.device, mode=opts.adj_mode)
    

    # --- Disturbance wrapper (A/B/C scenarios) ---
    scenario_enabled = (
        getattr(opts, 'disturbance', 'none') != 'none'
        or str(getattr(opts, 'reset_load_mode', 'keep')).lower() != 'keep'
        or float(getattr(opts, 'obs_noise_std', 0.0)) > 0.0
        or float(getattr(opts, 'obs_dropout_ratio', 0.0)) > 0.0
        or float(getattr(opts, 'upstream_voltage_amp', 0.0)) > 0.0
    )
    if scenario_enabled:
        from scenario_env import DisturbanceConfig, ScenarioWrapper
        cfg = DisturbanceConfig(
            mode=opts.disturbance,
            tidal_period=getattr(opts, 'tidal_period', 96),
            tidal_load_base=getattr(opts, 'tidal_load_base', 1.0),
            tidal_load_amp=getattr(opts, 'tidal_load_amp', 0.2),
            tidal_pv_base=getattr(opts, 'tidal_pv_base', 1.0),
            tidal_pv_amp=getattr(opts, 'tidal_pv_amp', 0.5),
            tidal_phase=getattr(opts, 'tidal_phase', 0.0),
            step_t=getattr(opts, 'step_t', 24),
            step_factor=getattr(opts, 'step_factor', 1.2),
            step_target=getattr(opts, 'step_target', 'random_agent'),
            dist_seed=getattr(opts, 'dist_seed', 0),
            reset_load_mode=getattr(opts, 'reset_load_mode', 'keep'),
            obs_noise_std=getattr(opts, 'obs_noise_std', 0.0),
            obs_dropout_ratio=getattr(opts, 'obs_dropout_ratio', 0.0),
            upstream_voltage_amp=getattr(opts, 'upstream_voltage_amp', 0.0),
            recompute_on_reset=True,
        )
        env = ScenarioWrapper(env, cfg)
        val_env = ScenarioWrapper(val_env, cfg)

    seed_env_spaces(env, opts.seed)
    seed_env_spaces(val_env, opts.formal_evaluation_seed)

    observation_env = _base_env(env)
    bus_counts = getattr(observation_env, 'observation_bus_counts', None)
    opts.retune_bus_counts = (
        tuple(int(value) for value in bus_counts) if bus_counts is not None
        else tuple(len(area) for area in observation_env.areas)
    )
    opts.retune_observation_tail_dims = getattr(observation_env, 'observation_tail_dims', None)
    opts.retune_v_min = float(getattr(observation_env, 'v_min', 0.95))
    opts.retune_v_max = float(getattr(observation_env, 'v_max', 1.05))
    obs_dims = [space.shape[0] for space in env.observation_space]
    act_dims = [space.shape[0] for space in env.action_space]

        # =============== Structure-1: bus-level GNN encoder ===============
    # Scheme-B (recommended): one shared encoder on the *full* bus graph + per-agent readout.
    if opts.use_bus_gnn:
        if getattr(opts, 'bus_gnn_scope', 'global') == 'global':
            bus_encoders = build_global_bus_encoder(
                env,
                device=opts.device,
                embed_dim=opts.bus_gnn_embed_dim,
                hidden_dim=opts.bus_gnn_hidden_dim,
                num_layers=opts.bus_gnn_layers,
                dropout=opts.bus_gnn_dropout,
                weight_mode=getattr(opts, 'bus_gnn_weight_mode', 'inv_z'),
                use_base_topology=getattr(opts, 'bus_gnn_use_base_topology', True),
            )
            target_bus_encoders = build_global_bus_encoder(
                env,
                device=opts.device,
                embed_dim=opts.bus_gnn_embed_dim,
                hidden_dim=opts.bus_gnn_hidden_dim,
                num_layers=opts.bus_gnn_layers,
                dropout=opts.bus_gnn_dropout,
                weight_mode=getattr(opts, 'bus_gnn_weight_mode', 'inv_z'),
                use_base_topology=getattr(opts, 'bus_gnn_use_base_topology', True),
            )
            target_bus_encoders.load_state_dict(bus_encoders.state_dict(), strict=False)
        else:
            # Legacy: per-area encoders (each agent only sees its local subgraph)
            be_bus = _base_env(env)
            use_base_bus_topology = bool(getattr(opts, 'bus_gnn_use_base_topology', True))
            net_for_local_bus = getattr(be_bus, 'net_orig', be_bus.net) if use_base_bus_topology else be_bus.net
            bus_encoders = build_bus_encoders(
                net_for_local_bus,
                be_bus.areas,
                device=opts.device,
                embed_dim=opts.bus_gnn_embed_dim,
                hidden_dim=opts.bus_gnn_hidden_dim,
                num_layers=opts.bus_gnn_layers,
                dropout=opts.bus_gnn_dropout,
                weight_mode=getattr(opts, 'bus_gnn_weight_mode', 'inv_z'),
                use_base_topology=use_base_bus_topology,
                observation_tail_dims=opts.retune_observation_tail_dims,
            )
            target_bus_encoders = build_bus_encoders(
                net_for_local_bus,
                be_bus.areas,
                device=opts.device,
                embed_dim=opts.bus_gnn_embed_dim,
                hidden_dim=opts.bus_gnn_hidden_dim,
                num_layers=opts.bus_gnn_layers,
                dropout=opts.bus_gnn_dropout,
                weight_mode=getattr(opts, 'bus_gnn_weight_mode', 'inv_z'),
                use_base_topology=use_base_bus_topology,
                observation_tail_dims=opts.retune_observation_tail_dims,
            )
            for te, e in zip(target_bus_encoders, bus_encoders):
                te.load_state_dict(e.state_dict(), strict=False)

        obs_dims_aug = [int(d) + int(opts.bus_gnn_embed_dim) for d in obs_dims]
    else:
        bus_encoders = None
        target_bus_encoders = None
        obs_dims_aug = [int(d) for d in obs_dims]

    actors = [LocalActor(o, a, hidden_dim=opts.hidden_dim).to(opts.device) for o, a in zip(obs_dims_aug, act_dims)]
    critics = [LocalCritic(o, a, hidden_dim=opts.hidden_dim).to(opts.device) for o, a in zip(obs_dims_aug, act_dims)]
    target_critics = [LocalCritic(o, a, hidden_dim=opts.hidden_dim).to(opts.device) for o, a in zip(obs_dims_aug, act_dims)]
    reward_controller = RewardController(opts.reward_config)
    reward_transition_writer = None
    reward_update_writer = None
    initial_actor_sha256 = modules_state_sha256(actors) if opts.reward_dev_enabled else ''
    if opts.reward_dev_enabled:
        reward_transition_writer = GzipJsonlWriter(opts.reward_transition_trace)
        reward_update_writer = GzipJsonlWriter(opts.reward_update_trace)
        atexit.register(reward_transition_writer.close)
        atexit.register(reward_update_writer.close)
    
    # 使用 GraphMixer
    # GAT branch scale scheduling: start from near-MLP and ramp up for stability
    if getattr(opts, 'mixer_disable_gat', False):
        init_gat_scale = 0.0
    else:
        init_gat_scale = 0.0 if int(getattr(opts, 'mixer_gat_ramp_epochs', 0)) > 0 else 1.0

    mixer_dim = 64 if opts.hidden_dim < 256 else 128
    ctx_dim = 4 if opts.use_context else 0
    configure_graph(opts, _base_env(env))
    node_feat_dim = opts.r3_node_feat_dim
    mixer = GraphMixer(
        opts.num_agents,
        adj_matrix,
        hidden_dim=mixer_dim,
        id_dim=8,
        node_feat_dim=node_feat_dim,
        graph_mode=r3_config['graph_mode'],
        boundary_schema=getattr(opts, 'r3_boundary_schema', None),
        dropout=0.0,
        ctx_dim=ctx_dim,
        edge_drop=getattr(opts, 'edge_drop', 0.0),
        gate_init_bias=float(getattr(opts, 'mixer_gate_init_bias', -5.0)),
        gat_scale_init=float(init_gat_scale),
        gat_enabled=not bool(getattr(opts, 'mixer_disable_gat', False)),
    ).to(opts.device)
    target_mixer = GraphMixer(
        opts.num_agents,
        adj_matrix,
        hidden_dim=mixer_dim,
        id_dim=8,
        node_feat_dim=node_feat_dim,
        graph_mode=r3_config['graph_mode'],
        boundary_schema=getattr(opts, 'r3_boundary_schema', None),
        dropout=0.0,
        ctx_dim=ctx_dim,
        edge_drop=getattr(opts, 'edge_drop', 0.0),
        gate_init_bias=float(getattr(opts, 'mixer_gate_init_bias', -5.0)),
        gat_scale_init=float(init_gat_scale),
        gat_enabled=not bool(getattr(opts, 'mixer_disable_gat', False)),
    ).to(opts.device)

    # Branch 1 retains the exact Round-3 constructor order.  Branch 2 owns
    # independent local CI/EI networks and an entire independent Mixer.
    critics2, target_critics2, mixer2, target_mixer2 = [], [], None, None
    if r4_twin_enabled:
        with independent_critic_rng(secondary_critic_seed(opts.seed), opts.device):
            critics2 = [LocalCritic(o, a, hidden_dim=opts.hidden_dim).to(opts.device)
                        for o, a in zip(obs_dims_aug, act_dims)]
            target_critics2 = [LocalCritic(o, a, hidden_dim=opts.hidden_dim).to(opts.device)
                               for o, a in zip(obs_dims_aug, act_dims)]
            mixer2 = GraphMixer(
                opts.num_agents,
                adj_matrix,
                hidden_dim=mixer_dim,
                id_dim=8,
                node_feat_dim=node_feat_dim,
                graph_mode=r3_config['graph_mode'],
                boundary_schema=getattr(opts, 'r3_boundary_schema', None),
                dropout=0.0,
                ctx_dim=ctx_dim,
                edge_drop=getattr(opts, 'edge_drop', 0.0),
                gate_init_bias=float(getattr(opts, 'mixer_gate_init_bias', -5.0)),
                gat_scale_init=float(init_gat_scale),
                gat_enabled=not bool(getattr(opts, 'mixer_disable_gat', False)),
            ).to(opts.device)
            target_mixer2 = GraphMixer(
                opts.num_agents,
                adj_matrix,
                hidden_dim=mixer_dim,
                id_dim=8,
                node_feat_dim=node_feat_dim,
                graph_mode=r3_config['graph_mode'],
                boundary_schema=getattr(opts, 'r3_boundary_schema', None),
                dropout=0.0,
                ctx_dim=ctx_dim,
                edge_drop=getattr(opts, 'edge_drop', 0.0),
                gate_init_bias=float(getattr(opts, 'mixer_gate_init_bias', -5.0)),
                gat_scale_init=float(init_gat_scale),
                gat_enabled=not bool(getattr(opts, 'mixer_disable_gat', False)),
            ).to(opts.device)

    r4_initial_identity = {
        'reward_critic_mode': r4_reward_mode,
        'reward_critic_heads': 2 if r4_twin_enabled else 1,
        'secondary_critic_seed': secondary_critic_seed(opts.seed) if r4_twin_enabled else None,
        'initial_actor_sha256': modules_state_sha256(actors),
        'initial_critic_sha256': modules_state_sha256(critics),
        'initial_mixer_sha256': modules_state_sha256([mixer]),
        'initial_critic2_sha256': modules_state_sha256(critics2) if r4_twin_enabled else None,
        'initial_mixer2_sha256': modules_state_sha256([mixer2]) if r4_twin_enabled else None,
        'critic_loss_reduction': 'mean_of_two_full_Q_MSE' if r4_twin_enabled else 'single_Q_MSE',
        'encoder_sharing': 'shared_reward_bus_encoder',
        'actor_other_actions': 'replay',
        'clip_position': 'after_each_Mixer_CI_plus_all_EI' if r4_twin_enabled else None,
    }

    reward_initial_identity = {}
    if opts.reward_dev_enabled:
        reward_initial_identity = {
            'initial_actor_sha256': initial_actor_sha256,
            'initial_critic_sha256': modules_state_sha256(critics),
            'initial_mixer_sha256': modules_state_sha256([mixer]),
            'environment_mapping': environment_mapping_identity(env),
        }
        reward_transition_writer.append({
            'event': 'initialization', 'cell_id': opts.reward_cell_id,
            'case': opts.case_name, 'seed': int(opts.seed),
            **reward_initial_identity,
            'obs_dims': list(obs_dims), 'act_dims': list(act_dims),
            'areas': [[int(bus) for bus in area] for area in _base_env(env).areas],
            'reward_config': opts.reward_config.identity(),
            **device_metadata(opts.device),
        })
        reward_transition_writer.flush()

    cost_critics = []
    target_cost_critics = []
    cost_mixer = None
    target_cost_mixer = None
    if opts.safe_rl_enabled:
        # Cost-value modules are independent. Restoring RNG preserves the
        # baseline Actor sampling stream when this optional path is enabled.
        with fork_device_rng(opts.device):
            cost_critics = [
                build_cost_critic(
                    o,
                    a,
                    hidden_dim=opts.hidden_dim,
                    raw_state_dim=obs_dims[index], config=r3_config,
                    cost_value_architecture=opts.cost_value_architecture,
                    time_context_enabled=opts.cost_time_context_enabled,
                    time_context_definition=opts.cost_time_context_definition,
                ).to(opts.device)
                for index, (o, a) in enumerate(zip(obs_dims_aug, act_dims))
            ]
            target_cost_critics = [
                build_cost_critic(
                    o,
                    a,
                    hidden_dim=opts.hidden_dim,
                    raw_state_dim=obs_dims[index], config=r3_config,
                    cost_value_architecture=opts.cost_value_architecture,
                    time_context_enabled=opts.cost_time_context_enabled,
                    time_context_definition=opts.cost_time_context_definition,
                ).to(opts.device)
                for index, (o, a) in enumerate(zip(obs_dims_aug, act_dims))
            ]
            if opts.r2_local_cost_only:
                cost_mixer = LocalMeanCostAggregator(opts.num_agents).to(opts.device)
                target_cost_mixer = LocalMeanCostAggregator(opts.num_agents).to(opts.device)
            else:
                cost_mixer = GraphMixer(
                    opts.num_agents,
                    adj_matrix,
                    hidden_dim=mixer_dim,
                    id_dim=8,
                    node_feat_dim=node_feat_dim,
                    graph_mode=r3_config['graph_mode'],
                    boundary_schema=getattr(opts, 'r3_boundary_schema', None),
                    dropout=0.0,
                    ctx_dim=0,
                    edge_drop=getattr(opts, 'edge_drop', 0.0),
                    gate_init_bias=float(getattr(opts, 'mixer_gate_init_bias', -5.0)),
                    gat_scale_init=float(init_gat_scale),
                    gat_enabled=not bool(getattr(opts, 'mixer_disable_gat', False)),
                ).to(opts.device)
                target_cost_mixer = GraphMixer(
                    opts.num_agents,
                    adj_matrix,
                    hidden_dim=mixer_dim,
                    id_dim=8,
                    node_feat_dim=node_feat_dim,
                    graph_mode=r3_config['graph_mode'],
                    boundary_schema=getattr(opts, 'r3_boundary_schema', None),
                    dropout=0.0,
                    ctx_dim=0,
                    edge_drop=getattr(opts, 'edge_drop', 0.0),
                    gate_init_bias=float(getattr(opts, 'mixer_gate_init_bias', -5.0)),
                    gat_scale_init=float(init_gat_scale),
                    gat_enabled=not bool(getattr(opts, 'mixer_disable_gat', False)),
                ).to(opts.device)
        hard_update(target_cost_mixer, cost_mixer)
        for target_cost_critic, cost_critic in zip(
            target_cost_critics,
            cost_critics,
        ):
            hard_update(target_cost_critic, cost_critic)
    
    if opts.auto_alpha:
        target_entropy = (entropy_targets(act_dims, opts.entropy_ratio, per_region=True, device=opts.device)
                          if r3_per_region_entropy else -np.mean(act_dims) * opts.entropy_ratio)
        log_alpha = torch.zeros(opts.num_agents if r3_per_region_entropy else 1,
                                requires_grad=True, device=opts.device)
        with torch.no_grad():
            log_alpha.fill_(np.log(opts.init_alpha))
        alpha_optim = optim.Adam([log_alpha], lr=opts.actor_lr)
    else:
        alpha_val = opts.init_alpha
    
    actor_optims = [optim.Adam(a.parameters(), lr=opts.actor_lr) for a in actors]
    critic_optims = [optim.Adam(c.parameters(), lr=opts.critic_lr) for c in critics]
    critic_optims2 = [optim.Adam(c.parameters(), lr=opts.critic_lr) for c in critics2]
    # Bus-GNN optimizers (learn a bit slower than the critic by default)
    if bus_encoders is not None:
        enc_lr = float(opts.critic_lr) * float(getattr(opts, 'bus_gnn_lr_scale', 0.3))
        if isinstance(bus_encoders, GlobalBusGCNEncoder):
            enc_optims = [optim.Adam(bus_encoders.parameters(), lr=enc_lr)]
        else:
            enc_optims = [optim.Adam(e.parameters(), lr=enc_lr) for e in bus_encoders]
    else:
        enc_optims = []
    # Mixer uses per-branch LR scaling for stability (GAT/gate learn slower than the MLP branch)
    mixer_optim = optim.Adam(
        mixer.param_groups(
            base_lr=opts.critic_lr,
            gnn_lr_scale=getattr(opts, 'mixer_gnn_lr_scale', 0.3),
            gate_lr_scale=getattr(opts, 'mixer_gate_lr_scale', 0.3),
            weight_decay=getattr(opts, 'mixer_weight_decay', 0.0),
        )
    )
    mixer_optim2 = (
        optim.Adam(mixer2.param_groups(
            base_lr=opts.critic_lr,
            gnn_lr_scale=getattr(opts, 'mixer_gnn_lr_scale', 0.3),
            gate_lr_scale=getattr(opts, 'mixer_gate_lr_scale', 0.3),
            weight_decay=getattr(opts, 'mixer_weight_decay', 0.0),
        )) if r4_twin_enabled else None
    )
    cost_critic_optims = []
    cost_mixer_optim = None
    if opts.safe_rl_enabled:
        cost_critic_optims = [
            optim.Adam(cost_critic.parameters(), lr=opts.critic_lr)
            for cost_critic in cost_critics
        ]
        if not opts.r2_local_cost_only:
            cost_mixer_optim = optim.Adam(
                cost_mixer.param_groups(
                    base_lr=opts.critic_lr,
                    gnn_lr_scale=getattr(opts, 'mixer_gnn_lr_scale', 0.3),
                    gate_lr_scale=getattr(opts, 'mixer_gate_lr_scale', 0.3),
                    weight_decay=getattr(opts, 'mixer_weight_decay', 0.0),
                )
            )
    lagrangian_constraint = None
    lambda_optim = None
    if opts.lagrangian_constrained:
        lagrangian_constraint = GlobalLagrangianConstraint(
            initial_lambda=opts.initial_lambda,
            development_constraint_budget=opts.development_constraint_budget,
            device=opts.device,
        )
        lambda_optim = build_lambda_optimizer(
            lagrangian_constraint,
            learning_rate=opts.lambda_lr,
        )
    dynamic_actor_controller = None
    if str(getattr(opts, 'dynamic_actor_method', '')).strip():
        bus_encoder_modules = (
            [bus_encoders]
            if isinstance(bus_encoders, GlobalBusGCNEncoder)
            else list(bus_encoders or [])
        )
        target_bus_encoder_modules = (
            [target_bus_encoders]
            if isinstance(target_bus_encoders, GlobalBusGCNEncoder)
            else list(target_bus_encoders or [])
        )
        dynamic_actor_controller = Round3FederationController(
            r3_config=r3_config,
            method_id=opts.dynamic_actor_method,
            base_env=_base_env(env),
            actors=actors,
            actor_optimizers=actor_optims,
            adjacency_mode=opts.adj_mode,
            fed_round_every=opts.fed_round_every,
            formal_fed_round_every=10,
            fed_alpha=opts.fed_alpha,
            topology_beta=opts.fed_personalized_topo_beta,
            similarity_temperature=opts.fed_similarity_temperature,
            self_weight_floor=opts.fed_self_weight_floor,
            protected_modules={
                'critics': critics,
                'target_critics': target_critics,
                'mixer': [mixer],
                'target_mixer': [target_mixer],
                **({'critics2': critics2, 'target_critics2': target_critics2,
                    'mixer2': [mixer2], 'target_mixer2': [target_mixer2]}
                   if r4_twin_enabled else {}),
                'bus_encoders': bus_encoder_modules,
                'target_bus_encoders': target_bus_encoder_modules,
                **(
                    {
                        'cost_critics': cost_critics,
                        'target_cost_critics': target_cost_critics,
                        'cost_mixer': [cost_mixer],
                        'target_cost_mixer': [target_cost_mixer],
                    }
                    if opts.safe_rl_enabled
                    else {}
                ),
                **(
                    {'lagrangian_constraint': [lagrangian_constraint]}
                    if opts.lagrangian_constrained
                    else {}
                ),
            },
            protected_optimizers={
                'critic_optimizers': critic_optims,
                'mixer_optimizer': [mixer_optim],
                **({'critic_optimizers2': critic_optims2, 'mixer_optimizer2': [mixer_optim2]}
                   if r4_twin_enabled else {}),
                'bus_encoder_optimizers': enc_optims,
                **(
                    {
                        'cost_critic_optimizers': cost_critic_optims,
                        **(
                            {'cost_mixer_optimizer': [cost_mixer_optim]}
                            if cost_mixer_optim is not None else {}
                        ),
                    }
                    if opts.safe_rl_enabled
                    else {}
                ),
                **(
                    {'lambda_optimizer': [lambda_optim]}
                    if opts.lagrangian_constrained
                    else {}
                ),
            },
        )
    
    actor_floor_ratio = getattr(opts, 'actor_lr_floor_ratio', None)
    critic_floor_ratio = getattr(opts, 'critic_lr_floor_ratio', None)
    actor_eta_min = cosine_lr_floor(opts.actor_lr)
    critic_eta_min = cosine_lr_floor(opts.critic_lr)
    actor_schedulers = [
        build_cosine_scheduler(opt, epochs=opts.epochs, legacy_eta_min=actor_eta_min, floor_ratio=actor_floor_ratio)
        for opt in actor_optims
    ]
    critic_schedulers = [
        build_cosine_scheduler(opt, epochs=opts.epochs, legacy_eta_min=critic_eta_min, floor_ratio=critic_floor_ratio)
        for opt in critic_optims
    ]
    critic_schedulers2 = [
        build_cosine_scheduler(opt, epochs=opts.epochs, legacy_eta_min=critic_eta_min,
                               floor_ratio=critic_floor_ratio)
        for opt in critic_optims2
    ]

    if enc_optims:
        enc_schedulers = [
            build_cosine_scheduler(
                opt, epochs=opts.epochs,
                legacy_eta_min=cosine_lr_floor(opt.param_groups[0]['lr']),
                floor_ratio=critic_floor_ratio,
            ) for opt in enc_optims
        ]
    else:
        enc_schedulers = []
    mixer_scheduler = build_cosine_scheduler(
        mixer_optim, epochs=opts.epochs, legacy_eta_min=critic_eta_min, floor_ratio=critic_floor_ratio
    )
    mixer_scheduler2 = (
        build_cosine_scheduler(mixer_optim2, epochs=opts.epochs,
                               legacy_eta_min=critic_eta_min, floor_ratio=critic_floor_ratio)
        if r4_twin_enabled else None
    )
    cost_critic_schedulers = [
        build_cosine_scheduler(
            opt, epochs=opts.epochs, legacy_eta_min=critic_eta_min,
            floor_ratio=critic_floor_ratio,
        )
        for opt in cost_critic_optims
    ]
    cost_mixer_scheduler = (
        build_cosine_scheduler(
            cost_mixer_optim, epochs=opts.epochs, legacy_eta_min=critic_eta_min,
            floor_ratio=critic_floor_ratio,
        )
        if cost_mixer_optim is not None
        else None
    )
    if opts.auto_alpha:
        alpha_scheduler = CosineAnnealingLR(alpha_optim, T_max=opts.epochs, eta_min=opts.actor_lr * 0.01)
    
    hard_update(target_mixer, mixer)
    for tc, c in zip(target_critics, critics):
        hard_update(tc, c)
    if r4_twin_enabled:
        hard_update(target_mixer2, mixer2)
        for tc, c in zip(target_critics2, critics2):
            hard_update(tc, c)
        prepare_target_modules([*target_critics2, target_mixer2])
    prepare_target_modules([*target_critics, target_mixer, *target_cost_critics, target_cost_mixer])
    prepare_target_modules(target_bus_encoders)
        
    buffer = MultiAgentReplayBuffer(
        opts.buffer_size,
        opts.num_agents,
        obs_dims,
        act_dims,
        ctx_dim=ctx_dim,
        seed=opts.seed,
        store_safety_cost=opts.safe_rl_enabled,
        store_cost_temporal=opts.safe_rl_cost_temporal_enabled,
    )
    best_ret = -float('inf')
    best_validation_epoch = None
    best_checkpoint_paths = []
    total_steps = 0
    total_actor_update_count = 0
    total_cost_update_count = 0
    total_cost_horizon_skip_count = 0
    total_dual_update_count = 0
    total_dual_episode_start_skip_count = 0
    sac_rf_recorder = None
    if opts.sac_rf_profile:
        from sac_rf_training import TrainingRecorder
        recorded_modules = dict(
            actors=actors, critics=critics, target_critics=target_critics,
            mixer=mixer, target_mixer=target_mixer,
        )
        if r4_twin_enabled:
            recorded_modules.update(critics2=critics2, target_critics2=target_critics2,
                                    mixer2=mixer2, target_mixer2=target_mixer2)
        if bus_encoders is not None:
            recorded_modules.update(bus_encoders=bus_encoders, target_bus_encoders=target_bus_encoders)
        if opts.safe_rl_enabled:
            recorded_modules.update(
                cost_critics=cost_critics, target_cost_critics=target_cost_critics,
                cost_mixer=cost_mixer, target_cost_mixer=target_cost_mixer,
                lagrangian_constraint=lagrangian_constraint,
            )
        recorded_optimizers = {'mixer': mixer_optim}
        recorded_schedulers = {'mixer': mixer_scheduler}
        if r4_twin_enabled:
            recorded_optimizers['mixer2'] = mixer_optim2
            recorded_schedulers['mixer2'] = mixer_scheduler2
        for prefix, optimizers, schedulers in (
            ('actor', actor_optims, actor_schedulers),
            ('critic', critic_optims, critic_schedulers),
            ('critic2', critic_optims2, critic_schedulers2),
            ('encoder', enc_optims, enc_schedulers),
            ('cost_critic', cost_critic_optims, cost_critic_schedulers),
        ):
            recorded_optimizers.update({f'{prefix}_{i}': value for i, value in enumerate(optimizers)})
            recorded_schedulers.update({f'{prefix}_{i}': value for i, value in enumerate(schedulers)})
        if cost_mixer_optim is not None:
            recorded_optimizers['cost_mixer'] = cost_mixer_optim
            recorded_schedulers['cost_mixer'] = cost_mixer_scheduler
        if lambda_optim is not None:
            recorded_optimizers['lambda'] = lambda_optim
        if opts.auto_alpha:
            recorded_optimizers['alpha'] = alpha_optim
            recorded_schedulers['alpha'] = alpha_scheduler
        sac_rf_recorder = TrainingRecorder(
            opts, env, modules=recorded_modules, optimizers=recorded_optimizers,
            schedulers=recorded_schedulers, bus_encoders=bus_encoders,
            extra_state=lambda: {
                'log_alpha': log_alpha.detach().clone() if opts.auto_alpha else None,
                'round3_mechanisms': mechanism_state(opts, actors, cost_critics, dynamic_actor_controller, log_alpha),
                'round4_reward_critic': dict(r4_initial_identity),
                'replay_rng': buffer.rng.bit_generator.state,
                'replay_size': int(buffer.size),
                'cost_update_count': int(total_cost_update_count),
                'dual_update_count': int(total_dual_update_count),
                'cost_horizon_skip_count': int(total_cost_horizon_skip_count),
                'dual_episode_start_skip_count': int(total_dual_episode_start_skip_count),
            },
        )
        atexit.register(sac_rf_recorder.close)
    # The recorder first checks that a fresh output directory is empty.  Role
    # initialization in the campaign runner also updates r4_initial_identity
    # before constructing it.  Write exactly the final mapped fresh identity,
    # and leave a resumed run's committed diagnostic inventory untouched.
    if not bool(getattr(sac_rf_recorder, 'search_context', {}).get('resume')):
        r4_reward_diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
        with r4_reward_diagnostic_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'event': 'initialization', **r4_initial_identity}) + '\n')
    goal04e_smoke_actions = []
    goal04e_smoke_safety_gradient_norms = []
    goal04e_smoke_initial_lambda = (
        None if not opts.safe_rl_goal04e.get('lagrangian_smoke', False)
        else float(lagrangian_constraint.lambda_value().detach().cpu().item())
    )
    engineering_writer = None
    engineering_safety_costs = []
    engineering_dones = []
    engineering_resume_evidence = {
        'checkpoint_mode': 'fresh',
        'source_checkpoint_path': '',
        'source_checkpoint_sha256': '',
        'cost_path_loaded': False,
        'rho_initialized_fresh': bool(opts.lagrangian_constrained),
        'lambda_optimizer_initialized_fresh': bool(opts.lagrangian_constrained),
        'source_total_steps': 0,
        'source_completed_epochs': 0,
    }
    if opts.safe_rl_goal04a_enabled:
        engineering_writer = EngineeringTraceWriter(
            opts.safe_rl_goal04a['trace_path']
        )
        engineering_writer.append({
            'event': 'runtime_identity',
            'cell_id': opts.exp_tag,
            'pid': int(os.getpid()),
            'python': str(Path(sys.executable).resolve()),
            'goal04a_protocol_id': opts.safe_rl_goal04a['protocol_id'],
            'goal04a_protocol_hash': opts.safe_rl_goal04a['protocol_hash'],
            'safe_rl_stage': opts.safe_rl_stage or 'baseline',
            'development_constraint_budget': opts.development_constraint_budget,
            'formal_d_value': None,
            'seed': int(opts.seed),
            'topology_mode': opts.topology_mode,
            'dynamic_actor_method': opts.dynamic_actor_method,
            'command': [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        })
    if opts.safe_rl_r2_enabled:
        engineering_writer = (
            DevelopmentTraceWriter(opts.safe_rl_r2_trace_path) if opts.sac_rf_profile
            else EngineeringTraceWriter(opts.safe_rl_r2_trace_path)
        )
        engineering_writer.append({
            'event': 'runtime_identity',
            'cell_id': opts.exp_tag,
            'pid': int(os.getpid()),
            'python': str(Path(sys.executable).resolve()),
            'r2_method_id': opts.safe_rl_method_identity,
            'r2_phase': opts.safe_rl_r2['phase'],
            'r2_protocol_id': opts.safe_rl_protocol_id,
            'r2_protocol_hash': opts.safe_rl_protocol_hash,
            'safe_rl_stage': opts.safe_rl_stage,
            'policy_coupling': opts.safe_rl_r2['policy_coupling'],
            'local_cost_only': opts.r2_local_cost_only,
            'fixed_penalty_eta': opts.safe_rl_r2.get('fixed_penalty_eta'),
            'development_constraint_budget': opts.development_constraint_budget,
            'constraint_semantics_id': CONSTRAINT_SEMANTICS_ID,
            'engineering_only': opts.safe_rl_r2['phase'] == 'engineering_pilot',
        })

    if opts.safe_rl_goal04a_enabled:
        checkpoint_mode = opts.safe_rl_goal04a['checkpoint_mode']
        if checkpoint_mode != 'fresh':
            source_checkpoint = opts.safe_rl_goal04a['checkpoint_path']
            source_payload = load_torch_checkpoint(source_checkpoint, map_location=opts.device)
            if 'engineering_training_state' not in source_payload:
                raise ValueError('Goal04A resume checkpoint lacks engineering training state')
            counters = load_engineering_training_state(
                source_payload['engineering_training_state'],
                actors=actors,
                critics=critics,
                target_critics=target_critics,
                mixer=mixer,
                target_mixer=target_mixer,
                bus_encoders=bus_encoders,
                target_bus_encoders=target_bus_encoders,
                actor_optimizers=actor_optims,
                critic_optimizers=critic_optims,
                mixer_optimizer=mixer_optim,
                bus_encoder_optimizers=enc_optims,
            )
            total_steps = counters['total_steps']
            total_actor_update_count = counters['actor_update_count']
            engineering_resume_evidence.update({
                'checkpoint_mode': checkpoint_mode,
                'source_checkpoint_path': source_checkpoint,
                'source_checkpoint_sha256': sha256_file(source_checkpoint),
                'source_total_steps': total_steps,
                'source_completed_epochs': counters['completed_epochs'],
            })
            if checkpoint_mode == 'constrained_resume':
                before_lambda = float(lagrangian_constraint.lambda_value().detach().cpu().item())
                total_cost_update_count, total_dual_update_count = (
                    load_lagrangian_checkpoint_state(
                        source_payload,
                        cost_critics,
                        target_cost_critics,
                        cost_mixer,
                        target_cost_mixer,
                        cost_critic_optims,
                        cost_mixer_optim,
                        constraint=lagrangian_constraint,
                        lambda_optimizer=lambda_optim,
                    )
                )
                engineering_resume_evidence.update({
                    'cost_path_loaded': True,
                    'rho_initialized_fresh': False,
                    'lambda_optimizer_initialized_fresh': False,
                    'runtime_lambda_before_load': before_lambda,
                    'recovered_lambda': float(lagrangian_constraint.lambda_value().detach().cpu().item()),
                    'recovered_rho': float(lagrangian_constraint.rho.detach().cpu().item()),
                })
            else:
                transition = load_cost_checkpoint_for_lagrangian_transition(
                    source_payload,
                    cost_critics,
                    target_cost_critics,
                    cost_mixer,
                    target_cost_mixer,
                    cost_critic_optims,
                    cost_mixer_optim,
                    expected_cost_target_type=opts.cost_target_type,
                    expected_n_step_horizon=opts.cost_n_step_horizon,
                )
                total_cost_update_count = int(transition['cost_update_count'])
                engineering_resume_evidence.update(transition)
            engineering_writer.append({
                'event': 'checkpoint_loaded',
                'cell_id': opts.exp_tag,
                **engineering_resume_evidence,
            })

    if opts.safe_rl_goal04e.get('lagrangian_smoke', False):
        source_checkpoint = opts.safe_rl_goal04e['source_checkpoint']
        source_payload = load_torch_checkpoint(
            source_checkpoint, map_location=opts.device
        )
        transition = load_cost_checkpoint_for_lagrangian_transition(
            source_payload,
            cost_critics,
            target_cost_critics,
            cost_mixer,
            target_cost_mixer,
            cost_critic_optims,
            cost_mixer_optim,
            expected_cost_target_type=opts.cost_target_type,
            expected_n_step_horizon=opts.cost_n_step_horizon,
        )
        total_cost_update_count = int(transition['cost_update_count'])

    goal04b_dataset = None
    goal04b_dataset_sha256 = ''
    goal04b_learning_curve = []
    goal04b_component_rows = {}
    if opts.safe_rl_cost_diagnostic_enabled:
        diagnostic_root = Path(opts.safe_rl_cost_diagnostic['output_root'])
        diagnostic_root.mkdir(parents=True, exist_ok=True)
        calibration_seed = int(opts.safe_rl_cost_diagnostic['calibration_seed'])
        calibration_env_kwargs = dict(env_kwargs)
        calibration_env_kwargs['topology_seed'] = calibration_seed
        calibration_env_kwargs['profile_seed'] = calibration_seed
        with preserve_global_rng_state():
            try:
                calibration_env = DistNetEnv(
                    **calibration_env_kwargs,
                    contiguous_partition=opts.contiguous_partition,
                    partition_seed=opts.partition_seed,
                )
            except TypeError:
                calibration_env = DistNetEnv(**calibration_env_kwargs)
            seed_env_spaces(calibration_env, calibration_seed)
            goal04b_dataset = collect_calibration_dataset(
                env=calibration_env,
                actors=actors,
                bus_encoders=bus_encoders,
                num_agents=opts.num_agents,
                device=opts.device,
                episodes=opts.safe_rl_cost_diagnostic['calibration_episodes'],
                steps_per_episode=opts.steps_per_epoch,
                compute_embeddings=compute_bus_embeddings,
                refresh_bus_encoders=refresh_bus_encoders,
            )
        refresh_bus_encoders(env, bus_encoders, target_bus_encoders)
        goal04b_dataset_sha256 = save_calibration_dataset(
            diagnostic_root / 'CALIBRATION_DATASET.npz',
            goal04b_dataset,
        )
    
    # ================= 训练循环 =================
    cost_episode_id = 0
    cost_episode_timestep = 0
    reward_episode_id = -1
    for epoch in range(opts.epochs):
        obs_list = env.reset()
        if sac_rf_recorder is not None:
            sac_rf_recorder.reset_episode(env)
        reward_episode_id += 1
        previous_action_vector = (
            [0.0 for dim in act_dims for _ in range(int(dim))]
            if opts.reward_dev_enabled else []
        )
        previous_q_vector = (
            flatten_vectors(controlled_q_by_agent(env))
            if opts.reward_dev_enabled else []
        )
        reward_episode_d_phi = []
        reward_episode_phi0 = None
        if opts.safe_rl_cost_temporal_enabled and cost_episode_timestep != 0:
            raise RuntimeError("cost temporal replay crossed an unfinished episode")
        # Topology may change on reset (random outages) -> refresh adjacency
        refresh_adjacency(env, mixer, target_mixer, opts)
        if r4_twin_enabled:
            refresh_adjacency(env, mixer2, target_mixer2, opts)
        if opts.safe_rl_enabled:
            refresh_adjacency(env, cost_mixer, target_cost_mixer, opts)
        refresh_bus_encoders(env, bus_encoders, target_bus_encoders)
        # Ramp the topology-aware GAT branch gradually (stabilizes SAC)
        if getattr(opts, 'mixer_disable_gat', False):
            gat_scale = 0.0
        else:
            r = int(getattr(opts, 'mixer_gat_ramp_epochs', 0))
            gat_scale = min(1.0, max(0.0, float(epoch) / float(r))) if r > 0 else 1.0
        mixer.set_gat_scale(gat_scale)
        target_mixer.set_gat_scale(gat_scale)
        if r4_twin_enabled:
            mixer2.set_gat_scale(gat_scale)
            target_mixer2.set_gat_scale(gat_scale)
        if opts.safe_rl_enabled:
            cost_mixer.set_gat_scale(gat_scale)
            target_cost_mixer.set_gat_scale(gat_scale)
        epoch_loss_sum = 0.0
        epoch_critic_loss_sum = 0.0 # [新增] 记录 Critic Loss
        r4_epoch_diagnostic_sums = {}
        epoch_gate_mean_sum = 0.0
        epoch_gate_mean_cnt = 0
        epoch_vviol_lin_sum = 0.0
        epoch_vviol_sq_sum = 0.0
        epoch_ncomp_sum = 0.0
        epoch_realized_safety_cost_sum = 0.0
        epoch_pf_failure_safety_cost_count = 0
        epoch_cost_critic_loss_sum = 0.0
        epoch_joint_cost_q_pred_sum = 0.0
        epoch_joint_cost_q_target_sum = 0.0
        epoch_actor_base_loss_sum = 0.0
        epoch_actor_safety_penalty_sum = 0.0
        epoch_actor_total_loss_sum = 0.0
        epoch_joint_cost_q_actor_sum = 0.0
        epoch_actor_loss_count = 0
        epoch_dual_loss_sum = 0.0
        epoch_constraint_residual_sum = 0.0
        epoch_predicted_joint_cost_for_lambda_sum = 0.0
        epoch_dual_update_count = 0
        epoch_dual_episode_start_skip_count = 0
        epoch_cost_horizon_skip_count = 0
        latest_cost_update = {}
        latest_dual_result = {}
        current_ep_reward = 0
        current_ep_base_reward = 0
        finished_ep_rewards = []
        finished_ep_base_rewards = []
        update_counts = 0
        
        for t in range(opts.steps_per_epoch):
            if dynamic_actor_controller is not None:
                dynamic_actor_controller.record_pre_action(epoch=epoch + 1)
            actions = []
            
            if total_steps < opts.start_steps:
                for i in range(opts.num_agents):
                    actions.append(env.action_space[i].sample())
            else:
                with torch.no_grad():
                    obs_tensors = [torch.FloatTensor(obs_list[i]).unsqueeze(0).to(opts.device) for i in range(opts.num_agents)]
                    z_list = compute_bus_embeddings(bus_encoders, obs_tensors, detach=True) if (opts.use_bus_gnn and bus_encoders is not None) else None
                    for i in range(opts.num_agents):
                        o_raw = obs_tensors[i]
                        if z_list is not None:
                            o = torch.cat([o_raw, z_list[i]], dim=1)
                        else:
                            o = o_raw
                        a, _ = actors[i].sample(o)
                        actions.append(a.cpu().numpy()[0])
            
            if opts.safe_rl_goal04e.get('lagrangian_smoke', False):
                goal04e_smoke_actions.extend(
                    float(value)
                    for action in actions
                    for value in np.asarray(action).reshape(-1)
                )

            # Context features for this transition (global, shared across agents)
            if opts.use_context:
                with torch.no_grad():
                    ctx = context_from_obs_list(
                        [torch.FloatTensor(x) for x in obs_list],
                        v_min=opts.retune_v_min, v_max=opts.retune_v_max,
                        bus_counts=opts.retune_bus_counts,
                        tail_dims=opts.retune_observation_tail_dims,
                    ).squeeze(0).cpu().numpy()
            else:
                ctx = None

            if opts.reward_dev_enabled or sac_rf_recorder is not None:
                reward_state = capture_voltage_snapshot(env)
            sac_rf_step_started = time.perf_counter() if sac_rf_recorder is not None else None
            next_obs, base_rewards, done, info = env.step(actions)
            if sac_rf_recorder is not None:
                rewards = sac_rf_recorder.transition(
                    env=env, env_steps=total_steps + 1, completed_epoch=epoch + 1,
                    step_in_epoch=t + 1, actions=actions, base_rewards=base_rewards,
                    done=done, info=info, state=reward_state, obs=obs_list, next_obs=next_obs,
                    env_step_seconds=time.perf_counter() - sac_rf_step_started,
                )
                reward_diagnostics = {}
            elif opts.reward_dev_enabled:
                rewards, reward_diagnostics = reward_controller.transform(
                    base_rewards=base_rewards,
                    env=env,
                    done=done,
                    info=info,
                    state=reward_state,
                )
            else:
                rewards = base_rewards
                reward_diagnostics = {}
            if opts.reward_config.mode == 'RPHI':
                if reward_episode_phi0 is None:
                    reward_episode_phi0 = float(reward_diagnostics['phi_state'])
                reward_episode_d_phi.append(float(reward_diagnostics['d_phi']))
                if done:
                    telescope_error = (
                        discounted_shaping_sum(reward_episode_d_phi, opts.gamma)
                        + float(reward_episode_phi0)
                    )
                    if abs(telescope_error) > 1e-9:
                        raise RuntimeError(
                            f'RPHI terminal telescope identity failed: {telescope_error}'
                        )
                    reward_diagnostics['rphi_episode_telescope_error'] = telescope_error

            if opts.use_context:
                with torch.no_grad():
                    next_ctx = context_from_obs_list(
                        [torch.FloatTensor(x) for x in next_obs],
                        v_min=opts.retune_v_min, v_max=opts.retune_v_max,
                        bus_counts=opts.retune_bus_counts,
                        tail_dims=opts.retune_observation_tail_dims,
                    ).squeeze(0).cpu().numpy()
            else:
                next_ctx = None
            
            if "p_loss" in info: epoch_loss_sum += info["p_loss"]
            if "v_viol_lin_total" in info: epoch_vviol_lin_sum += float(info["v_viol_lin_total"])
            if "v_viol_sq_total" in info: epoch_vviol_sq_sum += float(info["v_viol_sq_total"])
            if "n_components" in info: epoch_ncomp_sum += float(info["n_components"])
            current_ep_reward += sum(rewards)
            current_ep_base_reward += sum(base_rewards)

            if reward_transition_writer is not None:
                action_vector = flatten_vectors(actions)
                q_vector = flatten_vectors(controlled_q_by_agent(env))
                reward_transition_writer.append({
                    'event': 'transition',
                    'cell_id': opts.reward_cell_id,
                    'case': opts.case_name,
                    'seed': int(opts.seed),
                    'partition_seed': int(opts.partition_seed),
                    'profile_seed': int(opts.profile_seed),
                    'epoch': int(epoch + 1),
                    'step_in_epoch': int(t + 1),
                    'global_step': int(total_steps + 1),
                    'episode_id': int(reward_episode_id),
                    'post_warmup': bool(total_steps + 1 > opts.start_steps),
                    **reward_diagnostics,
                    'actions_by_agent': [
                        [float(value) for value in np.asarray(action).reshape(-1)]
                        for action in actions
                    ],
                    'action_l1': float(np.sum(np.abs(action_vector))),
                    'action_l1_mean': float(np.mean(np.abs(action_vector))) if action_vector else 0.0,
                    'action_device_delta_l1': vector_l1_delta(action_vector, previous_action_vector),
                    'q_mvar_by_agent': controlled_q_by_agent(env),
                    'q_mvar_l1': float(np.sum(np.abs(q_vector))),
                    'q_mvar_device_delta_l1': vector_l1_delta(q_vector, previous_q_vector),
                    'p_loss_mw': float(info.get('p_loss', 0.0)),
                    'v_viol_lin_total': float(info.get('v_viol_lin_total', 0.0)),
                    'v_viol_sq_total': float(info.get('v_viol_sq_total', 0.0)),
                    'violation_count': int(info.get('violation_count', 0)),
                    'bus_time_violation_rate': float(info.get('bus_time_violation_rate', 0.0)),
                    'voltage_cost': float(info.get('voltage_cost', 0.0)),
                    'severe_violation_count': int(info.get('severe_violation_count', 0)),
                    'safety_cost': (
                        None if 'safety_cost' not in info else float(info['safety_cost'])
                    ),
                    'topology_sha256': str(info.get('topology_sha256', info.get('topology_hash_after', ''))),
                    'profile_step': int(info.get('profile_step', -1)),
                    'profile_episode_seed': int(info.get('profile_episode_seed', opts.profile_seed)),
                    'reactive_action_l1': float(info.get('reactive_action_l1', 0.0)),
                    'legacy_reactive_action_delta_l1': float(info.get('reactive_action_delta_l1', 0.0)),
                    'invalid_action': bool(
                        not np.isfinite(np.asarray(action_vector, dtype=float)).all()
                        or np.any(np.abs(np.asarray(action_vector, dtype=float)) > 1.0 + 1e-6)
                    ),
                    'fallback_reason': str(info.get('fallback_reason', '')),
                    'action_rate_limited_count': int(info.get('action_rate_limited_count', 0)),
                    'inverter_capability_clip_count': int(info.get('inverter_capability_clip_count', 0)),
                    'safe_projection_count': int(info.get('safe_projection_count', 0)),
                })
                previous_action_vector = action_vector
                previous_q_vector = q_vector

            safety_cost = None
            if opts.safe_rl_enabled:
                if 'safety_cost' not in info:
                    raise RuntimeError(
                        'cost_critic_only requires safety_cost on every transition'
                    )
                safety_cost = float(info['safety_cost'])
                if not np.isfinite(safety_cost) or safety_cost < 0.0:
                    raise RuntimeError(
                        'environment returned an invalid safety_cost'
                    )
                epoch_realized_safety_cost_sum += safety_cost
                if bool(info.get('safety_cost_pf_failure_sentinel', False)):
                    epoch_pf_failure_safety_cost_count += 1

            if engineering_writer is not None:
                engineering_info = dict(info)
                engineering_info.setdefault(
                    'bus_count', len(getattr(_base_env(env), 'valid_buses', []))
                )
                engineering_cost, engineering_cost_source = (
                    realized_safety_cost_from_info(engineering_info)
                )
                if safety_cost is not None and not np.isclose(
                    engineering_cost, safety_cost, rtol=0.0, atol=1e-12
                ):
                    raise RuntimeError('Goal04A safety cost disagrees with replay cost')
                engineering_safety_costs.append(float(engineering_cost))
                engineering_dones.append(bool(done))
                engineering_writer.append({
                    'event': 'transition',
                    'cell_id': opts.exp_tag,
                    'global_step': int(total_steps + 1),
                    'epoch': int(epoch + 1),
                    'step_in_epoch': int(t + 1),
                    'realized_safety_cost': float(engineering_cost),
                    'safety_cost_source': engineering_cost_source,
                    'reward_sum': float(sum(rewards)),
                    'p_loss': float(info.get('p_loss', 0.0)),
                    'v_viol_lin_total': float(info.get('v_viol_lin_total', 0.0)),
                    'v_min': float(info.get('v_min', 0.0)),
                    'v_max': float(info.get('v_max', 0.0)),
                    'power_flow_failed': bool(info.get('power_flow_failed', not info.get('converged', True))),
                    'topology_sha256': str(info.get('topology_sha256', '')),
                    'done': bool(done),
                    **action_statistics(actions),
                })

            buffer.add(
                obs_list,
                actions,
                rewards,
                next_obs,
                done,
                ctx=ctx,
                next_ctx=next_ctx,
                safety_cost=safety_cost,
                cost_episode_id=(cost_episode_id if opts.safe_rl_cost_temporal_enabled else None),
                cost_timestep=(cost_episode_timestep if opts.safe_rl_cost_temporal_enabled else None),
                cost_episode_length=(opts.profile_horizon if opts.safe_rl_cost_temporal_enabled else None),
            )
            if opts.safe_rl_cost_temporal_enabled:
                if done:
                    cost_episode_id += 1
                    cost_episode_timestep = 0
                else:
                    cost_episode_timestep += 1
            obs_list = next_obs
            total_steps += 1
            
            if done:
                obs_list = env.reset()
                if sac_rf_recorder is not None:
                    sac_rf_recorder.reset_episode(env)
                reward_episode_id += 1
                if opts.reward_dev_enabled:
                    previous_action_vector = [
                        0.0 for dim in act_dims for _ in range(int(dim))
                    ]
                    previous_q_vector = flatten_vectors(controlled_q_by_agent(env))
                reward_episode_d_phi = []
                reward_episode_phi0 = None
                refresh_adjacency(env, mixer, target_mixer, opts)
                if r4_twin_enabled:
                    refresh_adjacency(env, mixer2, target_mixer2, opts)
                if opts.safe_rl_enabled:
                    refresh_adjacency(env, cost_mixer, target_cost_mixer, opts)
                refresh_bus_encoders(env, bus_encoders, target_bus_encoders)
                finished_ep_rewards.append(current_ep_reward)
                finished_ep_base_rewards.append(current_ep_base_reward)
                current_ep_reward = 0
                current_ep_base_reward = 0
            
            if total_steps > opts.update_after and total_steps % opts.update_every == 0:
                for _ in range(opts.update_times):
                    update_counts += 1
                    total_actor_update_count += 1
                    reward_first_update_before = None
                    if opts.reward_dev_enabled and total_actor_update_count == 1:
                        reward_first_update_before = {
                            'actor': modules_state_sha256(actors),
                            'critic': modules_state_sha256(critics),
                            'mixer': modules_state_sha256([mixer]),
                        }
                    if opts.use_context:
                        batch = buffer.sample(
                            opts.batch_size,
                            return_indices=opts.safe_rl_cost_temporal_enabled,
                        )
                        if opts.safe_rl_enabled:
                            if opts.safe_rl_cost_temporal_enabled:
                                b_obs, b_act, b_rew, b_next_obs, b_done, b_ctx, b_next_ctx, b_safety_cost, b_indices = batch
                            else:
                                b_obs, b_act, b_rew, b_next_obs, b_done, b_ctx, b_next_ctx, b_safety_cost = batch
                        else:
                            b_obs, b_act, b_rew, b_next_obs, b_done, b_ctx, b_next_ctx = batch
                        b_ctx = b_ctx.to(opts.device)
                        b_next_ctx = b_next_ctx.to(opts.device)
                    else:
                        batch = buffer.sample(
                            opts.batch_size,
                            return_indices=opts.safe_rl_cost_temporal_enabled,
                        )
                        if opts.safe_rl_enabled:
                            if opts.safe_rl_cost_temporal_enabled:
                                b_obs, b_act, b_rew, b_next_obs, b_done, b_safety_cost, b_indices = batch
                            else:
                                b_obs, b_act, b_rew, b_next_obs, b_done, b_safety_cost = batch
                        else:
                            b_obs, b_act, b_rew, b_next_obs, b_done = batch
                        b_ctx = None
                        b_next_ctx = None
                    b_obs = [x.to(opts.device) for x in b_obs]
                    b_act = [x.to(opts.device) for x in b_act]
                    b_rew = b_rew.to(opts.device)
                    b_next_obs = [x.to(opts.device) for x in b_next_obs]
                    b_done = b_done.to(opts.device)
                    if opts.safe_rl_enabled:
                        b_safety_cost = b_safety_cost.to(opts.device)
                    cost_time_context = None
                    cost_next_time_context = None
                    if opts.safe_rl_cost_temporal_enabled:
                        cost_time_context, cost_next_time_context = buffer.cost_time_context(
                            b_indices.cpu().numpy()
                        )
                        if opts.cost_time_context_enabled:
                            cost_time_context = cost_time_context.to(opts.device)
                            cost_next_time_context = cost_next_time_context.to(opts.device)
                        else:
                            cost_time_context = None
                            cost_next_time_context = None
                    controlled_cost_horizon = None
                    cost_horizon_available = True
                    if opts.safe_rl_cost_temporal_enabled:
                        try:
                            controlled_cost_horizon = buffer.cost_horizon_batch(
                                b_indices.cpu().numpy(),
                                horizon=int(
                                    opts.cost_data_control_horizon
                                ),
                                gamma=opts.gamma,
                            )
                        except CostHorizonUnavailable:
                            cost_horizon_available = False
                    
                    alpha = (log_alpha.exp().detach() if r3_per_region_entropy else detached_temperature(
                        log_alpha.exp() if opts.auto_alpha else opts.init_alpha, b_obs[0]
                    ))

                    # Per-agent node features for the mixer (derived from observations)
                    if getattr(opts, 'mixer_node_feat', False):
                        node_feat = agent_node_features_from_obs_list(b_obs, bus_counts=getattr(opts, 'retune_bus_counts', None), boundary_schema=getattr(opts, 'r3_boundary_schema', None))
                        node_feat_next = agent_node_features_from_obs_list(b_next_obs, bus_counts=getattr(opts, 'retune_bus_counts', None), boundary_schema=getattr(opts, 'r3_boundary_schema', None))
                    else:
                        node_feat = None
                        node_feat_next = None
                    
                    # --- Critic 更新 ---
                    # Build augmented observations for actor/critic with bus-level encoder
                    if opts.use_bus_gnn and bus_encoders is not None:
                        # Scheme-B: global encoder returns z_list for all agents at once
                        b_obs_c, b_obs_a = [], []
                        b_next_obs_policy, b_next_obs_target = [], []
                        z_c_list = compute_bus_embeddings(bus_encoders, b_obs, detach=False)
                        for i in range(opts.num_agents):
                            z_c = z_c_list[i]  # grads -> encoder updated via critic loss
                            b_obs_c.append(torch.cat([b_obs[i], z_c], dim=1))
                            b_obs_a.append(torch.cat([b_obs[i], z_c.detach()], dim=1))
                        with torch.no_grad():
                            z_pol_list = compute_bus_embeddings(bus_encoders, b_next_obs, detach=False)
                            z_tgt_list = compute_bus_embeddings(target_bus_encoders, b_next_obs, detach=False) if target_bus_encoders is not None else z_pol_list
                            for i in range(opts.num_agents):
                                b_next_obs_policy.append(torch.cat([b_next_obs[i], z_pol_list[i]], dim=1))
                                b_next_obs_target.append(torch.cat([b_next_obs[i], z_tgt_list[i]], dim=1))
                    else:
                        b_obs_c = b_obs
                        b_obs_a = b_obs
                        b_next_obs_policy = b_next_obs
                        b_next_obs_target = b_next_obs

                    with torch.no_grad():
                        tc_list, te_list, next_lp_list, next_action_list = [], [], [], []
                        for i in range(opts.num_agents):
                            na, nlp = actors[i].sample(b_next_obs_policy[i])
                            tc, te = target_critics[i](b_next_obs_target[i], na)
                            tc_list.append(tc); te_list.append(te); next_lp_list.append(nlp)
                            next_action_list.append(na.detach())
                        
                        tf = target_mixer(torch.cat(tc_list, dim=1), ctx=b_next_ctx, node_feat=node_feat_next)
                        if r4_twin_enabled:
                            # Both target branches see the SAME sampled joint action.
                            tc_list2, te_list2 = [], []
                            for i in range(opts.num_agents):
                                tc2, te2 = target_critics2[i](b_next_obs_target[i], next_action_list[i])
                                tc_list2.append(tc2); te_list2.append(te2)
                            q_next1 = tf + sum(te_list)
                            q_next2 = complete_reward_value(
                                target_mixer2, tc_list2, te_list2,
                                ctx=b_next_ctx, node_feat=node_feat_next,
                            )
                            q_next = clipped_complete_reward(q_next1, q_next2) - (
                                weighted_entropy(alpha, next_lp_list)
                                if r3_per_region_entropy else alpha * sum(next_lp_list)
                            )
                        else:
                            # Preserve legacy arithmetic/RNG for matched single-Q controls.
                            q_next = tf + sum(te_list) - (weighted_entropy(alpha, next_lp_list)
                                if r3_per_region_entropy else alpha * sum(next_lp_list))
                        q_target = b_rew.sum(1, keepdim=True) + opts.gamma * (1-b_done) * q_next
                    
                    lc_list, le_list = [], []
                    for i in range(opts.num_agents):
                        c, e = critics[i](b_obs_c[i], b_act[i])
                        lc_list.append(c); le_list.append(e)
                    
                    q_pred = mixer(torch.cat(lc_list, dim=1), ctx=b_ctx, node_feat=node_feat) + sum(le_list)
                    if r4_twin_enabled:
                        lc_list2, le_list2 = [], []
                        for i in range(opts.num_agents):
                            c2, e2 = critics2[i](b_obs_c[i], b_act[i])
                            lc_list2.append(c2); le_list2.append(e2)
                        q_pred2 = complete_reward_value(
                            mixer2, lc_list2, le_list2, ctx=b_ctx, node_feat=node_feat,
                        )
                        # Average, not sum: the shared Bus encoder receives the mean
                        # of the two full-Q TD gradients rather than twice their scale.
                        loss_q, loss_q1, loss_q2 = mean_twin_td_loss(q_pred, q_pred2, q_target)
                        r4_update_diagnostics = {
                            **twin_value_diagnostics(q_pred, q_pred2, prefix='replay_'),
                            **twin_value_diagnostics(q_next1, q_next2, prefix='target_'),
                            'loss_q1': float(loss_q1.detach().cpu().item()),
                            'loss_q2': float(loss_q2.detach().cpu().item()),
                            'td_target_mean': float(q_target.mean().cpu().item()),
                        }
                    else:
                        loss_q = F.mse_loss(q_pred, q_target)
                    epoch_critic_loss_sum += loss_q.item() # [记录]
                    
                    mixer_optim.zero_grad()
                    if r4_twin_enabled: mixer_optim2.zero_grad()
                    for opt in critic_optims: opt.zero_grad()
                    for opt in critic_optims2: opt.zero_grad()
                    for opt in enc_optims: opt.zero_grad()
                    loss_q.backward()
                    
                    if opts.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(mixer.parameters(), opts.grad_clip)
                        for c in critics:
                            torch.nn.utils.clip_grad_norm_(c.parameters(), opts.grad_clip)
                        if r4_twin_enabled:
                            torch.nn.utils.clip_grad_norm_(mixer2.parameters(), opts.grad_clip)
                            for c in critics2:
                                torch.nn.utils.clip_grad_norm_(c.parameters(), opts.grad_clip)
                        # Scheme-B global encoder is a single nn.Module, not a list
                        if bus_encoders is not None:
                            if isinstance(bus_encoders, GlobalBusGCNEncoder):
                                torch.nn.utils.clip_grad_norm_(bus_encoders.parameters(), opts.grad_clip)
                            else:
                                for e in bus_encoders:
                                    torch.nn.utils.clip_grad_norm_(e.parameters(), opts.grad_clip)
                            
                    mixer_optim.step()
                    if r4_twin_enabled: mixer_optim2.step()
                    for opt in critic_optims: opt.step()
                    for opt in critic_optims2: opt.step()
                    for opt in enc_optims: opt.step()

                    # All Actor/Cost current-state inputs and other-agent c
                    # references must come from the post-Critic parameters.
                    b_obs_a = refresh_actor_observations(
                        b_obs, bus_encoders, compute_bus_embeddings
                    )
                    if r4_twin_enabled:
                        c_reference, e_reference = replay_reward_components(critics, b_obs_a, b_act)
                        c_reference2, e_reference2 = replay_reward_components(critics2, b_obs_a, b_act)
                    else:
                        c_reference = replay_critic_reference(critics, b_obs_a, b_act)

                    if opts.safe_rl_enabled and cost_horizon_available:
                        cost_next_target_states = b_next_obs_target
                        cost_next_actions = next_action_list
                        cost_next_node_features = node_feat_next
                        cost_empirical_return = None
                        cost_bootstrap_done = None
                        cost_bootstrap_discount = None
                        if opts.cost_target_type == 'NSTEP_TD':
                            cost_next_raw = [
                                value.to(opts.device)
                                for value in controlled_cost_horizon['next_obs']
                            ]
                            cost_next_node_features = (
                                agent_node_features_from_obs_list(cost_next_raw, bus_counts=getattr(opts, 'retune_bus_counts', None), boundary_schema=getattr(opts, 'r3_boundary_schema', None))
                                if getattr(opts, 'mixer_node_feat', False)
                                else None
                            )
                            if opts.use_bus_gnn and bus_encoders is not None:
                                with torch.no_grad():
                                    cost_policy_embeddings = compute_bus_embeddings(
                                        bus_encoders, cost_next_raw, detach=True
                                    )
                                    cost_target_embeddings = compute_bus_embeddings(
                                        target_bus_encoders, cost_next_raw, detach=True
                                    )
                                cost_next_policy_states = [
                                    torch.cat([raw, embedding], dim=1)
                                    for raw, embedding in zip(
                                        cost_next_raw, cost_policy_embeddings
                                    )
                                ]
                                cost_next_target_states = [
                                    torch.cat([raw, embedding], dim=1)
                                    for raw, embedding in zip(
                                        cost_next_raw, cost_target_embeddings
                                    )
                                ]
                            else:
                                cost_next_policy_states = cost_next_raw
                                cost_next_target_states = cost_next_raw
                            with fork_device_rng(opts.device):
                                with torch.no_grad():
                                    cost_next_actions = [
                                        actor.sample(state)[0].detach()
                                        for actor, state in zip(
                                            actors, cost_next_policy_states
                                        )
                                    ]
                            cost_empirical_return = controlled_cost_horizon[
                                'empirical_cost_return'
                            ].to(opts.device)
                            cost_bootstrap_done = controlled_cost_horizon[
                                'bootstrap_done'
                            ].to(opts.device)
                            cost_bootstrap_discount = controlled_cost_horizon[
                                'bootstrap_discount'
                            ].to(opts.device)
                            cost_next_time_context = (
                                controlled_cost_horizon['next_time_context'].to(
                                    opts.device
                                )
                                if opts.cost_time_context_enabled else None
                            )
                        if opts.r2_local_cost_only:
                            cost_update = local_cost_value_update(
                                cost_critics=cost_critics,
                                target_cost_critics=target_cost_critics,
                                cost_critic_optimizers=cost_critic_optims,
                                current_states=b_obs_a,
                                next_target_states=cost_next_target_states,
                                actions=b_act,
                                next_actions=cost_next_actions,
                                safety_cost=b_safety_cost,
                                current_time_context=cost_time_context,
                                next_time_context=cost_next_time_context,
                                empirical_cost_return=cost_empirical_return,
                                bootstrap_done=cost_bootstrap_done,
                                bootstrap_discount=cost_bootstrap_discount,
                                grad_clip=opts.grad_clip,
                            )
                        else:
                            cost_update = cost_value_update(
                                cost_critics=cost_critics,
                                target_cost_critics=target_cost_critics,
                                cost_mixer=cost_mixer,
                                target_cost_mixer=target_cost_mixer,
                                cost_critic_optimizers=cost_critic_optims,
                                cost_mixer_optimizer=cost_mixer_optim,
                                current_states=b_obs_a,
                                next_target_states=cost_next_target_states,
                                actions=b_act,
                                next_actions=cost_next_actions,
                                safety_cost=b_safety_cost,
                                done=b_done,
                                gamma=opts.gamma,
                                node_features=node_feat,
                                next_node_features=cost_next_node_features,
                                current_time_context=cost_time_context,
                                next_time_context=cost_next_time_context,
                                cost_target_type=opts.cost_target_type,
                                n_step_horizon=opts.cost_n_step_horizon,
                                empirical_cost_return=cost_empirical_return,
                                bootstrap_done=cost_bootstrap_done,
                                bootstrap_discount=cost_bootstrap_discount,
                                grad_clip=opts.grad_clip,
                            )
                        total_cost_update_count += 1
                        latest_cost_update = dict(cost_update)
                        latest_cost_update['gradient_norm'] = modules_gradient_norm(
                            [*cost_critics, cost_mixer]
                        )
                        epoch_cost_critic_loss_sum += float(cost_update['loss'])
                        epoch_joint_cost_q_pred_sum += float(
                            cost_update['mean_predicted_cost_return']
                        )
                        epoch_joint_cost_q_target_sum += float(
                            cost_update['mean_target_cost_return']
                        )
                    elif opts.safe_rl_enabled:
                        total_cost_horizon_skip_count += 1
                        epoch_cost_horizon_skip_count += 1
                    
                    # --- Actor 更新 ---
                    current_log_prob_sum = 0
                    r3_current_log_prob_means = []
                    reward_actor_losses = []
                    sample_actor_gradients = bool(getattr(opts, 'retune_gradient_diagnostics', True)) and update_counts == 1
                    with frozen_evaluating_modules([
                        *critics, mixer, *critics2, mixer2, *cost_critics, cost_mixer,
                    ]):
                        for i in range(opts.num_agents):
                            curr_a, curr_lp = actors[i].sample(b_obs_a[i])
                            current_log_prob_sum += curr_lp.mean()
                            r3_current_log_prob_means.append(curr_lp.mean())
                        
                            c_new, e_new = critics[i](b_obs_a[i], curr_a)
                            c_inputs = list(c_reference)
                            c_inputs[i] = c_new
                        
                            f_val = mixer(torch.cat(c_inputs, dim=1), ctx=b_ctx, node_feat=node_feat)
                        
                            if r4_twin_enabled:
                                e_inputs = list(e_reference)
                                e_inputs[i] = e_new
                                actor_q1 = f_val + sum(e_inputs)
                                c_new2, e_new2 = critics2[i](b_obs_a[i], curr_a)
                                actor_q2 = actor_complete_reward_value(
                                    mixer2, c_reference2, e_reference2, i, c_new2, e_new2,
                                    ctx=b_ctx, node_feat=node_feat,
                                )
                                # Other-region EI terms affect branch selection even
                                # though their own action-gradient is zero for actor i.
                                loss_actor_reward = -clipped_complete_reward(actor_q1, actor_q2).mean()
                                r4_update_diagnostics.update(twin_value_diagnostics(
                                    actor_q1, actor_q2, prefix=f'actor_{i}_',
                                ))
                            else:
                                loss_actor_reward = -(f_val + e_new).mean()
                            actor_alpha = alpha_for_region(alpha, i) if r3_per_region_entropy else alpha
                            loss_actor_entropy = (actor_alpha * curr_lp).mean()
                            loss_actor_base = loss_actor_reward + loss_actor_entropy
                            if opts.r2_actor_safety_enabled:
                                with fork_device_rng(opts.device):
                                    current_cost_actions = []
                                    for j in range(opts.num_agents):
                                        if j == i:
                                            current_cost_actions.append(curr_a)
                                        else:
                                            with torch.no_grad():
                                                other_action, _ = actors[j].sample(
                                                    b_obs_a[j]
                                                )
                                            current_cost_actions.append(
                                                other_action.detach()
                                            )
                                    joint_cost_q_actor = joint_cost_for_actor(
                                        cost_critics=cost_critics,
                                        cost_mixer=cost_mixer,
                                        states=b_obs_a,
                                        current_actions=current_cost_actions,
                                        node_features=node_feat,
                                        time_context=cost_time_context,
                                    )
                                if opts.r2_fixed_penalty:
                                    constrained_objective = fixed_penalty_actor_objective(
                                        base_actor_loss=loss_actor_base,
                                        joint_cost_q=joint_cost_q_actor,
                                        eta=opts.safe_rl_r2['fixed_penalty_eta'],
                                    )
                                else:
                                    constrained_objective = constrained_actor_objective(
                                        base_actor_loss=loss_actor_base,
                                        joint_cost_q=joint_cost_q_actor,
                                        constraint=lagrangian_constraint,
                                    )
                                loss_actor = constrained_objective[
                                    'actor_total_loss'
                                ]
                                epoch_actor_base_loss_sum += float(
                                    constrained_objective['actor_base_loss']
                                    .detach().cpu().item()
                                )
                                epoch_actor_safety_penalty_sum += float(
                                    constrained_objective['actor_safety_penalty']
                                    .detach().cpu().item()
                                )
                                epoch_actor_total_loss_sum += float(
                                    constrained_objective['actor_total_loss']
                                    .detach().cpu().item()
                                )
                                epoch_joint_cost_q_actor_sum += float(
                                    constrained_objective['joint_cost_q_actor']
                                    .detach().cpu().item()
                                )
                                epoch_actor_loss_count += 1
                            else:
                                loss_actor = loss_actor_base
                        
                            if r3_config['federation_mode'] == 'proximal':
                                loss_actor = loss_actor + dynamic_actor_controller.actor_penalty(i)
                            actor_optims[i].zero_grad()
                            if sac_rf_recorder is not None and opts.r2_actor_safety_enabled and total_actor_update_count == 1:
                                safety_gradients = torch.autograd.grad(
                                    constrained_objective['actor_safety_penalty'],
                                    tuple(actors[i].parameters()), retain_graph=True, allow_unused=True,
                                )
                                safety_gradient_norm = float(np.sqrt(sum(
                                    float(torch.sum(value.detach() ** 2).cpu().item())
                                    for value in safety_gradients if value is not None
                                )))
                                engineering_writer.append({
                                    'event': 'sac_rf_cost_to_actor_gradient',
                                    'global_step': int(total_steps), 'actor': i,
                                    'gradient_norm': safety_gradient_norm,
                                    'budget': opts.development_constraint_budget,
                                    'budget_modified_for_test': False,
                                })
                            if opts.safe_rl_goal04e.get('lagrangian_smoke', False):
                                safety_gradients = torch.autograd.grad(
                                    constrained_objective['actor_safety_penalty'],
                                    tuple(actors[i].parameters()),
                                    retain_graph=True,
                                    allow_unused=True,
                                )
                                safety_gradient_squared = sum(
                                    float(torch.sum(value.detach() ** 2).cpu().item())
                                    for value in safety_gradients
                                    if value is not None
                                )
                                goal04e_smoke_safety_gradient_norms.append(
                                    float(np.sqrt(safety_gradient_squared))
                                )
                            if sample_actor_gradients:
                                actor_gradient_stats = actor_gradient_statistics(
                                    actors[i], reward_q_loss=loss_actor_reward,
                                    entropy_loss=loss_actor_entropy,
                                    safety_loss=(
                                        constrained_objective['actor_safety_penalty']
                                        if opts.r2_actor_safety_enabled else None
                                    ), actions=curr_a,
                                )
                                actor_parameters_before = [
                                    parameter.detach().clone() for parameter in actors[i].parameters()
                                ]
                            loss_actor.backward()
                            if opts.grad_clip > 0:
                                torch.nn.utils.clip_grad_norm_(actors[i].parameters(), opts.grad_clip)
                            actor_optims[i].step()
                            if sample_actor_gradients:
                                actor_gradient_stats['parameter_update_norm'] = parameter_update_norm(
                                    actor_parameters_before, actors[i].parameters()
                                )
                                append_actor_gradient_record(actor_gradient_trace_path, {
                                    'schema_version': 1, 'event': 'actor_loss_component_gradients',
                                    'epoch': int(epoch + 1), 'global_step': int(total_steps),
                                    'actor_update_count': int(total_actor_update_count), 'actor': i,
                                    'sampling': 'first_optimizer_update_in_epoch',
                                    'gradient_semantics': 'minimized_loss_before_global_norm_clip',
                                    'alpha': float(actor_alpha.cpu().item()),
                                    'actor_learning_rate': float(actor_optims[i].param_groups[0]['lr']),
                                    'safety_multiplier': (
                                        float(lagrangian_constraint.lambda_value().detach().cpu().item())
                                        if opts.lagrangian_constrained else (
                                            float(opts.safe_rl_r2['fixed_penalty_eta'])
                                            if opts.r2_fixed_penalty else 0.0
                                        )
                                    ),
                                    'statistics': actor_gradient_stats,
                                }, tb_logger)
                            reward_actor_losses.append(float(loss_actor.detach().cpu().item()))

                    if opts.lagrangian_constrained:
                        dual_batch_metadata = {
                            'dual_sampling_semantics': (
                                opts.safe_rl_dual_sampling_semantics
                            )
                        }
                        with deterministic_modules([*cost_critics, cost_mixer]):
                            predicted_joint_cost_for_lambda = None
                            if (
                                opts.safe_rl_dual_sampling_semantics
                                == DUAL_SAMPLING_COMPLETE_EPISODE_START
                            ):
                                try:
                                    (
                                        predicted_joint_cost_for_lambda,
                                        dual_batch_metadata,
                                    ) = episode_start_dual_prediction(
                                        buffer=buffer,
                                        batch_size=opts.batch_size,
                                        opts=opts,
                                        actors=actors,
                                        bus_encoders=bus_encoders,
                                        cost_critics=cost_critics,
                                        cost_mixer=cost_mixer,
                                    )
                                except CompleteEpisodeStartUnavailable:
                                    total_dual_episode_start_skip_count += 1
                                    epoch_dual_episode_start_skip_count += 1
                            else:
                                with fork_device_rng(opts.device):
                                    with torch.no_grad():
                                        dual_actions = [
                                            actors[j].sample(b_obs_a[j])[0].detach()
                                            for j in range(opts.num_agents)
                                        ]
                                        predicted_joint_cost_for_lambda = (
                                            joint_cost_for_actor(
                                                cost_critics=cost_critics,
                                                cost_mixer=cost_mixer,
                                                states=b_obs_a,
                                                current_actions=dual_actions,
                                                node_features=node_feat,
                                                time_context=cost_time_context,
                                            )
                                        )
                        if predicted_joint_cost_for_lambda is not None:
                            dual_result = lagrangian_constraint.dual_step(
                                predicted_joint_cost_for_lambda,
                                lambda_optim,
                            )
                            total_dual_update_count += 1
                            latest_dual_result = {
                                **dict(dual_result),
                                **dual_batch_metadata,
                            }
                            epoch_dual_update_count += 1
                            epoch_dual_loss_sum += float(
                                dual_result['dual_loss']
                            )
                            epoch_constraint_residual_sum += float(
                                dual_result['constraint_residual']
                            )
                            epoch_predicted_joint_cost_for_lambda_sum += float(
                                dual_result['predicted_joint_cost_return']
                            )

                    if (
                        engineering_writer is not None
                        and opts.safe_rl_enabled
                        and latest_cost_update
                    ):
                        engineering_writer.append({
                            'event': 'optimization_update',
                            'cell_id': opts.exp_tag,
                            'epoch': int(epoch + 1),
                            'global_step': int(total_steps),
                            'actor_update_count': int(total_actor_update_count),
                            'cost_update_count': int(total_cost_update_count),
                            'cost_critic_loss': float(latest_cost_update['loss']),
                            'cost_q_pred': tensor_statistics(
                                latest_cost_update['joint_cost_q_pred']
                            ),
                            'cost_q_target': tensor_statistics(
                                latest_cost_update['joint_cost_q_target']
                            ),
                            'cost_gradient_norm': float(
                                latest_cost_update['gradient_norm']
                            ),
                            'cost_parameters_finite': modules_parameters_finite(
                                [*cost_critics, cost_mixer]
                            ),
                            'lambda_value_before': latest_dual_result.get(
                                'lambda_value_before'
                            ),
                            'lambda_value': latest_dual_result.get('lambda_value'),
                            'lambda_rho': latest_dual_result.get('lambda_rho'),
                            'predicted_joint_cost_return': latest_dual_result.get(
                                'predicted_joint_cost_return'
                            ),
                            'development_constraint_budget': (
                                opts.development_constraint_budget
                            ),
                            'constraint_residual': latest_dual_result.get(
                                'constraint_residual'
                            ),
                            'dual_loss': latest_dual_result.get('dual_loss'),
                            'dual_sampling_semantics': (
                                opts.safe_rl_dual_sampling_semantics
                            ),
                            'dual_episode_start_unique_episode_count': (
                                latest_dual_result.get('unique_episode_count')
                            ),
                            'dual_episode_start_skip_count': int(
                                total_dual_episode_start_skip_count
                            ),
                            'actor_base_loss': (
                                None if not opts.r2_actor_safety_enabled else float(
                                    constrained_objective['actor_base_loss']
                                    .detach().cpu().item()
                                )
                            ),
                            'actor_safety_penalty': (
                                None if not opts.r2_actor_safety_enabled else float(
                                    constrained_objective['actor_safety_penalty']
                                    .detach().cpu().item()
                                )
                            ),
                            'actor_total_loss': (
                                None if not opts.r2_actor_safety_enabled else float(
                                    constrained_objective['actor_total_loss']
                                    .detach().cpu().item()
                                )
                            ),
                        })
                        
                    # --- Alpha 更新 ---
                    if opts.auto_alpha:
                        avg_log_prob = current_log_prob_sum / opts.num_agents
                        alpha_loss = (temperature_loss(log_alpha, r3_current_log_prob_means, target_entropy)
                                      if r3_per_region_entropy else
                                      -(log_alpha * (avg_log_prob.detach() + target_entropy)).mean())
                        alpha_optim.zero_grad()
                        alpha_loss.backward()
                        alpha_optim.step()
                        clamp_log_alpha_(
                            log_alpha, getattr(opts, 'retune_alpha_min', LEGACY_ALPHA_MIN)
                        )

                    if reward_update_writer is not None:
                        if reward_first_update_before is not None:
                            reward_first_update_after = {
                                'actor': modules_state_sha256(actors),
                                'critic': modules_state_sha256(critics),
                                'mixer': modules_state_sha256([mixer]),
                            }
                            reward_first_update_valid = (
                                all(reward_first_update_before[key] != value
                                    for key, value in reward_first_update_after.items())
                                and modules_parameters_finite([*actors, *critics, mixer])
                                and np.isfinite(float(loss_q.detach().cpu().item()))
                                and np.isfinite(np.asarray(reward_actor_losses)).all()
                            )
                            acceptance = {
                                'event': 'first_update_acceptance',
                                'status': 'PASS' if reward_first_update_valid else 'FAIL',
                                'cell_id': opts.reward_cell_id,
                                'case': opts.case_name,
                                'global_step': int(total_steps),
                                'scheduler_epochs': int(opts.epochs),
                                'before': reward_first_update_before,
                                'after': reward_first_update_after,
                                'critic_loss': float(loss_q.detach().cpu().item()),
                                'actor_losses': reward_actor_losses,
                            }
                            reward_update_writer.append(acceptance)
                            reward_update_writer.flush()
                            with Path(opts.reward_update_trace).with_name(
                                'first_update_acceptance.json'
                            ).open('x', encoding='utf-8') as acceptance_file:
                                json.dump(acceptance, acceptance_file, indent=2)
                            if not reward_first_update_valid:
                                raise RuntimeError('Reward first SAC update acceptance failed')
                        reward_update_writer.append({
                            'event': 'optimizer_update',
                            'cell_id': opts.reward_cell_id,
                            'case': opts.case_name,
                            'seed': int(opts.seed),
                            'epoch': int(epoch + 1),
                            'step_in_epoch': int(t + 1),
                            'global_step': int(total_steps),
                            'update_index': int(total_actor_update_count),
                            'critic_loss': float(loss_q.detach().cpu().item()),
                            'actor_loss_by_agent': reward_actor_losses,
                            'actor_loss_mean': float(np.mean(reward_actor_losses)),
                            'actor_gradient_norm': float(modules_gradient_norm(actors)),
                            'critic_gradient_norm': float(modules_gradient_norm([*critics, mixer])),
                            'alpha': float(log_alpha.exp().detach().mean().cpu().item()) if opts.auto_alpha else float(opts.init_alpha),
                        })

                    # Soft Update
                    for i in range(opts.num_agents):
                        soft_update(target_critics[i], critics[i], opts.tau)
                    soft_update(target_mixer, mixer, opts.tau)
                    if r4_twin_enabled:
                        for i in range(opts.num_agents):
                            soft_update(target_critics2[i], critics2[i], opts.tau)
                        soft_update(target_mixer2, mixer2, opts.tau)
                        for key, value in r4_update_diagnostics.items():
                            r4_epoch_diagnostic_sums[key] = r4_epoch_diagnostic_sums.get(key, 0.0) + value
                        if total_actor_update_count == 1:
                            with r4_reward_diagnostic_path.open('a', encoding='utf-8') as stream:
                                stream.write(json.dumps({
                                    'event': 'first_twin_update', 'global_step': int(total_steps),
                                    'reward_critic_mode': r4_reward_mode,
                                    'critic1_updated': modules_state_sha256(critics) != r4_initial_identity['initial_critic_sha256'],
                                    'critic2_updated': modules_state_sha256(critics2) != r4_initial_identity['initial_critic2_sha256'],
                                    'mixer1_updated': modules_state_sha256([mixer]) != r4_initial_identity['initial_mixer_sha256'],
                                    'mixer2_updated': modules_state_sha256([mixer2]) != r4_initial_identity['initial_mixer2_sha256'],
                                    'parameters_finite': modules_parameters_finite([*critics, mixer, *critics2, mixer2]),
                                    **r4_update_diagnostics,
                                }) + '\n')
                    if opts.safe_rl_enabled:
                        for i in range(opts.num_agents):
                            soft_update(
                                target_cost_critics[i],
                                cost_critics[i],
                                opts.tau,
                            )
                        soft_update(target_cost_mixer, cost_mixer, opts.tau)
                    if target_bus_encoders is not None and bus_encoders is not None:
                        if isinstance(bus_encoders, GlobalBusGCNEncoder):
                            soft_update(target_bus_encoders, bus_encoders, opts.tau)
                        else:
                            for te, e in zip(target_bus_encoders, bus_encoders):
                                soft_update(te, e, opts.tau)

            if sac_rf_recorder is not None and sac_rf_recorder.should_stop(total_steps) and t + 1 < opts.steps_per_epoch:
                sac_rf_recorder.finish_engineering(total_steps, epoch)
                tb_logger.close()
                return

        dynamic_trace = None
        if dynamic_actor_controller is not None:
            dynamic_actor_controller.mark_epoch_complete(epoch=epoch + 1)
        
        # Scheduler
        if opts.reward_config.mode == 'RPHI' and reward_episode_d_phi:
            raise RuntimeError(
                'BLOCKED_TERMINAL_CONTRACT: epoch reset would discard a partial '
                'post-PF episode without the unchanged Bellman done mask'
            )
        for sched in actor_schedulers: sched.step()
        for sched in critic_schedulers: sched.step()
        for sched in critic_schedulers2: sched.step()
        for sched in enc_schedulers: sched.step()
        mixer_scheduler.step()
        if r4_twin_enabled: mixer_scheduler2.step()
        for sched in cost_critic_schedulers: sched.step()
        if cost_mixer_scheduler is not None: cost_mixer_scheduler.step()
        if opts.auto_alpha: alpha_scheduler.step()
        
        # Logging
        avg_loss_mw = epoch_loss_sum / opts.steps_per_epoch
        if len(finished_ep_rewards) > 0:
            avg_ep_reward = np.mean(finished_ep_rewards)
            avg_ep_base_reward = np.mean(finished_ep_base_rewards)
        else:
            avg_ep_reward = current_ep_reward
            avg_ep_base_reward = current_ep_base_reward
            
        avg_critic_loss = epoch_critic_loss_sum / update_counts if update_counts > 0 else 0.0
        current_alpha_val = log_alpha.exp().mean().item() if opts.auto_alpha else opts.init_alpha

        # [全面对齐 Tag]
        tb_logger.add_scalar('train/loss_mw', avg_loss_mw, epoch)
        tb_logger.add_scalar('train/epoch_reward', avg_ep_reward, epoch)
        if opts.reward_dev_enabled:
            tb_logger.add_scalar('reward_dev/base_epoch_reward', avg_ep_base_reward, epoch)
            tb_logger.add_scalar('reward_dev/training_epoch_reward', avg_ep_reward, epoch)
            tb_logger.add_scalar('reward_dev/actor_update_count', total_actor_update_count, epoch)
        tb_logger.add_scalar('train/v_viol_lin_mean', epoch_vviol_lin_sum / opts.steps_per_epoch, epoch)
        tb_logger.add_scalar('train/v_viol_sq_mean', epoch_vviol_sq_sum / opts.steps_per_epoch, epoch)
        tb_logger.add_scalar('train/n_components_mean', epoch_ncomp_sum / opts.steps_per_epoch, epoch)
        tb_logger.add_scalar('train/alpha', current_alpha_val, epoch)
        if r3_per_region_entropy:
            for index, region_alpha in enumerate(log_alpha.detach().exp().cpu().tolist()):
                tb_logger.add_scalar(f'train/alpha_region_{index}', region_alpha, epoch)
        tb_logger.add_scalar('train/mixer_gat_scale', float(getattr(mixer, 'gat_scale', torch.tensor(1.0)).item()), epoch)
        if epoch_gate_mean_cnt > 0:
            tb_logger.add_scalar('train/mixer_gate_mean', epoch_gate_mean_sum / float(epoch_gate_mean_cnt), epoch)
        tb_logger.add_scalar('train/actor_lr', actor_schedulers[0].get_last_lr()[0], epoch)
        tb_logger.add_scalar('train/critic_lr', mixer_scheduler.get_last_lr()[0], epoch) # [找回LR]
        tb_logger.add_scalar('train/loss_critic', avg_critic_loss, epoch) # [新增CriticLoss]
        if r4_twin_enabled:
            r4_epoch_diagnostics = {
                key: value / max(update_counts, 1)
                for key, value in r4_epoch_diagnostic_sums.items()
            }
            for key, value in r4_epoch_diagnostics.items():
                tb_logger.add_scalar(f'round4/twinq/{key}', value, epoch)
            with r4_reward_diagnostic_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({
                    'event': 'epoch_summary', 'epoch': int(epoch + 1),
                    'global_step': int(total_steps), 'update_count': int(update_counts),
                    'reward_critic_mode': r4_reward_mode,
                    'critic2_learning_rates': [
                        float(scheduler.get_last_lr()[0]) for scheduler in critic_schedulers2
                    ],
                    'mixer2_learning_rates': [
                        float(rate) for rate in mixer_scheduler2.get_last_lr()
                    ],
                    **r4_epoch_diagnostics,
                }) + '\n')
        if opts.safe_rl_enabled:
            safe_update_denominator = max(update_counts, 1)
            tb_logger.add_scalar(
                'safe_rl/realized_safety_cost_mean',
                epoch_realized_safety_cost_sum / opts.steps_per_epoch,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/realized_safety_cost',
                epoch_realized_safety_cost_sum / opts.steps_per_epoch,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/cost_critic_loss',
                epoch_cost_critic_loss_sum / safe_update_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/joint_cost_q_pred',
                epoch_joint_cost_q_pred_sum / safe_update_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/joint_cost_q_target',
                epoch_joint_cost_q_target_sum / safe_update_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/pf_failure_safety_cost_count',
                epoch_pf_failure_safety_cost_count,
                epoch,
            )
        if opts.lagrangian_constrained:
            actor_denominator = max(epoch_actor_loss_count, 1)
            dual_denominator = max(epoch_dual_update_count, 1)
            tb_logger.add_scalar(
                'safe_rl/lambda_value',
                lagrangian_constraint.lambda_value().detach().cpu().item(),
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/lambda_rho',
                lagrangian_constraint.rho.detach().cpu().item(),
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/constraint_budget',
                opts.development_constraint_budget,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/predicted_joint_cost_return',
                epoch_predicted_joint_cost_for_lambda_sum / dual_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/constraint_residual',
                epoch_constraint_residual_sum / dual_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/dual_loss',
                epoch_dual_loss_sum / dual_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/dual_episode_start_skip_count',
                epoch_dual_episode_start_skip_count,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/actor_reward_loss',
                epoch_actor_base_loss_sum / actor_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/actor_base_loss',
                epoch_actor_base_loss_sum / actor_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/actor_safety_term',
                epoch_actor_safety_penalty_sum / actor_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/actor_safety_penalty',
                epoch_actor_safety_penalty_sum / actor_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/actor_total_loss',
                epoch_actor_total_loss_sum / actor_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/joint_cost_q_actor',
                epoch_joint_cost_q_actor_sum / actor_denominator,
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/dual_update_count',
                total_dual_update_count,
                epoch,
            )
        if opts.r2_fixed_penalty:
            actor_denominator = max(epoch_actor_loss_count, 1)
            tb_logger.add_scalar(
                'safe_rl/fixed_penalty_eta',
                opts.safe_rl_r2['fixed_penalty_eta'],
                epoch,
            )
            tb_logger.add_scalar(
                'safe_rl/actor_safety_penalty',
                epoch_actor_safety_penalty_sum / actor_denominator,
                epoch,
            )
            
        tb_logger.flush()
        if reward_transition_writer is not None:
            reward_transition_writer.flush()
        if reward_update_writer is not None:
            reward_update_writer.flush()
            reward_progress = {
                'cell_id': opts.reward_cell_id, 'epoch': int(epoch + 1),
                'global_step': int(total_steps),
                'actor_update_count': int(total_actor_update_count),
                'timestamp_unix': time.time(),
            }
            progress_path = Path(opts.reward_update_trace).with_name('progress.json')
            progress_tmp = progress_path.with_suffix('.json.tmp')
            progress_tmp.write_text(json.dumps(reward_progress), encoding='utf-8')
            os.replace(progress_tmp, progress_path)
        
        status_msg = "WARMUP" if total_steps < opts.start_steps else "TRAIN"
        print(
            f"Epoch {epoch} [{status_msg}]: RewardSum {avg_ep_reward:.2f} | Reward/Step {avg_ep_reward/opts.steps_per_epoch:.2f}, "
            f"Loss {avg_loss_mw:.4f} MW, Alpha {current_alpha_val:.3f}"
        )
        
        if dynamic_actor_controller is not None:
            dynamic_trace = dynamic_actor_controller.aggregate(
                epoch=epoch + 1,
                trace_context={
                    'seed': int(getattr(opts, 'seed', 0)),
                    'partition_seed': int(getattr(opts, 'partition_seed', 0)),
                    'topology_seed': int(getattr(opts, 'topology_seed', 0)),
                    'topology_mode': str(
                        getattr(opts, 'topology_mode', 'static')
                    ),
                    'attempt_id': str(getattr(opts, 'attempt_id', '')),
                    'protocol_id': str(getattr(opts, 'protocol_id', '')),
                    'protocol_hash': str(getattr(opts, 'protocol_hash', '')),
                    'code_hash': str(getattr(opts, 'code_hash', '')),
                    'pid': int(os.getpid()),
                     'actor_update_count': int(total_actor_update_count),
                     'runtime_guard_status': str(
                         getattr(
                             opts,
                             'dynamic_actor_runtime_origin',
                             {},
                         ).get('status', '')
                     ),
                     'runtime_module_origins': dict(
                         getattr(
                             opts,
                             'dynamic_actor_runtime_origin',
                             {},
                         ).get('module_files', {})
                     ),
                     'command': [
                         sys.executable,
                         str(Path(__file__).resolve()),
                         *sys.argv[1:],
                     ],
                 },
             )
            if dynamic_trace is not None and str(
                getattr(opts, 'fed_trace_path', '')
            ).strip():
                append_federation_trace(
                    str(opts.fed_trace_path),
                    dynamic_trace,
                )

        completed_epoch = int(epoch + 1)
        if (
            opts.safe_rl_cost_diagnostic_enabled
            and completed_epoch in opts.safe_rl_cost_diagnostic['checkpoint_epochs']
        ):
            goal04b_summary, component_rows = evaluate_calibration_dataset(
                dataset=goal04b_dataset,
                epoch=completed_epoch,
                actors=actors,
                bus_encoders=bus_encoders,
                target_bus_encoders=target_bus_encoders,
                cost_critics=cost_critics,
                target_cost_critics=target_cost_critics,
                cost_mixer=cost_mixer,
                target_cost_mixer=target_cost_mixer,
                device=opts.device,
                gamma=opts.gamma,
                compute_embeddings=compute_bus_embeddings,
                node_feature_builder=lambda observations: agent_node_features_from_obs_list(
                    observations, bus_counts=opts.retune_bus_counts,
                    boundary_schema=getattr(opts, 'r3_boundary_schema', None)
                ),
                time_context_enabled=opts.cost_time_context_enabled,
                episode_length=opts.profile_horizon,
                cost_target_type=opts.cost_target_type,
                n_step_horizon=opts.cost_n_step_horizon,
            )
            goal04b_summary.update({
                'training_cost_critic_loss': float(
                    epoch_cost_critic_loss_sum / max(update_counts, 1)
                ),
                'epoch_cost_update_count': int(update_counts),
                'total_cost_update_count': int(total_cost_update_count),
                'epoch_cost_horizon_skip_count': int(epoch_cost_horizon_skip_count),
                'total_cost_horizon_skip_count': int(total_cost_horizon_skip_count),
                'target_update_tau': float(opts.tau),
                'target_update_frequency': 'EVERY_OPTIMIZATION_UPDATE',
                'calibration_dataset_sha256': goal04b_dataset_sha256,
                'diagnostic_protocol_id': opts.safe_rl_cost_diagnostic['protocol_id'],
                'diagnostic_protocol_hash': opts.safe_rl_cost_diagnostic['protocol_hash'],
                'cost_value_architecture': opts.cost_value_architecture,
                'cost_value_identity': opts.safe_rl_cost_diagnostic.get(
                    'cost_value_identity', 'TIME_BLIND_1STEP'
                ),
                'time_context_enabled': opts.cost_time_context_enabled,
                'time_context_definition': opts.cost_time_context_definition,
                'cost_target_type': opts.cost_target_type,
                'n_step_horizon': opts.cost_n_step_horizon,
                'development_only': True,
                'formal_science': False,
            })
            goal04b_learning_curve.append(goal04b_summary)
            goal04b_component_rows[completed_epoch] = component_rows
            diagnostic_root = Path(opts.safe_rl_cost_diagnostic['output_root'])
            write_csv_no_overwrite(
                diagnostic_root / 'checkpoint_samples'
                / f'epoch_{completed_epoch:03d}.csv',
                component_rows,
            )
            diagnostic_checkpoint = diagnostic_root / 'checkpoints' / (
                f'cost_model_epoch_{completed_epoch:03d}.pth'
            )
            if diagnostic_checkpoint.exists():
                raise FileExistsError(diagnostic_checkpoint)
            diagnostic_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            diagnostic_payload = {
                **build_cost_critic_checkpoint_state(
                    cost_critics,
                    target_cost_critics,
                    cost_mixer,
                    target_cost_mixer,
                    cost_critic_optims,
                    cost_mixer_optim,
                    cost_update_count=total_cost_update_count,
                    cost_target_type=opts.cost_target_type,
                    n_step_horizon=opts.cost_n_step_horizon,
                ),
                'bus_encoders': (
                    bus_encoders.state_dict()
                    if isinstance(bus_encoders, GlobalBusGCNEncoder)
                    else [item.state_dict() for item in bus_encoders]
                ),
                'target_bus_encoders': (
                    target_bus_encoders.state_dict()
                    if isinstance(target_bus_encoders, GlobalBusGCNEncoder)
                    else [item.state_dict() for item in target_bus_encoders]
                ),
                'metadata': {
                    'goal': 'SAFE_RL_GOAL_04B_COST_MODEL_DIAGNOSIS_AND_RECOVERY',
                    'status': 'DEVELOPMENT_DIAGNOSTIC_ONLY_NOT_FORMAL_SCIENCE',
                    'epoch': completed_epoch,
                    'seed': int(opts.seed),
                    'calibration_seed': int(opts.safe_rl_cost_diagnostic['calibration_seed']),
                    'calibration_dataset_sha256': goal04b_dataset_sha256,
                    'diagnostic_protocol_id': opts.safe_rl_cost_diagnostic['protocol_id'],
                    'diagnostic_protocol_hash': opts.safe_rl_cost_diagnostic['protocol_hash'],
                    'cost_value_architecture': opts.cost_value_architecture,
                    'cost_value_identity': opts.safe_rl_cost_diagnostic.get(
                        'cost_value_identity', 'TIME_BLIND_1STEP'
                    ),
                    'time_context_enabled': opts.cost_time_context_enabled,
                    'time_context_definition': opts.cost_time_context_definition,
                    'cost_target_type': opts.cost_target_type,
                    'n_step_horizon': opts.cost_n_step_horizon,
                    'source_identity': str(opts.code_hash),
                    'formal_d_selected': False,
                    'formal_d_value': None,
                    'formal_seeds_selected': False,
                    'formal_training': False,
                    'architecture_changed': False,
                },
            }
            atomic_torch_save(diagnostic_payload, diagnostic_checkpoint)

        if engineering_writer is not None:
            actor_denominator = max(epoch_actor_loss_count, 1)
            dual_denominator = max(epoch_dual_update_count, 1)
            engineering_writer.append({
                'event': 'epoch_summary',
                'cell_id': opts.exp_tag,
                'epoch': int(epoch + 1),
                'global_step': int(total_steps),
                'actor_update_count': int(total_actor_update_count),
                'cost_update_count': int(total_cost_update_count),
                'dual_update_count': int(total_dual_update_count),
                'reward_critic_loss': float(avg_critic_loss),
                'cost_critic_loss': float(
                    epoch_cost_critic_loss_sum / max(update_counts, 1)
                ),
                'predicted_joint_cost_return': (
                    None if not opts.lagrangian_constrained else float(
                        epoch_predicted_joint_cost_for_lambda_sum / dual_denominator
                    )
                ),
                'development_constraint_budget': opts.development_constraint_budget,
                'constraint_residual': (
                    None if not opts.lagrangian_constrained else float(
                        epoch_constraint_residual_sum / dual_denominator
                    )
                ),
                'dual_loss': (
                    None if not opts.lagrangian_constrained else float(
                        epoch_dual_loss_sum / dual_denominator
                    )
                ),
                'lambda_value': (
                    float(opts.safe_rl_r2['fixed_penalty_eta'])
                    if opts.r2_fixed_penalty
                    else None if not opts.lagrangian_constrained else float(
                        lagrangian_constraint.lambda_value().detach().cpu().item()
                    )
                ),
                'lambda_rho': (
                    None if not opts.lagrangian_constrained else float(
                        lagrangian_constraint.rho.detach().cpu().item()
                    )
                ),
                'lambda_value_before_last_update': (
                    float(opts.safe_rl_r2['fixed_penalty_eta'])
                    if opts.r2_fixed_penalty
                    else latest_dual_result.get('lambda_value_before')
                ),
                'actor_base_loss': (
                    None if not opts.r2_actor_safety_enabled else float(
                        epoch_actor_base_loss_sum / actor_denominator
                    )
                ),
                'actor_safety_penalty': (
                    None if not opts.r2_actor_safety_enabled else float(
                        epoch_actor_safety_penalty_sum / actor_denominator
                    )
                ),
                'actor_total_loss': (
                    None if not opts.r2_actor_safety_enabled else float(
                        epoch_actor_total_loss_sum / actor_denominator
                    )
                ),
                'cost_q_pred_mean': latest_cost_update.get(
                    'mean_predicted_cost_return'
                ),
                'cost_q_target_mean': latest_cost_update.get(
                    'mean_target_cost_return'
                ),
                'cost_gradient_norm': latest_cost_update.get('gradient_norm'),
                'actors_parameters_finite': modules_parameters_finite(actors),
                'reward_critics_parameters_finite': modules_parameters_finite(critics),
                'reward_mixer_parameters_finite': modules_parameters_finite([mixer]),
                'reward_critic_mode': r4_reward_mode,
                'reward_critics2_parameters_finite': (
                    modules_parameters_finite(critics2) if r4_twin_enabled else None
                ),
                'reward_mixer2_parameters_finite': (
                    modules_parameters_finite([mixer2]) if r4_twin_enabled else None
                ),
                'bus_gnn_parameters_finite': modules_parameters_finite(
                    [bus_encoders] if isinstance(bus_encoders, GlobalBusGCNEncoder)
                    else list(bus_encoders or [])
                ),
                'cost_parameters_finite': (
                    None if not opts.safe_rl_enabled else modules_parameters_finite(
                        [*cost_critics, cost_mixer]
                    )
                ),
                'federation_event': dynamic_trace,
            })

        # =============== Legacy topology-weighted federation ===============
        if (
            dynamic_actor_controller is None
            and opts.fed_mode != 'none'
            and opts.fed_round_every > 0
            and ((epoch + 1) % opts.fed_round_every == 0)
        ):
            be = _base_env(env)
            if bool(getattr(opts, 'fed_use_base_topology', True)) and hasattr(be, 'net_orig'):
                net_for_w = be.net_orig
            else:
                net_for_w = be.net
            with torch.no_grad():
                topology_weights = get_agent_adjacency(
                    net_for_w,
                    be.areas,
                    device='cpu',
                    mode=opts.adj_mode,
                )
                W = build_federation_weight_matrix(
                    opts,
                    net_for_w,
                    be.areas,
                    topology_weights,
                )

            actor_exclude = ('l1.', 'mean_layer.', 'log_std_layer.')
            critic_exclude = ('l1.', 'c_head.', 'e_head.')
            actor_before = capture_floating_state(
                actors,
                exclude_prefixes=actor_exclude,
            )
            critic_before = capture_floating_state(
                critics,
                exclude_prefixes=critic_exclude,
            )

            # bus encoder:
            # - global shared encoder (Scheme-B): already shared, no per-agent mixing needed
            # - local encoders (legacy): mix parameters across agents, keep adjacency buffers intact
            if bus_encoders is not None and (not isinstance(bus_encoders, GlobalBusGCNEncoder)):
                topology_weighted_mix(
                    bus_encoders, W, alpha=float(opts.fed_alpha),
                    exclude_keys=('adj_norm',),
                )

            # actor/critic: only mix shared hidden layers (exclude input layer and heads)
            apply_fed_mix_scope(
                actors,
                critics,
                W,
                alpha=float(opts.fed_alpha),
                fed_mix_scope=str(
                    getattr(opts, 'fed_mix_scope', 'shared_actor_and_critic')
                ),
                actor_exclude_prefixes=actor_exclude,
                critic_exclude_prefixes=critic_exclude,
            )

            if str(getattr(opts, 'fed_trace_path', '')).strip():
                W_trace = W.detach().float().cpu()
                W_trace = W_trace / (W_trace.sum(dim=1, keepdim=True) + 1e-8)
                diagonal = torch.diagonal(W_trace)
                neighbor_mass = float(opts.fed_alpha) * (1.0 - diagonal)
                append_federation_trace(
                    str(opts.fed_trace_path),
                    {
                        'schema_version': 1,
                        'epoch': int(epoch) + 1,
                        'seed': int(getattr(opts, 'seed', 0)),
                        'partition_seed': int(getattr(opts, 'partition_seed', 0)),
                        'topology_seed': int(getattr(opts, 'topology_seed', 0)),
                        'topology_mode': str(getattr(opts, 'topology_mode', 'static')),
                        **federation_identity_metadata(opts),
                        'actor_update_count': int(total_actor_update_count),
                        'weight_matrix': W_trace.tolist(),
                        'effective_self_coefficient': (1.0 - neighbor_mass).tolist(),
                        'neighbor_mass': neighbor_mass.tolist(),
                        'actor_drift': measure_parameter_drift(
                            actor_before,
                            actors,
                            exclude_prefixes=actor_exclude,
                        ),
                        'critic_drift': measure_parameter_drift(
                            critic_before,
                            critics,
                            exclude_prefixes=critic_exclude,
                        ),
                        'bus_encoder_mix': (
                            'global_shared_no_per_agent_mix'
                            if isinstance(bus_encoders, GlobalBusGCNEncoder)
                            else 'local_encoder_mix'
                        ),
                        'attempt_id': str(getattr(opts, 'attempt_id', '')),
                        'protocol_id': str(getattr(opts, 'protocol_id', '')),
                        'protocol_hash': str(getattr(opts, 'protocol_hash', '')),
                        'code_hash': str(getattr(opts, 'code_hash', '')),
                    },
                )

            # sync targets after aggregation
            if str(getattr(opts, 'fed_mix_scope', 'shared_actor_and_critic')) == 'shared_actor_and_critic':
                for tc, c in zip(target_critics, critics):
                    hard_update(tc, c)
            if target_bus_encoders is not None and bus_encoders is not None:
                if isinstance(bus_encoders, GlobalBusGCNEncoder):
                    target_bus_encoders.load_state_dict(bus_encoders.state_dict(), strict=False)
                else:
                    for te, e in zip(target_bus_encoders, bus_encoders):
                        te.load_state_dict(e.state_dict(), strict=False)

            # clear optimizer momentum to avoid stale states after parameter jumps
            reset_optimizers_state(actor_optims)
            if str(getattr(opts, 'fed_mix_scope', 'shared_actor_and_critic')) == 'shared_actor_and_critic':
                reset_optimizers_state(critic_optims)
                reset_optimizers_state([mixer_optim])
            if bus_encoders is not None and (not isinstance(bus_encoders, GlobalBusGCNEncoder)):
                reset_optimizers_state(enc_optims)

        if sac_rf_recorder is not None:
            sac_rf_recorder.epoch_end(epoch + 1, total_steps)
            if sac_rf_recorder.should_stop(total_steps):
                sac_rf_recorder.finish_engineering(total_steps, epoch + 1)
                tb_logger.close()
                return

        formal_final_evaluation = (
            opts.safe_rl_formal_enabled and epoch + 1 == opts.epochs
        )
        development_evaluation = (
            sac_rf_recorder is None and not opts.safe_rl_formal_enabled
            and (
                epoch % opts.val_interval == 0
                or (opts.reward_dev_enabled and epoch + 1 == opts.epochs)
            )
        )
        if formal_final_evaluation or development_evaluation:
            with (
                preserve_global_rng_state() if opts.reward_dev_enabled else nullcontext()
            ), (
                fork_device_rng(opts.device) if opts.reward_dev_enabled else nullcontext()
            ):
                val_ret = validate(val_env, actors, bus_encoders, opts, epoch, tb_logger)
            print(
                f"  --> Validation: Sum {val_ret:.2f} | PerStep {val_ret/opts.steps_per_epoch:.2f} (Best: {best_ret:.2f})"
            )
            
            validation_improved = val_ret > best_ret
            if validation_improved:
                best_ret = val_ret
                best_validation_epoch = int(epoch)
            reward_final_epoch = bool(
                opts.reward_dev_enabled and epoch + 1 == opts.epochs
            )
            if (
                validation_improved
                or opts.safe_rl_goal04a_enabled
                or opts.safe_rl_r2_enabled
                or reward_final_epoch
            ):
                completed_epochs = int(epoch) + 1
                save_dict = {
                    'checkpoint_schema_version': CHECKPOINT_SCHEMA_VERSION,
                    'mixer': mixer.state_dict(),
                    'actors': [a.state_dict() for a in actors],
                    'metadata': {
                        'checkpoint_schema_version': CHECKPOINT_SCHEMA_VERSION,
                        'r4_reward_critic': dict(r4_initial_identity),
                        'training_complete': False,
                        **(device_metadata(opts.device) if opts.portable_device_runtime else {}),
                        'epochs_requested': int(opts.epochs),
                        'completed_epochs': completed_epochs,
                        'best_validation_epoch': int(best_validation_epoch),
                        'best_validation_return': float(best_ret),
                        'attempt_id': str(getattr(opts, 'attempt_id', '')),
                        'exp_name': str(getattr(opts, 'exp_name', '')),
                        'exp_tag': str(getattr(opts, 'exp_tag', '')),
                        'family': 'gnn',
                        'case': str(opts.case_name),
                        'seed': int(getattr(opts, 'seed', 0)),
                        'partition_seed': int(getattr(opts, 'partition_seed', 0)),
                        'topology_seed': int(getattr(opts, 'topology_seed', 0)),
                        'topology_mode': str(getattr(opts, 'topology_mode', 'static')),
                        'outage_k': int(getattr(opts, 'outage_k', 0)),
                        'dist_seed': int(getattr(opts, 'dist_seed', 0)),
                        'safety_mode': str(getattr(opts, 'safety_mode', 'metrics')),
                        **federation_identity_metadata(opts),
                        'actor_update_count': int(total_actor_update_count),
                        'fed_trace_path': str(getattr(opts, 'fed_trace_path', '')),
                        'result_track': str(getattr(opts, 'result_track', '')),
                        'representation_graph': str(getattr(opts, 'representation_graph_label', '')),
                        'value_mixer': str(getattr(opts, 'value_mixer_label', '')),
                        'action_protocol': str(getattr(opts, 'action_protocol', 'unspecified')),
                        'protocol_id': str(getattr(opts, 'protocol_id', '')),
                        'protocol_hash': str(getattr(opts, 'protocol_hash', '')),
                        'profile_seed': int(getattr(opts, 'profile_seed', 0)),
                        'profile_scenario': str(getattr(opts, 'profile_scenario', 'nominal')),
                        'profile_horizon': int(getattr(opts, 'profile_horizon', 96)),
                        'profile_load_multiplier': float(
                            getattr(opts, 'profile_load_multiplier', 1.0)
                        ),
                        'scenario_protocol': str(getattr(opts, 'scenario_protocol', 'unspecified')),
                        'code_hash': str(getattr(opts, 'code_hash', '')),
                        'mixer_gat_enabled': bool(not getattr(opts, 'mixer_disable_gat', False)),
                        'mixer_node_feat': bool(getattr(opts, 'mixer_node_feat', False)),
                        'use_bus_gnn': bool(getattr(opts, 'use_bus_gnn', False)),
                        **({
                            'obs_dims': [int(value) for value in obs_dims],
                            'obs_dims_aug': [int(value) for value in obs_dims_aug],
                            'act_dims': [int(value) for value in act_dims],
                            'hidden_dim': int(opts.hidden_dim),
                            'gamma': float(opts.gamma),
                            'steps_per_epoch': int(opts.steps_per_epoch),
                            'initial_actor_sha256': initial_actor_sha256,
                            **reward_initial_identity,
                            'actor_sha256_at_save': modules_state_sha256(actors),
                            'reward_development': True,
                            'reward_cell_id': str(opts.reward_cell_id),
                            'reward_config': opts.reward_config.identity(),
                            'reward_terminal_contract': 'bellman_mask_zero_terminal_potential',
                            'reward_carrier': {
                                'safe_rl_enabled': bool(opts.safe_rl_enabled),
                                'safe_rl_stage': str(opts.safe_rl_stage),
                                'safety_mode': str(opts.safety_mode),
                                'topology_mode': str(opts.topology_mode),
                                'action_protocol': str(opts.action_protocol),
                                'representation_graph': str(opts.representation_graph_label),
                                'value_mixer': str(opts.value_mixer_label),
                                'fed_mode': str(opts.fed_mode),
                                'partition_seed': int(opts.partition_seed),
                            },
                        } if opts.reward_dev_enabled else {}),
                    },
                    'bus_encoders': (bus_encoders.state_dict() if isinstance(bus_encoders, GlobalBusGCNEncoder) else [e.state_dict() for e in bus_encoders]) if bus_encoders is not None else None,
                    'bus_gnn_cfg': {
                        'embed_dim': int(getattr(opts, 'bus_gnn_embed_dim', 0)),
                        'hidden_dim': int(getattr(opts, 'bus_gnn_hidden_dim', 0)),
                        'num_layers': int(getattr(opts, 'bus_gnn_layers', 0)),
                        'weight_mode': str(getattr(opts, 'bus_gnn_weight_mode', 'inv_z')),
                        'scope': str(getattr(opts, 'bus_gnn_scope', 'local')),
                        'use_base_topology': bool(getattr(opts, 'bus_gnn_use_base_topology', True)),
                    } if bus_encoders is not None else None,
                }
                if r4_twin_enabled:
                    # Complete value branches are exported for audit/replay;
                    # the complete TrainingRecorder checkpoint additionally
                    # owns all shared modules, scheduler, replay and RNG state.
                    save_dict['critics'] = [c.state_dict() for c in critics]
                    save_dict['target_critics'] = [c.state_dict() for c in target_critics]
                    save_dict['target_mixer'] = target_mixer.state_dict()
                    save_dict['r4_twinq_state'] = build_secondary_checkpoint_state(
                        critics2=critics2, target_critics2=target_critics2,
                        mixer2=mixer2, target_mixer2=target_mixer2,
                        critic_optims2=critic_optims2, mixer_optim2=mixer_optim2,
                        critic_schedulers2=critic_schedulers2, mixer_scheduler2=mixer_scheduler2,
                    )
                if opts.safe_rl_enabled:
                    if opts.lagrangian_constrained:
                        safe_checkpoint_state = (
                            build_lagrangian_checkpoint_state(
                                cost_critics,
                                target_cost_critics,
                                cost_mixer,
                                target_cost_mixer,
                                cost_critic_optims,
                                cost_mixer_optim,
                                constraint=lagrangian_constraint,
                                lambda_optimizer=lambda_optim,
                                cost_update_count=total_cost_update_count,
                                cost_target_type=opts.cost_target_type,
                                n_step_horizon=opts.cost_n_step_horizon,
                            )
                        )
                    else:
                        safe_checkpoint_state = build_cost_critic_checkpoint_state(
                            cost_critics,
                            target_cost_critics,
                            cost_mixer,
                            target_cost_mixer,
                            cost_critic_optims,
                            cost_mixer_optim,
                            cost_update_count=total_cost_update_count,
                            cost_target_type=opts.cost_target_type,
                            n_step_horizon=opts.cost_n_step_horizon,
                        )
                    save_dict.update(safe_checkpoint_state)
                    if opts.safe_rl_r2_enabled:
                        save_dict.update({
                            'safe_rl_protocol_id': opts.safe_rl_protocol_id,
                            'safe_rl_protocol_hash': opts.safe_rl_protocol_hash,
                            'method_identity': opts.safe_rl_method_identity,
                            'cost_aggregation_identity': (
                                getattr(cost_mixer, 'aggregation_identity', 'JOINT_TOPOLOGY_COST_MIXER')
                            ),
                        })
                    save_dict['metadata'].update(
                        {
                            'safe_rl_schema_version': opts.safe_rl_schema_version,
                            'safe_rl_enabled': True,
                            'safe_rl_stage': opts.safe_rl_stage,
                            'safe_rl_protocol_id': opts.safe_rl_protocol_id,
                            'safe_rl_protocol_hash': opts.safe_rl_protocol_hash,
                            'safe_rl_method_identity': opts.safe_rl_method_identity,
                            'safety_cost_definition_id': SAFETY_COST_DEFINITION_ID,
                            'cost_value_architecture': opts.cost_value_architecture,
                            'cost_value_identity': (
                                opts.safe_rl_formal.get(
                                    'cost_value_identity', 'TIME_BLIND_1STEP'
                                )
                                if opts.safe_rl_formal_enabled
                                else opts.safe_rl_r2.get(
                                    'cost_value_identity', 'TIME_BLIND_1STEP'
                                )
                                if opts.safe_rl_r2_enabled
                                else opts.safe_rl_goal04e.get(
                                    'cost_value_identity', 'TIME_BLIND_1STEP'
                                )
                            ),
                            'time_context_enabled': opts.cost_time_context_enabled,
                            'time_context_definition': opts.cost_time_context_definition,
                            'cost_target_type': opts.cost_target_type,
                            'n_step_horizon': opts.cost_n_step_horizon,
                            'cost_update_count': int(total_cost_update_count),
                        }
                    )
                    if opts.lagrangian_constrained:
                        save_dict['metadata'].update(
                            {
                                'constraint_budget_status': (
                                    opts.constraint_budget_status
                                ),
                                'development_constraint_budget': float(
                                    opts.development_constraint_budget
                                ),
                                'formal_d_selected': False,
                                'formal_d_value': None,
                                'lambda_value': float(
                                    lagrangian_constraint.lambda_value()
                                    .detach().cpu().item()
                                ),
                                'lambda_rho': float(
                                    lagrangian_constraint.rho
                                    .detach().cpu().item()
                                ),
                                'lambda_lr': float(opts.lambda_lr),
                                'dual_update_count': int(
                                    total_dual_update_count
                                ),
                                'constraint_semantics_id': (
                                    opts.safe_rl_constraint_semantics_id
                                ),
                                'dual_sampling_semantics': (
                                    opts.safe_rl_dual_sampling_semantics
                                ),
                                'dual_episode_start_skip_count': int(
                                    total_dual_episode_start_skip_count
                                ),
                            }
                        )
                if opts.safe_rl_r2_enabled:
                    save_dict['metadata'].update({
                        'r2_runtime_enabled': True,
                        'r2_runtime_phase': opts.safe_rl_r2['phase'],
                        'r2_method_id': opts.safe_rl_method_identity,
                        'r2_policy_coupling': opts.safe_rl_r2.get('policy_coupling'),
                        'r2_local_cost_only': opts.r2_local_cost_only,
                        'r2_cost_aggregation_identity': getattr(
                            cost_mixer, 'aggregation_identity',
                            'JOINT_TOPOLOGY_COST_MIXER',
                        ) if opts.safe_rl_enabled else None,
                        'r2_fixed_penalty_eta': opts.safe_rl_r2.get(
                            'fixed_penalty_eta'
                        ),
                        'constraint_semantics_id': CONSTRAINT_SEMANTICS_ID,
                    })
                if opts.safe_rl_goal04a_enabled:
                    save_dict['engineering_training_state'] = (
                        build_engineering_training_state(
                            actors=actors,
                            critics=critics,
                            target_critics=target_critics,
                            mixer=mixer,
                            target_mixer=target_mixer,
                            bus_encoders=bus_encoders,
                            target_bus_encoders=target_bus_encoders,
                            actor_optimizers=actor_optims,
                            critic_optimizers=critic_optims,
                            mixer_optimizer=mixer_optim,
                            bus_encoder_optimizers=enc_optims,
                            total_steps=total_steps,
                            actor_update_count=total_actor_update_count,
                            completed_epochs=completed_epochs,
                        )
                    )
                    save_dict['metadata'].update({
                        'goal04a_status': 'ENGINEERING_ONLY_NOT_FORMAL_SCIENCE',
                        'goal04a_protocol_id': opts.safe_rl_goal04a['protocol_id'],
                        'goal04a_protocol_hash': opts.safe_rl_goal04a['protocol_hash'],
                        'goal04a_checkpoint_mode': opts.safe_rl_goal04a['checkpoint_mode'],
                        'goal04a_resume_evidence': engineering_resume_evidence,
                        'formal_d_selected': False,
                        'formal_d_value': None,
                        'total_steps': int(total_steps),
                    })
                if opts.safe_rl_formal_enabled:
                    apply_formal_checkpoint_identity(
                        save_dict, opts.safe_rl_formal
                    )
                checkpoint_paths_to_write = []
                if (
                    validation_improved
                    or opts.safe_rl_goal04a_enabled
                    or opts.safe_rl_r2_enabled
                ):
                    checkpoint_paths_to_write.extend(checkpoint_output_paths(
                        opts.save_dir,
                        opts.exp_tag,
                        opts.case_name,
                        gnn=True,
                    ))
                if reward_final_epoch:
                    final_path = Path(opts.reward_final_checkpoint)
                    save_dict['metadata']['reward_final_checkpoint'] = True
                    save_dict['metadata']['completed_epochs'] = int(opts.epochs)
                    checkpoint_paths_to_write.append(final_path)
                best_checkpoint_paths = list(dict.fromkeys([
                    *best_checkpoint_paths,
                    *checkpoint_paths_to_write,
                ]))
                for checkpoint_path in checkpoint_paths_to_write:
                    atomic_torch_save(save_dict, checkpoint_path)

    if sac_rf_recorder is not None:
        sac_rf_recorder.finish_main(total_steps, opts.epochs)

    if opts.safe_rl_cost_diagnostic_enabled:
        expected_epochs = list(opts.safe_rl_cost_diagnostic['checkpoint_epochs'])
        observed_epochs = [int(row['epoch']) for row in goal04b_learning_curve]
        if observed_epochs != expected_epochs:
            raise RuntimeError(
                f'Goal04B checkpoint coverage mismatch: {observed_epochs} != {expected_epochs}'
            )
        diagnostic_root = Path(opts.safe_rl_cost_diagnostic['output_root'])
        write_csv_no_overwrite(
            diagnostic_root / 'COST_MODEL_LEARNING_CURVE.csv',
            goal04b_learning_curve,
        )
        final_rows = goal04b_component_rows[expected_epochs[-1]]
        write_csv_no_overwrite(
            diagnostic_root / 'COST_MODEL_COMPONENT_DIAGNOSIS.csv',
            final_rows,
        )
        sample_count = int(opts.safe_rl_cost_diagnostic['alignment_sample_count'])
        sample_rng = np.random.default_rng(
            int(opts.safe_rl_cost_diagnostic['calibration_seed'])
        )
        sample_indices = sorted(
            int(value) for value in sample_rng.choice(
                len(final_rows), size=sample_count, replace=False
            )
        )
        alignment_keys = [
            'episode_id', 'timestep', 'state_identity',
            'executed_action_identity', 'prediction_action_source',
            'topology_identity', 'safety_cost_t', 'done',
            'predicted_Qc_executed_action', 'realized_Gc',
            'prediction_error',
        ]
        alignment_rows = [
            {key: final_rows[index][key] for key in alignment_keys}
            for index in sample_indices
        ]
        write_csv_no_overwrite(
            diagnostic_root / 'COST_MODEL_ALIGNMENT_SAMPLES.csv',
            alignment_rows,
        )

    if best_checkpoint_paths:
        for checkpoint_path in best_checkpoint_paths:
            if not os.path.exists(checkpoint_path):
                continue
            payload = load_torch_checkpoint(checkpoint_path, map_location='cpu')
            payload = complete_checkpoint_metadata(
                payload,
                completed_epochs=int(opts.epochs),
            )
            metadata = dict(payload.get('metadata', {}))
            metadata['training_complete'] = True
            metadata['epochs_requested'] = int(opts.epochs)
            metadata['completed_epochs'] = int(opts.epochs)
            metadata['best_validation_epoch'] = int(best_validation_epoch)
            metadata['best_validation_return'] = float(best_ret)
            metadata['attempt_id'] = str(getattr(opts, 'attempt_id', ''))
            metadata['exp_name'] = str(getattr(opts, 'exp_name', ''))
            metadata['exp_tag'] = str(getattr(opts, 'exp_tag', ''))
            metadata['family'] = 'gnn'
            metadata['actor_update_count'] = int(total_actor_update_count)
            metadata['total_steps'] = int(total_steps)
            if opts.safe_rl_enabled:
                metadata['cost_update_count'] = int(
                    payload.get('cost_update_count', 0)
                )
            if opts.lagrangian_constrained:
                metadata['dual_update_count'] = int(
                    payload.get('dual_update_count', 0)
                )
            payload['metadata'] = metadata
            if opts.safe_rl_formal_enabled:
                apply_formal_checkpoint_identity(
                    payload, opts.safe_rl_formal
                )
            atomic_torch_save(payload, checkpoint_path)

    if opts.safe_rl_goal04e.get('lagrangian_smoke', False):
        action_values = np.asarray(goal04e_smoke_actions, dtype=np.float64)
        gradient_values = np.asarray(
            goal04e_smoke_safety_gradient_norms, dtype=np.float64
        )
        final_lambda = float(
            lagrangian_constraint.lambda_value().detach().cpu().item()
        )
        residual_mean = float(
            epoch_constraint_residual_sum / max(epoch_dual_update_count, 1)
        )
        direction_correct = (
            final_lambda >= goal04e_smoke_initial_lambda
            if residual_mean >= 0.0
            else final_lambda <= goal04e_smoke_initial_lambda
        )
        smoke_payload = {
            'status': 'LAGRANGIAN_SMOKE_OK',
            'development_only': True,
            'formal_training': False,
            'selected_cell': 'R2',
            'cost_value_identity': opts.safe_rl_goal04e['cost_value_identity'],
            'source_checkpoint': opts.safe_rl_goal04e['source_checkpoint'],
            'lambda_initial': goal04e_smoke_initial_lambda,
            'lambda_final': final_lambda,
            'lambda_finite': bool(np.isfinite(final_lambda)),
            'constraint_residual_mean': residual_mean,
            'direction_correct': bool(direction_correct),
            'actor_safety_gradient_count': int(gradient_values.size),
            'actor_safety_gradient_finite': bool(
                gradient_values.size > 0 and np.all(np.isfinite(gradient_values))
            ),
            'actor_safety_gradient_nonzero': bool(
                gradient_values.size > 0 and np.any(gradient_values > 0.0)
            ),
            'actor_safety_gradient_mean': float(np.mean(gradient_values)),
            'action_count': int(action_values.size),
            'action_finite': bool(
                action_values.size > 0 and np.all(np.isfinite(action_values))
            ),
            'action_std': float(np.std(action_values)),
            'action_saturation_fraction': float(
                np.mean(np.abs(action_values) >= 0.999)
            ),
            'policy_collapse': bool(np.std(action_values) <= 1e-6),
            'cost_parameters_finite': modules_parameters_finite(
                [*cost_critics, cost_mixer]
            ),
            'actor_parameters_finite': modules_parameters_finite(actors),
            'cost_update_count': int(total_cost_update_count),
            'dual_update_count': int(total_dual_update_count),
            'formal_d_selected': False,
            'formal_seeds_selected': False,
        }
        write_json_with_sha(
            Path(opts.safe_rl_goal04e['output_root'])
            / 'LAGRANGIAN_SMOKE_AUDIT.json',
            smoke_payload,
        )

    if engineering_writer is not None:
        predicted_cost = None
        if opts.safe_rl_enabled and sac_rf_recorder is None:
            sample_count = int(buffer.size)
            raw_states = [
                torch.as_tensor(values[:sample_count], dtype=torch.float32, device=opts.device)
                for values in buffer.obs
            ]
            replay_actions = [
                torch.as_tensor(values[:sample_count], dtype=torch.float32, device=opts.device)
                for values in buffer.acts
            ]
            modules = [*cost_critics, cost_mixer]
            bus_modules = (
                [bus_encoders] if isinstance(bus_encoders, GlobalBusGCNEncoder)
                else list(bus_encoders or [])
            )
            with evaluating_modules([*modules, *bus_modules]):
                with torch.no_grad():
                    z_values = compute_bus_embeddings(
                        bus_encoders, raw_states, detach=True
                    ) if bus_encoders is not None else None
                    cost_states = [
                        torch.cat([state, z_values[index]], dim=1)
                        if z_values is not None else state
                        for index, state in enumerate(raw_states)
                    ]
                    node_features = agent_node_features_from_obs_list(raw_states, bus_counts=getattr(opts, 'retune_bus_counts', None), boundary_schema=getattr(opts, 'r3_boundary_schema', None))
                    predicted_cost = joint_cost_for_actor(
                        cost_critics=cost_critics,
                        cost_mixer=cost_mixer,
                        states=cost_states,
                        current_actions=replay_actions,
                        node_features=node_features,
                    ).detach().cpu().numpy().reshape(-1)
        if opts.safe_rl_r2_enabled:
            payload = {
                'schema_version': 1,
                'status': 'SAC_RF_FULL_DEVELOPMENT_COMPLETE' if opts.sac_rf_profile else 'R2_ENGINEERING_PILOT_COMPLETE',
                'engineering_only': opts.safe_rl_r2['phase'] == 'engineering_pilot',
                'scientific_result': False,
                'r2_method_id': opts.safe_rl_method_identity,
                'r2_protocol_id': opts.safe_rl_protocol_id,
                'r2_protocol_hash': opts.safe_rl_protocol_hash,
                'safe_rl_stage': opts.safe_rl_stage,
                'constraint_semantics_id': CONSTRAINT_SEMANTICS_ID,
                'policy_coupling': opts.safe_rl_r2['policy_coupling'],
                'local_cost_only': opts.r2_local_cost_only,
                'cost_aggregation_identity': getattr(
                    cost_mixer, 'aggregation_identity',
                    'JOINT_TOPOLOGY_COST_MIXER',
                ) if opts.safe_rl_enabled else None,
                'fixed_penalty_eta': opts.safe_rl_r2.get('fixed_penalty_eta'),
                'development_constraint_budget': opts.development_constraint_budget,
                'total_steps': int(total_steps),
                'actor_update_count': int(total_actor_update_count),
                'cost_update_count': int(total_cost_update_count),
                'dual_update_count': int(total_dual_update_count),
                'checkpoint_mode': 'fresh',
                'formal_d_selected': False,
                'formal_d_value': None,
            }
            write_json_with_sha(
                Path(opts.safe_rl_r2_trace_path).with_name(
                    'SAC_RF_FULL_RUNTIME_SUMMARY.json' if opts.sac_rf_profile else 'R2_ENGINEERING_PILOT_SUMMARY.json'
                ),
                payload,
            )
        else:
            payload = calibration_payload(
                predicted=predicted_cost,
                safety_costs=engineering_safety_costs,
                dones=engineering_dones,
                gamma=opts.gamma,
                cell_id=opts.exp_tag,
            )
            payload['runtime'] = {
                'safe_rl_stage': opts.safe_rl_stage or 'baseline',
                'checkpoint_mode': opts.safe_rl_goal04a['checkpoint_mode'],
                'resume_evidence': engineering_resume_evidence,
                'total_steps': int(total_steps),
                'actor_update_count': int(total_actor_update_count),
                'cost_update_count': int(total_cost_update_count),
                'dual_update_count': int(total_dual_update_count),
                'formal_d_selected': False,
                'formal_d_value': None,
            }
            write_json_with_sha(opts.safe_rl_goal04a['calibration_path'], payload)
        engineering_writer.append({
            'event': 'training_complete',
            'cell_id': opts.exp_tag,
            **(
                payload.get('runtime', payload)
                if isinstance(payload, dict) else {}
            ),
        })

    if reward_transition_writer is not None:
        reward_transition_writer.append({
            'event': 'training_complete',
            'cell_id': opts.reward_cell_id,
            'case': opts.case_name,
            'seed': int(opts.seed),
            'total_steps': int(total_steps),
            'actor_update_count': int(total_actor_update_count),
            'initial_actor_sha256': initial_actor_sha256,
            'final_actor_sha256': modules_state_sha256(actors),
            'reward_config': opts.reward_config.identity(),
        })
        reward_transition_writer.flush()
        reward_transition_writer.close()
    if reward_update_writer is not None:
        reward_update_writer.append({
            'event': 'training_complete',
            'cell_id': opts.reward_cell_id,
            'total_steps': int(total_steps),
            'actor_update_count': int(total_actor_update_count),
        })
        reward_update_writer.flush()
        reward_update_writer.close()

if __name__ == "__main__":
    main()
