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
import re
import random
import pickle 
from tqdm import tqdm

from networks import LocalActor, LocalCritic, GlobalMixer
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
from fmasac_utils import (
    CHECKPOINT_SCHEMA_VERSION,
    MultiAgentReplayBuffer,
    atomic_torch_save,
    checkpoint_output_paths,
    complete_checkpoint_metadata,
    hard_update,
    load_torch_checkpoint,
    soft_update,
)
from q1_vvc_protocol import (
    LEGACY_ACTION_PROTOCOL,
    REACTIVE_ACTION_PROTOCOL,
    CONSTANT_Q_PROTOCOL_IDS,
    profile_load_multiplier_for_case,
    protocol_sha256,
    require_explicit_reactive_protocol_id,
)
from sac_rf_200e_profile import load_profile, validate_effective_options
from sac_rf_training import TrainingRecorder


def resolve_torch_device(device_arg: str, gpu_arg: str) -> torch.device:
    requested = (device_arg or "auto").strip().lower()
    if requested == "auto":
        return torch.device(f"cuda:{gpu_arg}" if torch.cuda.is_available() else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available.")
        requested = f"cuda:{gpu_arg}"
    if requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"--device {requested} was requested, but CUDA is not available.")
        device = torch.device(requested)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"--device {requested} was requested, but only {torch.cuda.device_count()} CUDA device(s) are visible."
            )
        return device
    raise ValueError("--device must be one of: auto, cpu, cuda, cuda:<id>.")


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


class Opts:
    def __init__(self):
        parser = argparse.ArgumentParser(description="FMASAC Final: Fixed Graph Error & Optimized")
        
        # [环境选择]
        parser.add_argument('--case', type=str, default='33', 
                            choices=['33', '69', '141', 'ober', 'cartpole'],
                            help="Select grid case")
        parser.add_argument('--gpu', type=str, default='0', help="GPU ID")
        parser.add_argument('--device', type=str, default='auto',
                            help="Torch device: auto, cpu, cuda, or cuda:<id>. 'cuda' uses --gpu.")
        parser.add_argument('--seed', type=int, default=0,
                            help='Global random seed for Python, NumPy, Torch, initialization, and replay sampling.')
        parser.add_argument('--log_dir', type=str, default='./logs', help='TensorBoard log root directory')
        parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Checkpoint output directory')
        parser.add_argument('--exp_name', type=str, default='', help='Optional experiment name for log/checkpoint naming')
        parser.add_argument('--result_track', type=str, default='')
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
        parser.add_argument('--sac_rf_profile', type=str, default='')
        
        # [训练超参]
        parser.add_argument('--epochs', type=int, default=None)
        parser.add_argument('--batch_size', type=int, default=None)
        parser.add_argument('--hidden_dim', type=int, default=None)
        
        # [学习率分离]
        parser.add_argument('--actor_lr', type=float, default=None)
        parser.add_argument('--critic_lr', type=float, default=None)
        
        # [高级特性开关]
        parser.add_argument('--auto_alpha', action='store_true', default=True, help="Enable Auto-Alpha")
        parser.add_argument('--init_alpha', type=float, default=0.2, help="Initial temperature")
        parser.add_argument('--entropy_ratio', type=float, default=0.9, help="Target entropy ratio") # 稍微调高一点
        parser.add_argument('--grad_clip', type=float, default=1.0, help="Gradient clipping norm")
        parser.add_argument('--val_episodes', type=int, default=5)

        # [Topology change / outage settings]
        parser.add_argument('--topology_mode', type=str, default='static', choices=['static','random_reset','reconfig_reset','island_reset'],
                            help="Network topology mode. 'random_reset' applies connected line outages when feasible; 'island_reset' allows outage-created unsupplied islands; 'reconfig_reset' applies curated connected branch exchanges for case141.")
        parser.add_argument('--outage_k', type=int, default=None,
                            help="Number of line outages per episode when topology_mode=random_reset. If omitted, use paper-style defaults per case.")
        parser.add_argument('--outage_policy', type=str, default='local', choices=['global','local'],
                            help="Outage sampling policy for random_reset. 'local' samples faults within an r-hop neighborhood (paper-style).")
        parser.add_argument('--outage_radius', type=int, default=2,
                            help="Neighborhood radius (in hops) for outage_policy=local.")
        parser.add_argument('--avoid_slack_hops', type=int, default=1,
                            help="Avoid faulting lines within <= this hop distance from the slack bus.")
        parser.add_argument('--topology_seed', type=int, default=0,
                            help="Base seed for deterministic outage sampling (seed + episode_idx).")

        # [Safety metrics / optional rule shield]
        parser.add_argument('--safety_mode', type=str, default='metrics', choices=['off','metrics','rule_shield'],
                            help="Safety handling: metrics only by default; rule_shield is an explicit ablation.")
        parser.add_argument('--shield_low_v', type=float, default=0.94)
        parser.add_argument('--shield_high_v', type=float, default=1.06)
        parser.add_argument('--shield_min_q_action', type=float, default=0.5)
        parser.add_argument('--shield_p_cap_ratio', type=float, default=0.85)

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

        args = parser.parse_args()
        sac_rf_profile = load_profile(args.sac_rf_profile, 'train_fmasac')
        seed_all(args.seed)
        self.seed = int(args.seed)
        self.action_protocol = str(args.action_protocol).lower()
        self.protocol_id = require_explicit_reactive_protocol_id(
            self.action_protocol,
            args.protocol_id,
            context="train_fmasac",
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
        self.topology_mode = args.topology_mode
        self.outage_policy = str(args.outage_policy).lower()
        self.outage_radius = int(args.outage_radius)
        self.avoid_slack_hops = int(args.avoid_slack_hops)
        self.topology_seed = int(args.topology_seed)
        self.safety_mode = str(args.safety_mode).lower()
        self.shield_low_v = float(args.shield_low_v)
        self.shield_high_v = float(args.shield_high_v)
        self.shield_min_q_action = float(args.shield_min_q_action)
        self.shield_p_cap_ratio = float(args.shield_p_cap_ratio)
        
        # --- 自动配置默认参数 (Auto-Config) ---
        base_alr = 3e-4
        base_clr = 3e-4
        
        if self.case_name == 'cartpole':
            self.num_agents = 1; self.env_module = 'env_cartpole'
            default_ep = 200; default_bs = 128; default_hd = 128
            default_alr = 3e-4; default_clr = 3e-4
            self.steps_per_epoch = 200
            self.gamma = 0.99
            
        elif self.case_name == '33':
            self.num_agents = 2; self.env_module = 'env_33'
            default_ep = 400
            default_bs = 256  # [关键修改] 增大 Batch Size 减少震荡
            default_hd = 256
            default_alr = 3e-4 # [关键修改] 降低 LR 防止发散
            default_clr = 3e-4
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

        # Outage default settings (only used for outage-style topology modes)
        default_outage_k = 0
        if str(self.topology_mode).lower() in {'random_reset', 'island_reset'}:
            if self.case_name in {'33','69'}:
                default_outage_k = 3
            elif self.case_name in {'141','ober'}:
                default_outage_k = 4
        self.outage_k = int(args.outage_k) if args.outage_k is not None else int(default_outage_k)

        # 应用参数
        self.epochs = args.epochs if args.epochs is not None else default_ep
        self.batch_size = args.batch_size if args.batch_size is not None else default_bs
        self.hidden_dim = args.hidden_dim if args.hidden_dim is not None else default_hd
        self.actor_lr = args.actor_lr if args.actor_lr is not None else default_alr
        self.critic_lr = args.critic_lr if args.critic_lr is not None else default_clr
        self.val_episodes = args.val_episodes
        
        self.tau = 0.005
        
        # Buffer 和 热身配置
        self.buffer_size = 100000 
        self.start_steps = 2000 # [关键修改] 减少热身步数，尽快开始学习
        self.update_after = 2000 
        
        self.update_every = 50
        self.update_times = 50
        self.log_dir = str(args.log_dir)
        self.save_dir = str(args.save_dir)
        self.exp_name = str(args.exp_name).strip()
        self.exp_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", self.exp_name).strip("._-") if self.exp_name else ''
        self.result_track = str(args.result_track)
        self.scenario_protocol = str(args.scenario_protocol)
        self.code_hash = str(args.code_hash)
        self.attempt_id = str(args.attempt_id).strip()
        self.val_interval = 5 # 减少验证频率，加快训练
        self.partition_seed = 0
        self.contiguous_partition = True
        self.sac_rf_profile = sac_rf_profile
        self.device = resolve_torch_device(args.device, args.gpu)
        validate_effective_options(self, self.sac_rf_profile)

def validate(env, actors, opts, step, tb_logger):
    avg_ret = 0.0
    for _ in range(opts.val_episodes):
        obs_list = env.reset()
        
        # [修改] 移除归一化处理，直接使用 obs
        
        ep_ret = 0
        limit = 500 if opts.case_name == 'cartpole' else opts.steps_per_epoch
        
        for _ in range(limit):
            actions = []
            with torch.no_grad():
                for i in range(opts.num_agents):
                    o = torch.FloatTensor(obs_list[i]).unsqueeze(0).to(opts.device)
                    mean, _ = actors[i].forward(o)
                    a = torch.tanh(mean)  # deterministic action in [-1, 1]
                    actions.append(a.cpu().numpy()[0])
            
            next_obs, rewards, done, _ = env.step(actions)
            
            # [修改] 移除归一化处理
            
            obs_list = next_obs
            ep_ret += sum(rewards)
            if done: break
        avg_ret += ep_ret
    avg_ret /= opts.val_episodes
    
    if tb_logger:
        tb_logger.add_scalar('validate/return', avg_ret, step)
        tb_logger.flush()
    return avg_ret

def main():
    opts = Opts()
    
    try:
        dist_net_module = importlib.import_module(opts.env_module)
        DistNetEnv = dist_net_module.DistNetEnv
    except ImportError as e:
        print(f"Error loading {opts.env_module}: {e}")
        return

    run_id = time.strftime("%Y%m%d-%H%M%S")
    if opts.exp_tag:
        log_name = f"FMASAC_{opts.exp_tag}_{run_id}"
    else:
        log_name = f"FMASAC_{opts.case_name}_NoNorm_FixAlpha_{run_id}"
    log_path = os.path.join(opts.log_dir, log_name)
    tb_logger = SummaryWriter(log_path)
    actor_gradient_trace_path = getattr(opts, 'retune_gradient_trace_path', None) or os.path.join(
        log_path, 'actor_gradient_diagnostics.jsonl'
    )
    
    print("=" * 60)
    print(f"🚀 Start Training: {opts.case_name} (Fixed Version)")
    print(f"   Buffer: {opts.buffer_size} | Warmup Steps: {opts.start_steps}")
    print(f"   Adv Settings: EntRatio={opts.entropy_ratio}, Clip={opts.grad_clip}, Normalization=OFF")
    print(f"   LR: Actor={opts.actor_lr}, Critic={opts.critic_lr}")
    print(f"   Seed={opts.seed}, TopologySeed={opts.topology_seed}, DistSeed={opts.dist_seed}")
    print("=" * 60)
    
    if opts.case_name == 'cartpole':
        env = DistNetEnv(num_agents=opts.num_agents)
        val_env = DistNetEnv(num_agents=opts.num_agents)
    else:
        env = DistNetEnv(
            num_agents=opts.num_agents,
            contiguous_partition=opts.contiguous_partition,
            partition_seed=opts.partition_seed,
            topology_mode=opts.topology_mode,
            outage_k=opts.outage_k,
            topology_seed=opts.topology_seed,
            outage_policy=opts.outage_policy,
            outage_radius=opts.outage_radius,
            avoid_slack_hops=opts.avoid_slack_hops,
            safety_mode=opts.safety_mode,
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
        val_env = DistNetEnv(
            num_agents=opts.num_agents,
            contiguous_partition=opts.contiguous_partition,
            partition_seed=opts.partition_seed,
            topology_mode=opts.topology_mode,
            outage_k=opts.outage_k,
            topology_seed=opts.topology_seed,
            outage_policy=opts.outage_policy,
            outage_radius=opts.outage_radius,
            avoid_slack_hops=opts.avoid_slack_hops,
            safety_mode=opts.safety_mode,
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
    seed_env_spaces(val_env, opts.seed + 10000)

    observation_env = getattr(env, 'env', env)
    bus_counts = getattr(observation_env, 'observation_bus_counts', None)
    opts.retune_bus_counts = (
        tuple(int(value) for value in bus_counts) if bus_counts is not None
        else tuple(len(area) for area in observation_env.areas) if hasattr(observation_env, 'areas') else None
    )
    opts.retune_observation_tail_dims = getattr(observation_env, 'observation_tail_dims', None)
    obs_dims = [space.shape[0] for space in env.observation_space]
    act_dims = [space.shape[0] for space in env.action_space]
    
    # [修改] 彻底移除 RunningMeanStd
    
    actors = [LocalActor(o, a, hidden_dim=opts.hidden_dim).to(opts.device) for o, a in zip(obs_dims, act_dims)]
    critics = [LocalCritic(o, a, hidden_dim=opts.hidden_dim).to(opts.device) for o, a in zip(obs_dims, act_dims)]
    target_critics = [LocalCritic(o, a, hidden_dim=opts.hidden_dim).to(opts.device) for o, a in zip(obs_dims, act_dims)]
    
    mixer_dim = 64 if opts.hidden_dim < 256 else 128
    mixer = GlobalMixer(opts.num_agents, hidden_dim=mixer_dim).to(opts.device)
    target_mixer = GlobalMixer(opts.num_agents, hidden_dim=mixer_dim).to(opts.device)
    
    if opts.auto_alpha:
        target_entropy = -np.mean(act_dims) * opts.entropy_ratio
        log_alpha = torch.zeros(1, requires_grad=True, device=opts.device)
        with torch.no_grad():
            log_alpha.fill_(np.log(opts.init_alpha))
        alpha_optim = optim.Adam([log_alpha], lr=opts.actor_lr)
        print(f"   [System] Auto-Alpha Enabled. Target Entropy: {target_entropy:.4f}")
    else:
        alpha_val = opts.init_alpha
    
    actor_optims = [optim.Adam(a.parameters(), lr=opts.actor_lr) for a in actors]
    critic_optims = [optim.Adam(c.parameters(), lr=opts.critic_lr) for c in critics]
    mixer_optim = optim.Adam(mixer.parameters(), lr=opts.critic_lr)
    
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
    mixer_scheduler = build_cosine_scheduler(
        mixer_optim, epochs=opts.epochs, legacy_eta_min=critic_eta_min, floor_ratio=critic_floor_ratio
    )
    if opts.auto_alpha:
        alpha_scheduler = CosineAnnealingLR(alpha_optim, T_max=opts.epochs, eta_min=opts.actor_lr * 0.01)
    
    hard_update(target_mixer, mixer)
    for tc, c in zip(target_critics, critics):
        hard_update(tc, c)
    prepare_target_modules([*target_critics, target_mixer])
        
    buffer = MultiAgentReplayBuffer(opts.buffer_size, opts.num_agents, obs_dims, act_dims, seed=opts.seed)
    recorder = None
    if opts.sac_rf_profile is not None:
        recorder_optimizers = {
            **{f'actor_{i}': optimizer for i, optimizer in enumerate(actor_optims)},
            **{f'critic_{i}': optimizer for i, optimizer in enumerate(critic_optims)},
            'mixer': mixer_optim,
        }
        recorder_schedulers = {
            **{f'actor_{i}': scheduler for i, scheduler in enumerate(actor_schedulers)},
            **{f'critic_{i}': scheduler for i, scheduler in enumerate(critic_schedulers)},
            'mixer': mixer_scheduler,
        }
        if opts.auto_alpha:
            recorder_optimizers['alpha'] = alpha_optim
            recorder_schedulers['alpha'] = alpha_scheduler

        def native_extra_state():
            return {
                'log_alpha': log_alpha.detach().cpu() if opts.auto_alpha else None,
                'replay': {
                    'ptr': int(buffer.ptr),
                    'size': int(buffer.size),
                    'rng_state': buffer.rng.bit_generator.state if buffer.rng is not None else None,
                },
            }

        recorder = TrainingRecorder(
            opts, env,
            modules={
                'actors': actors, 'critics': critics, 'target_critics': target_critics,
                'mixer': mixer, 'target_mixer': target_mixer,
            },
            optimizers=recorder_optimizers,
            schedulers=recorder_schedulers,
            extra_state=native_extra_state,
        )
    best_ret = -float('inf')
    best_validation_epoch = None
    best_checkpoint_paths = []
    total_steps = 0
    total_actor_update_count = 0
    
    for epoch in range(opts.epochs):
        obs_list = env.reset()
        if recorder is not None:
            recorder.reset_episode(env)
        
        # [修改] 移除归一化更新和应用
        
        epoch_ret = 0
        epoch_loss_sum = 0.0
        update_counts = 0
        current_ep_reward = 0
        finished_ep_rewards = []
        
        for t in range(opts.steps_per_epoch):
            actions = []
            
            if total_steps < opts.start_steps:
                for i in range(opts.num_agents):
                    actions.append(env.action_space[i].sample())
            else:
                with torch.no_grad():
                    for i in range(opts.num_agents):
                        o = torch.FloatTensor(obs_list[i]).unsqueeze(0).to(opts.device)
                        a, _ = actors[i].sample(o)
                        actions.append(a.cpu().numpy()[0])
            
            transition_state = recorder.before_step(env) if recorder is not None else None
            env_step_start = time.perf_counter()
            next_obs, rewards, done, info = env.step(actions)
            env_step_seconds = time.perf_counter() - env_step_start
            
            # [修改] 移除归一化应用
            
            # [可选] 对 Reward 进行缩放 (tanh) 可以保留，也可以去掉，取决于 Env 里的缩放
            # 如果 Env 里已经是 -1 ~ 0 了，这里可以不用 tanh
            scaled_rewards = rewards
            if recorder is not None:
                scaled_rewards = recorder.transition(
                    env=env, env_steps=total_steps + 1, completed_epoch=epoch + 1,
                    step_in_epoch=t + 1, actions=actions, base_rewards=rewards,
                    done=done, info=info, state=transition_state,
                    obs=obs_list, next_obs=next_obs, env_step_seconds=env_step_seconds,
                )
            
            current_ep_reward += sum(scaled_rewards)
            if "p_loss" in info: epoch_loss_sum += info["p_loss"]
            
            buffer.add(obs_list, actions, scaled_rewards, next_obs, done)
            
            obs_list = next_obs
            total_steps += 1
            
            if done:
                obs_list = env.reset()
                if recorder is not None:
                    recorder.reset_episode(env)
                # [修改] 移除归一化
                
                finished_ep_rewards.append(current_ep_reward)
                current_ep_reward = 0
            
            # [更新网络]
            if total_steps > opts.update_after and total_steps % opts.update_every == 0:
                for _ in range(opts.update_times):
                    update_counts += 1
                    total_actor_update_count += 1
                    b_obs, b_act, b_rew, b_next_obs, b_done = buffer.sample(opts.batch_size)
                    b_obs = [x.to(opts.device) for x in b_obs]
                    b_act = [x.to(opts.device) for x in b_act]
                    b_rew = b_rew.to(opts.device)
                    b_next_obs = [x.to(opts.device) for x in b_next_obs]
                    b_done = b_done.to(opts.device)
                    
                    alpha = detached_temperature(
                        log_alpha.exp() if opts.auto_alpha else opts.init_alpha, b_obs[0]
                    )
                    
                    # --- Critic ---
                    with torch.no_grad():
                        tc_list, te_list, next_lp_list = [], [], []
                        for i in range(opts.num_agents):
                            na, nlp = actors[i].sample(b_next_obs[i])
                            tc, te = target_critics[i](b_next_obs[i], na)
                            tc_list.append(tc); te_list.append(te); next_lp_list.append(nlp)
                        
                        tf = target_mixer(torch.cat(tc_list, dim=1))
                        q_next = tf + sum(te_list) - alpha * sum(next_lp_list)
                        q_target = b_rew.sum(1, keepdim=True) + opts.gamma * (1-b_done) * q_next
                    
                    lc_list, le_list = [], []
                    for i in range(opts.num_agents):
                        c, e = critics[i](b_obs[i], b_act[i])
                        lc_list.append(c); le_list.append(e)
                    
                    q_pred = mixer(torch.cat(lc_list, dim=1)) + sum(le_list)
                    loss_q = F.mse_loss(q_pred, q_target)
                    
                    mixer_optim.zero_grad()
                    for opt in critic_optims: opt.zero_grad()
                    loss_q.backward()
                    
                    if opts.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(mixer.parameters(), opts.grad_clip)
                        for c in critics:
                            torch.nn.utils.clip_grad_norm_(c.parameters(), opts.grad_clip)
                            
                    mixer_optim.step()
                    for opt in critic_optims: opt.step()
                    c_reference = replay_critic_reference(critics, b_obs, b_act)
                    
                    # --- Actor ---
                    current_log_prob_sum = 0
                    sample_actor_gradients = bool(getattr(opts, 'retune_gradient_diagnostics', True)) and update_counts == 1
                    with frozen_evaluating_modules([*critics, mixer]):
                        for i in range(opts.num_agents):
                            curr_a, curr_lp = actors[i].sample(b_obs[i])
                            current_log_prob_sum += curr_lp.mean()
                        
                            c_new, e_new = critics[i](b_obs[i], curr_a)
                            c_inputs = list(c_reference)
                            c_inputs[i] = c_new
                            f_val = mixer(torch.cat(c_inputs, dim=1))
                        
                            loss_actor_reward = -(f_val + e_new).mean()
                            loss_actor_entropy = (alpha * curr_lp).mean()
                            loss_actor = loss_actor_reward + loss_actor_entropy
                        
                            actor_optims[i].zero_grad()
                            if sample_actor_gradients:
                                actor_gradient_stats = actor_gradient_statistics(
                                    actors[i], reward_q_loss=loss_actor_reward,
                                    entropy_loss=loss_actor_entropy, actions=curr_a,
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
                                    'alpha': float(alpha.cpu().item()),
                                    'actor_learning_rate': float(actor_optims[i].param_groups[0]['lr']),
                                    'safety_multiplier': 0.0, 'statistics': actor_gradient_stats,
                                }, tb_logger)
                        
                    # --- Alpha ---
                    if opts.auto_alpha:
                        avg_log_prob = current_log_prob_sum / opts.num_agents
                        alpha_loss = -(log_alpha * (avg_log_prob.detach() + target_entropy)).mean()
                        alpha_optim.zero_grad()
                        alpha_loss.backward()
                        alpha_optim.step()
                        
                        clamp_log_alpha_(
                            log_alpha, getattr(opts, 'retune_alpha_min', LEGACY_ALPHA_MIN)
                        )

                    # Soft Update
                    for i in range(opts.num_agents):
                        soft_update(target_critics[i], critics[i], opts.tau)
                    soft_update(target_mixer, mixer, opts.tau)

            if recorder is not None and recorder.should_stop(total_steps):
                if t + 1 < opts.steps_per_epoch:
                    recorder.finish_engineering(total_steps, epoch)
                    tb_logger.close()
                    return
                break
        
        # Scheduler
        for sched in actor_schedulers: sched.step()
        for sched in critic_schedulers: sched.step()
        mixer_scheduler.step()
        if opts.auto_alpha: alpha_scheduler.step()

        epoch_audit = recorder.epoch_end(epoch + 1, total_steps) if recorder is not None else None
        
        # Logging
        avg_loss_mw = epoch_loss_sum / opts.steps_per_epoch
        if len(finished_ep_rewards) > 0:
            avg_ep_reward = np.mean(finished_ep_rewards)
        else:
            avg_ep_reward = current_ep_reward
            
        # [修复 Alpha 显示报错] 无论是否更新，都从 log_alpha 读取
        if opts.auto_alpha:
            current_alpha_val = log_alpha.exp().item()
        else:
            current_alpha_val = opts.init_alpha

        tb_logger.add_scalar('train/loss_mw', avg_loss_mw, epoch)
        tb_logger.add_scalar('train/epoch_reward', avg_ep_reward, epoch)
        tb_logger.add_scalar('train/actor_lr', mixer_scheduler.get_last_lr()[0], epoch)
        tb_logger.add_scalar('train/alpha', current_alpha_val, epoch)
        if epoch_audit is not None:
            tb_logger.add_scalar('train/base_reward', epoch_audit['base_return'], epoch)
            tb_logger.add_scalar('train/rf_reward', epoch_audit['rf_return'], epoch)
            tb_logger.add_scalar(
                'train/actual_optimized_reward', epoch_audit['actual_optimized_return'], epoch
            )
            
        tb_logger.flush()
        
        status_msg = "WARMUP" if total_steps < opts.start_steps else "TRAIN"
        print(
            f"Epoch {epoch} [{status_msg}]: RewardSum {avg_ep_reward:.2f} | Reward/Step {avg_ep_reward/opts.steps_per_epoch:.2f}, "
            f"Loss {avg_loss_mw:.4f} MW, Alpha {current_alpha_val:.3f}"
        )
        
        if recorder is not None and recorder.should_stop(total_steps):
            recorder.finish_engineering(total_steps, epoch + 1)
            tb_logger.close()
            return

        if recorder is None and epoch % opts.val_interval == 0:
            val_ret = validate(val_env, actors, opts, epoch, tb_logger)
            print(
                f"  --> Validation: Sum {val_ret:.2f} | PerStep {val_ret/opts.steps_per_epoch:.2f} (Best: {best_ret:.2f})"
            )
            
            if val_ret > best_ret:
                best_ret = val_ret
                best_validation_epoch = int(epoch)
                completed_epochs = int(epoch) + 1
                
                save_dict = {
                    'checkpoint_schema_version': CHECKPOINT_SCHEMA_VERSION,
                    'mixer': mixer.state_dict(),
                    'actors': [a.state_dict() for a in actors],
                    'metadata': {
                        'checkpoint_schema_version': CHECKPOINT_SCHEMA_VERSION,
                        'training_complete': False,
                        'epochs_requested': int(opts.epochs),
                        'completed_epochs': completed_epochs,
                        'best_validation_epoch': int(best_validation_epoch),
                        'best_validation_return': float(best_ret),
                        'attempt_id': str(getattr(opts, 'attempt_id', '')),
                        'exp_name': str(getattr(opts, 'exp_name', '')),
                        'exp_tag': str(getattr(opts, 'exp_tag', '')),
                        'family': 'fmasac',
                        'case': str(opts.case_name),
                        'seed': int(getattr(opts, 'seed', 0)),
                        'topology_seed': int(getattr(opts, 'topology_seed', 0)),
                        'topology_mode': str(getattr(opts, 'topology_mode', 'static')),
                        'outage_k': int(getattr(opts, 'outage_k', 0)),
                        'dist_seed': int(getattr(opts, 'dist_seed', 0)),
                        'safety_mode': str(getattr(opts, 'safety_mode', 'metrics')),
                        'result_track': str(getattr(opts, 'result_track', '')),
                        'action_protocol': str(getattr(opts, 'action_protocol', LEGACY_ACTION_PROTOCOL)),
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
                    },
                }
                best_checkpoint_paths = checkpoint_output_paths(
                    opts.save_dir,
                    opts.exp_tag,
                    opts.case_name,
                    gnn=False,
                )
                for checkpoint_path in best_checkpoint_paths:
                    atomic_torch_save(save_dict, checkpoint_path)

    if recorder is not None:
        recorder.finish_main(total_steps, opts.epochs)
        tb_logger.close()
    elif best_checkpoint_paths:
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
            metadata['family'] = 'fmasac'
            payload['metadata'] = metadata
            atomic_torch_save(payload, checkpoint_path)

if __name__ == "__main__":
    main()
