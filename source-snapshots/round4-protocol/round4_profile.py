"""Explicit follow-up contracts over the pinned September CI/EI implementation.

The old corrected adapter is loaded as a dependency, never edited. Requested
flags are checked against parsed Opts before an actual training loop is entered.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
PROJECT = PACKAGE / '01_training_code/02_case69实验原版/project'
LEGACY = PACKAGE / '12_causal_diagnostics_corrected_v2'
INHERITED = PACKAGE / '11_single_gpu_fullcuda/mixed22/adopted_source/runtime'
ROUND3_RUNTIME = PACKAGE / '14_module_screening_20261115/runtime'
SCHEMA = 'CASE69_ROUND4_JOB_V1'
COST_ESTIMATOR_METHOD = 'B_COST_ESTIMATOR_NO_POLICY_COUPLING_GPU_SWEEP_V1'
FLAGS = ('context', 'bus', 'g', 'f', 's', 'cost_sidecar')
SCIENTIFIC_FIELDS = (*FLAGS, 'init_alpha', 'backend', 'power_flow_backend', 'candidate_id', 'candidate_config', 'reward_critic_mode')
FULL111_EFFECTIVE_SHA256 = 'f6cf476e9f1a0bf2ca09f3f45956c158a68cd8af9c2a21e0a1d5d35b7f48ee33'
_LEGACY = None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def legacy():
    global _LEGACY
    if _LEGACY is None:
        sys.path[:0] = [str(HERE / 'runtime'), str(HERE), str(ROUND3_RUNTIME), str(LEGACY), str(INHERITED), str(PROJECT / 'source'), str(PROJECT)]
        spec = importlib.util.spec_from_file_location('_round4_legacy_profile', LEGACY / 'cpu_profile.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.SCHEMA = SCHEMA
        _LEGACY = module
    return _LEGACY


def context():
    return legacy().context()


def family(job):
    if job.get('cost_sidecar') or any(job.get(x) for x in ('g', 'f', 's')):
        return 'gfs'
    return 'graph' if job.get('bus') or job.get('context') else 'base'


def semantic_identity(job):
    return {k: job[k] for k in SCIENTIFIC_FIELDS}


def normalize_job(public, path, *, engineering_stop=None):
    """Expand source identities without changing the user's frozen job file."""
    required = {'job_id', 'stage', 'seed', 'candidate_id', 'candidate_config', 'reward_critic_mode', *FLAGS, 'init_alpha', 'backend',
                'power_flow_backend', 'epochs', 'root', 'output_root', 'recipe_source'}
    missing = required - set(public)
    if missing:
        raise ValueError('Missing job fields: ' + ', '.join(sorted(missing)))
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}', public['job_id']):
        raise ValueError('Invalid job_id')
    if public.get('schema', SCHEMA) != SCHEMA:
        raise ValueError('Unsupported job schema')
    if not isinstance(public['candidate_config'], dict):
        raise ValueError('candidate_config must describe the actual Round4 mechanism')
    from round4_plan import CELLS, full_config, validate_job
    cell = CELLS.get(public['candidate_id'])
    if cell is None or public['candidate_config'] != full_config(public['candidate_id']):
        raise ValueError('Round4 requires one of the four fixed factorial cells')
    if public['reward_critic_mode'] != cell['reward_critic_mode']:
        raise ValueError('Reward critic mode differs from factorial cell')
    if not public['context'] or not public['bus'] or not public['cost_sidecar'] or public['g'] or public['f']:
        raise ValueError('Round4 holds Context+Bus+Cost sidecar on and G/F off')
    if public['s'] != (cell['safety_mode'] == 'independent_encoder') or public['init_alpha'] != .05:
        raise ValueError('Safety/temperature differs from registered factorial recipe')
    if any(type(public[k]) is not bool for k in FLAGS):
        raise ValueError('All architecture flags must be JSON booleans')
    if any(public[k] for k in ('g', 'f', 's')) and not public['cost_sidecar']:
        raise ValueError('GFS jobs retain the matched Cost estimator in every cell')
    if public['f'] and not public['bus']:
        raise ValueError('Original dynamic federation requires the global Bus encoder')
    if type(public['seed']) is not int or not 0 <= public['seed'] < 2**31 - 1000:
        raise ValueError('Invalid seed')
    if public['init_alpha'] not in (.02, .05):
        raise ValueError('Only the registered .02/.05 initial temperatures are allowed')
    if public['backend'] not in ('cpu', 'cuda') or public['power_flow_backend'] not in ('pandapower_cpu', 'cuda'):
        raise ValueError('Unknown neural or power-flow backend')
    if public['power_flow_backend'] == 'cuda' and public['backend'] != 'cuda':
        raise ValueError('CUDA power flow requires the registered CUDA worker')
    continuation = public.get('continuation_from_manifest')
    if public['epochs'] != 200 or continuation:
        raise ValueError('Round4 is registered for fresh 200-epoch runs only; 400-epoch continuation is not enabled')
    if continuation and public.get('continuation_lr_policy') != 'hold_parent_final_lrs':
        raise ValueError('Continuation must hold the parent final optimizer learning rates')
    root, output = Path(public['root']).expanduser().resolve(), Path(public['output_root']).expanduser().resolve()
    if output == root or root not in output.parents:
        raise ValueError('Output must be a dedicated child of the registered root')
    if engineering_stop is not None:
        if public['stage'] != 'engineering':
            raise ValueError('Engineering stop is allowed only for a separate engineering job')
        allowed = range(22, 25)
        if engineering_stop not in allowed:
            raise ValueError('Engineering stop must cross warmup or exercise a continuation update')
    elif public['stage'] == 'engineering':
        raise ValueError('Engineering jobs require --engineering-stop-epochs')
    if engineering_stop is None:
        validate_job(path)
        claimed = public.get('job_lock_sha256')
        if not claimed or claimed != digest({k: v for k, v in public.items() if k != 'job_lock_sha256'}):
            raise ValueError('Formal job must have an intact immutable job lock')
        from round4_plan import load_plan
        plan = load_plan(root)
        if public.get('plan_lock_sha256') != plan['plan_sha256']:
            raise ValueError('Formal job belongs to another frozen plan')
    template = PROJECT.parent / 'frozen_run_configs/case69_S0_seed689509.json'
    from cpu_jobs import make_job
    # This only constructs and hashes an identity; it does not reserve or run an
    # old formal job. The scientific/public fields remain attached below.
    arm = 'B2_BUS' if public['bus'] else 'B1_CONTEXT' if public['context'] else 'B0_ENTRY_S0'
    job = make_job(PACKAGE, output, public['job_id'], public['seed'], engineering_stop or public['epochs'], arm)
    job.update(copy.deepcopy(public))
    job.update(schema=SCHEMA, case=69, root=str(root), output_root=str(output),
               arm=arm if family(public) != 'gfs' else 'FOLLOWUP_GFS',
               candidate_id=public.get('candidate_id', public['job_id']),
               public_job_sha256=sha(path), public_job_content_sha256=digest(public),
               public_stage=public['stage'], stage='smoke' if engineering_stop else public['stage'],
               seed_role=public.get('seed_role', public['stage']), stop_epochs=engineering_stop or public['epochs'],
               rung_epochs=[] if engineering_stop else ([250, 300, 400] if continuation else [80, 140, 200]),
               validation_scene_count=5, stage_final_test=False,
               resume_interval_epochs=10, keep_completed_resume=True,
               template_sha256=sha(template), template_rel=template.relative_to(PACKAGE).as_posix())
    # Assert the recipe reference bytes instead of trusting a user label.
    from cpu_recipe import canonical_parameters, recipe_reference
    reference = recipe_reference(PACKAGE)
    recipe = Path(str(public['recipe_source']))
    if not recipe.is_absolute():
        recipe = PACKAGE / recipe
    canonical_recipe = PACKAGE / '11_single_gpu_fullcuda/verification/mixed22/FROZEN_MECHANISM_SELECTION.json'
    if recipe.resolve() == canonical_recipe.resolve():
        if sha(recipe) != reference['files'][canonical_recipe.relative_to(PACKAGE).as_posix()]:
            raise ValueError('Frozen recipe source bytes changed')
    else:
        actual = json.loads(recipe.read_text())
        if (actual.get('job_id') != 'case69_gpu_factor_g1f1s1_seed265443577_factorial'
                or digest(actual.get('effective_options')) != FULL111_EFFECTIVE_SHA256):
            raise ValueError('recipe_source is not the verified actual Full111 configuration')
    job['parameters'] = {**canonical_parameters(PACKAGE), 'init_alpha': float(job['init_alpha'])}
    job['gate_receipt'] = str(public.get('gate_receipt') or root / 'gates' / ('runtime_' + public['backend'] + '_' + public['power_flow_backend'] + '.json'))
    return job


def configure(job, path, helper, transform, *, threads=1):
    from cpu_recipe import canonical_parameters
    template = PACKAGE / job['template_rel']
    synthetic = copy.deepcopy(job)
    synthetic['arm'] = 'B2_BUS' if job['bus'] else 'B1_CONTEXT' if job['context'] else 'B0_ENTRY_S0'
    synthetic['power_flow'] = {'backend': 'pandapower_cpu', 'tolerance_mva': 1e-10, 'numba': False}
    old = legacy()
    old.configure(job=synthetic, job_path=Path(path).resolve(), package=PACKAGE, project=PROJECT,
                  template_path=template, helper_identity=helper, transform=transform,
                  device='cpu', threads=threads)
    ctx = old.context()
    profile = ctx['profile']
    if family(job) == 'gfs':
        effective = ctx['base'].effective_options({**ctx['template'], 'entrypoint': 'train_gnn'})
        frozen = json.loads((PACKAGE / '11_single_gpu_fullcuda/verification/mixed22/FROZEN_MECHANISM_SELECTION.json').read_text())
        effective.update(frozen['full_parameters'])
        effective.update(retune_gradient_diagnostics=True,
                         dynamic_actor_method=(ctx['base'].FEDERATION if job['f'] else 'control_none_local'),
                         mixer_disable_gat=not job['g'], safe_rl_enabled=True, safe_rl_r2_enabled=True,
                         retune_actor_safety_enabled=job['s'], r2_actor_safety_enabled=job['s'],
                         lagrangian_constrained=job['s'], safe_rl_protocol_id=SCHEMA)
        if not job['s']:
            effective.update(safe_rl_stage='cost_critic_only', safe_rl_method_identity=COST_ESTIMATOR_METHOD,
                             initial_lambda=None, lambda_lr=None, development_constraint_budget=None,
                             safe_rl_dual_sampling_semantics='REPLAY_OCCUPANCY', safe_rl_constraint_semantics_id='')
    else:
        effective = dict(profile['effective_options'])
    effective.update(use_context=job['context'], use_bus_gnn=job['bus'], init_alpha=job['init_alpha'],
                     topology_seed=job['seed'], dist_seed=job['seed'])
    profile.update(schema=SCHEMA, entrypoint='train_gnn', arm=job['arm'], full_safety=job['cost_sidecar'],
                   effective_options=effective, stage=job['stage'], seed_role=job['seed_role'],
                   stop_epochs=job['stop_epochs'], engineering_stop_steps=job['stop_epochs'] * 96,
                   validation_epochs=job['rung_epochs'] or [job['stop_epochs']],
                   checkpoint_epochs=[job['stop_epochs']], scheduler_horizon_epochs=job['epochs'])
    profile['inactive_requested_parameters'] = {}
    profile['mechanism_contract'] = {
        'native_S0': False, 'entry_equivalent_S0': family(job) == 'base',
        'context_enabled': job['context'], 'bus_gcn_enabled': job['bus'],
        'regional_gat_reward_and_cost': job['g'], 'dynamic_actor_federation': job['f'],
        'actor_safety_coupling': job['s'], 'cost_estimator_enabled': job['cost_sidecar'],
        'dual_optimizer_enabled': job['s'] and job['candidate_config'].get('safety_mode') != 'fixed',
        'native_CI_EI_source_loop_preserved': False,
        'base_algorithm': 'September CI/EI with explicitly isolated Round4 learning extensions',
        'round3_candidate_config': copy.deepcopy(job['candidate_config']),
        'cost_target_type': effective.get('cost_target_type'),
        'cost_n_step_horizon': effective.get('cost_n_step_horizon'),
        'federation_numeric_locks_preserved': job['candidate_config'].get('federation_mode', 'none') == 'none',
    }
    if job['cost_sidecar']:
        profile['development_constraint_budget'] = effective['development_constraint_budget']
    ctx.update(job=job, device=job['backend'], job_sha256=sha(path),
               parameter_sha256=digest({'legacy_effective_options': effective, 'candidate_config': job['candidate_config']}),
               public_job_path=str(Path(path).resolve()))
    profile['round3_candidate_config'] = copy.deepcopy(job['candidate_config'])
    return ctx


def load_profile(path, entrypoint):
    verified = legacy().load_profile(path, entrypoint)
    ctx = context()
    # Opts is constructed once for validation and once inside main(). Each
    # construction must see the same pinned parser inputs, even though the
    # public runtime metadata below records the transformed effective values.
    if '_round4_construction_profile' not in ctx:
        ctx['_round4_construction_profile'] = copy.deepcopy(verified)
    return copy.deepcopy(ctx['_round4_construction_profile'])


def validate_profile_arguments(args, profile):
    return legacy().validate_profile_arguments(args, profile)


def development_r2_config(profile):
    return legacy().development_r2_config(profile)


def validate_effective_options(opts, profile):
    # The old validator owns the original physics/scene/action/CI-EI invariants.
    # It hardcodes epochs200; validate a shallow view only for that one declared
    # continuation field, then assert the true parsed horizon below.
    expected_epochs = context()['job']['epochs']
    if opts.epochs != expected_epochs:
        raise ValueError('Parsed scheduler/training horizon differs from job')
    view = copy.copy(opts)
    view.epochs = 200
    if 'retune_actor_safety_enabled' in profile['effective_options']:
        # This development alias has no source CLI field. Bind it to the
        # actual R2 flag, so the legacy validator still rejects an S mismatch.
        actual_safety = getattr(opts, 'r2_actor_safety_enabled', None)
        if type(actual_safety) is not bool:
            raise ValueError('Actual R2 actor safety flag is unavailable')
        view.retune_actor_safety_enabled = actual_safety
    legacy().validate_effective_options(view, profile)
    if hasattr(view, 'retune_actor_safety_enabled'):
        opts.retune_actor_safety_enabled = view.retune_actor_safety_enabled
    for name in legacy().RETUNE_DEFAULTS:
        setattr(opts, name, getattr(view, name))
    opts.retune_gradient_trace_path = view.retune_gradient_trace_path
    required = {'actor_lr': .0003, 'critic_lr': .0003, 'entropy_ratio': .9,
                'retune_alpha_min': .001, 'actor_lr_floor_ratio': .2,
                'critic_lr_floor_ratio': .2, 'hidden_dim': 256, 'batch_size': 64,
                'auto_alpha': True, 'tau': .005, 'buffer_size': 100000, 'grad_clip': 1.}
    for name, value in required.items():
        if getattr(opts, name, None) != value:
            raise ValueError('Actual Opts recipe differs: ' + name)
    opts.r3_config = copy.deepcopy(context()['job']['candidate_config'])
    opts.r4_reward_critic_mode = context()['job']['reward_critic_mode']
    opts.r4_reward_critic_diagnostics_path = str(Path(context()['job']['output_root']) / 'reward_critic_diagnostics.jsonl')
    from r3_learning import apply_round3_options
    apply_round3_options(opts)
    # Preserve how the pinned parser constructed Opts, then emit the effective
    # values AFTER the explicit Round4 transform. A fixed penalty must never
    # be reported as an active trainable dual in the result metadata.
    profile['legacy_constructed_options'] = copy.deepcopy(profile['effective_options'])
    effective = profile['effective_options']
    for name in tuple(effective):
        if hasattr(opts, name):
            effective[name] = copy.deepcopy(getattr(opts, name))
    effective.update(r2_fixed_penalty=bool(getattr(opts, 'r2_fixed_penalty', False)),
                     round3_candidate_config=copy.deepcopy(opts.r3_config),
                     r4_reward_critic_mode=opts.r4_reward_critic_mode)
    if opts.r3_config['safety_mode'] == 'fixed':
        inactive = ('initial_lambda', 'lambda_lr', 'development_constraint_budget')
        profile['inactive_requested_parameters'].update({name: profile['legacy_constructed_options'].get(name) for name in inactive})
        for name in inactive:
            setattr(opts, name, None)
            effective[name] = None
        profile['development_constraint_budget'] = None
    contract = profile['mechanism_contract']
    graph_mode = opts.r3_config['graph_mode']
    contract['regional_graph_mode'] = graph_mode
    contract['regional_branch_enabled'] = context()['job']['g']
    contract['regional_gat_reward_and_cost'] = (
        context()['job']['g'] and graph_mode in ('original', 'boundary_gat'))
    contract['fixed_electrical_propagation'] = graph_mode == 'fixed_electrical'
    contract['boundary_features_enabled'] = graph_mode in ('boundary_mlp', 'boundary_gat')
    contract['dual_optimizer_enabled'] = bool(opts.lagrangian_constrained)
    contract['reward_critic_mode'] = opts.r4_reward_critic_mode
    contract['independent_reward_value_chains'] = 2 if opts.r4_reward_critic_mode == 'twin' else 1
    context()['parameter_sha256'] = digest({'actual_effective_options': effective,
                                            'candidate_config': opts.r3_config})
    profile['round3_actual_options'] = {
        'candidate_config': copy.deepcopy(opts.r3_config),
        'r2_fixed_penalty': bool(getattr(opts, 'r2_fixed_penalty', False)),
        'lagrangian_constrained': bool(getattr(opts, 'lagrangian_constrained', False)),
        'r2_actor_safety_enabled': bool(getattr(opts, 'r2_actor_safety_enabled', False)),
    }
    profile['round4_actual_options'] = {'reward_critic_mode': opts.r4_reward_critic_mode,
                                      'safety_mode': opts.r3_config['safety_mode']}
    context()['profile'] = copy.deepcopy(profile)


class DevelopmentTraceWriter:
    def __init__(self, path):
        self._writer = legacy().DevelopmentTraceWriter(path)

    def append(self, value):
        return self._writer.append(value)


def training_arguments():
    ctx, old = context(), legacy()
    job, effective = ctx['job'], ctx['profile']['effective_options']
    from q1_vvc_protocol import protocol_sha256
    output = Path(job['output_root'])
    args = ['--sac_rf_profile', str(ctx['job_path']), '--case', '69', '--seed', str(job['seed']),
            '--epochs', str(job['epochs']), '--device', job['backend'], '--profile_seed', str(job['seed']),
            '--topology_seed', str(job['seed']), '--dist_seed', str(job['seed']),
            '--action_protocol', 'reactive_only_vvc', '--protocol_id', ctx['base'].PHYSICS_ID,
            '--protocol_hash', protocol_sha256(protocol_id=ctx['base'].PHYSICS_ID),
            '--profile_scenario', 'nominal', '--profile_horizon', '96', '--scenario_protocol', 'seeded_daily_v1',
            '--safety_mode', 'metrics', '--profile_load_multiplier', '1.0',
            '--code_hash', ctx['execution_sha256'], '--log_dir', str(output / 'tensorboard'),
            '--save_dir', str(output / 'unused_legacy_checkpoints'), '--exp_name', job['job_id'], '--attempt_id', 'attempt_001']
    for name in sorted(old.CLI_PARAMETERS):
        args += ['--' + name, str(effective[name])]
    for name in sorted(old.GNN_NUMERIC_PARAMETERS):
        args += ['--' + name, str(effective[name])]
    for name in sorted(old.GNN_BOOLEAN_PARAMETERS):
        args.append('--' + name if effective[name] else '--no_' + name)
    args += ['--partition_seed', '0', '--fed_mode', 'none']
    if not job['context']:
        args.append('--no_context')
    if not job['bus']:
        args.append('--no_bus_gnn')
    if job['backend'] == 'cuda' or job['cost_sidecar']:
        args.append('--portable_device_runtime')
    if job['cost_sidecar']:
        args += ['--fed_trace_path', str(output / 'federation.jsonl'),
                 '--dynamic_actor_method', effective['dynamic_actor_method'],
                 '--fed_round_every', '10', '--fed_alpha', '.3', '--fed_personalized_topo_beta', '.35',
                 '--fed_similarity_temperature', '2', '--fed_self_weight_floor', '.7',
                 '--safe_rl_enabled', '--safe_rl_stage', effective['safe_rl_stage'],
                 '--cost_value_architecture', effective['cost_value_architecture'],
                 '--safe_rl_dual_sampling_semantics', effective['safe_rl_dual_sampling_semantics'],
                 '--safe_rl_constraint_semantics_id', effective['safe_rl_constraint_semantics_id']]
    return args
