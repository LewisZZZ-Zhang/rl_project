"""Verify saved PPO parameters and source against the matched native controls."""
import argparse
import json
from pathlib import Path
import pickle

from stable_baselines3 import PPO
from rl_project.kl_train import digest, validate_config
from rl_project.paths import ROOT


def check_model(run, config, params, seed, target):
    if config.get('experiment') in ('bowl_frozen_siglip_target_kl_v1','bowl_native224_siglip_target_kl_v1'):
        from rl_project.siglip_train import resolve_parameters
        params = resolve_parameters(params)
    model = PPO.load(run / 'final_model.zip', device='cpu')
    if (model.target_kl != target or model.num_timesteps != config['steps']
            or model.n_envs != config['envs'] or model.seed != seed):
        raise ValueError('Actual checkpoint seed, budget, envs or KL target mismatch')
    for key, expected in params.items():
        if key in ('seed', 'device', 'target_kl'):
            continue
        actual = getattr(model, key)
        if key in ('learning_rate', 'clip_range') and callable(actual):
            actual = actual(1.0)
        if actual != expected:
            raise ValueError(f'Actual checkpoint parameter mismatch: {key}')
    if (model.clip_range_vf is not None or not model.normalize_advantage
            or model.use_sde != params.get('use_sde',False)):
        raise ValueError('Unplanned PPO option')
    with (run / 'final_vecnormalize.pkl').open('rb') as stream:
        norm = pickle.load(stream)
    if (set(norm.obs_rms) != {'state'} or round(norm.obs_rms['state'].count) != config['steps'] + config['envs'] + config.get('bc_initialization',{}).get('selected_transitions',0)
            or norm.norm_reward or not norm.norm_obs):
        raise ValueError('Observation normalization or checkpoint pairing differs')
    if 'visual_representation' in config:
        shape = tuple(config['visual_representation']['camera_render_shape'])
        if any(norm.observation_space[c].shape!=shape for c in ('agentview','wrist')):
            raise ValueError('Saved raw camera normalization space differs from planned render size')
    return dict(seed=seed, target_kl=model.target_kl, steps=model.num_timesteps,
                model_sha256=digest(run / 'final_model.zip'),
                normalization_sha256=digest(run / 'final_vecnormalize.pkl'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate = validate_config
    trainer = 'kl_train.py'
    if config.get('experiment') == 'bowl_visual_shaped_target_kl_v1':
        from rl_project.kl_bowl_train import validate_config as validate
        trainer = 'kl_bowl_train.py'
    control_target = None
    change = {'target_kl': [None, .02]}
    sparse_reward_change = config.get('experiment') == 'drawer_visual_sparse_target_kl_v1'
    if sparse_reward_change:
        from rl_project.sparse_kl_train import validate_config as validate
        trainer = 'sparse_kl_train.py'
        control_target = .02
        change = {'reward': ['drawer_reach_pull_potential_v1','original_sparse']}
    if config.get('experiment') == 'bowl_grasp_clearance_target_kl_v1':
        from rl_project.grasp_clearance_train import validate_config as validate
        trainer = 'grasp_clearance_train.py'
        control_target = .02
        change = {'reward': ['bowl_reach_place_potential_v1', 'bowl_grasp_clearance_potential_v2']}
    if config.get('experiment') == 'bowl_frozen_siglip_target_kl_v1':
        from rl_project.siglip_train import validate_config as validate
        trainer = 'siglip_train.py'
        control_target = .02
        change = {'visual_representation': ['scratch_naturecnn_84', 'frozen_siglip_base16_224_from84_bf16_grid2x2']}
    if config.get('experiment') == 'bowl_auxiliary_bc_double_budget_v1':
        from rl_project.budget_train import validate_config as validate
        trainer = 'budget_train.py'
        control_target = .02
        change = {'ppo_transitions_per_seed': [config['budget_extension']['prefix_steps'],config['steps']]}
    if config.get('experiment') == 'bowl_ppo_auxiliary_bc_v1':
        from rl_project.aux_bc_train import validate_config as validate
        trainer = 'aux_bc_train.py'
        control_target = .02
        change = {'auxiliary_bc_coefficient':[0.,.1]}
    if config.get('experiment') == 'bowl_bc_reuse_low_learning_rate_v1':
        from rl_project.bc_lr_train import validate_config as validate
        trainer = 'bc_lr_train.py'
        control_target = .02
        change = {'learning_rate':[3e-4,3e-5]}
    if config.get('experiment') == 'bowl_bc_initialized_ppo_v1':
        from rl_project.bc_train import validate_config as validate
        trainer = 'bc_train.py'
        control_target = .02
        change = {'policy_initialization':['random',config['bc_initialization']['kind']]}
    if config.get('experiment') == 'bowl_prefix_curriculum_target_kl_v1':
        from rl_project.curriculum_train import validate_config as validate
        trainer = 'curriculum_train.py'
        control_target = .02
        change = {'training_initialization': ['original_states',config['curriculum']['kind']]}
    if config.get('experiment') == 'bowl_edge_grasp_pose_target_kl_v1':
        from rl_project.grasp_pose_train import validate_config as validate
        trainer = 'grasp_pose_train.py'
        control_target = .02
        change = {'reward': ['bowl_grasp_clearance_potential_v2', 'bowl_edge_grasp_pose_potential_v3']}
    if config.get('experiment') == 'bowl_gsde_target_kl_v1':
        from rl_project.gsde_train import validate_config as validate
        trainer = 'gsde_train.py'
        control_target = .02
        change = {'exploration': ['independent_gaussian_std_init1', config['exploration']['kind']]}
    if config.get('experiment') == 'bowl_squashed_gsde_target_kl_v1':
        from rl_project.squashed_gsde_train import validate_config as validate
        trainer = 'squashed_gsde_train.py'
        control_target = .02
        change = {'squash_output': [False, True]}
    if config.get('experiment') == 'bowl_native224_siglip_target_kl_v1':
        from rl_project.siglip_resolution_train import validate_config as validate
        trainer = 'siglip_resolution_train.py'
        control_target = .02
        change = {'camera_render_shape': [[3,84,84],[3,224,224]]}
    validate(config)
    control = json.loads((ROOT / config['control_config']).read_text())
    controls, treatment = [], []
    for seed in control['seeds']:
        run = ROOT / config['control_runs'] / f'seed{seed}'
        params = json.loads((run / 'manifest.json').read_text())['ppo']
        controls.append(check_model(run, control, params, seed, control_target))
    for seed in config['seeds']:
        run = args.runs / f'seed{seed}'
        manifest = json.loads((run / 'manifest.json').read_text())
        if (manifest['ppo'] != dict(config['ppo_parameters'], seed=seed)
                or manifest['config'] != config or manifest['config_sha256'] != digest(args.config)
                or digest(run / 'source' / trainer) != config['experiment_source_sha256']
                or (manifest['project_dirty'] and not config['engineering_smoke'])):
            raise ValueError('Intervention manifest/source mismatch')
        item = check_model(run, config, manifest['ppo'], seed, 0.02)
        if sparse_reward_change and digest(run/'source/kl_train.py')!=config['parent_experiment_source_sha256']:
            raise ValueError('Sparse ablation parent learner source changed')
        if 'grasp_pose' in config:
            sources={'grasp_pose_reward.py':config['reward_source_sha256'],
                     'grasp_clearance_reward.py':config['grasp_pose']['parent_reward_sha256'],
                     'grasp_clearance_train.py':config['grasp_pose']['parent_trainer_sha256']}
            if any(digest(run/'source'/name)!=expected for name,expected in sources.items()):
                raise ValueError('Grasp pose reward or inherited components changed')
        if 'curriculum' in config:
            from rl_project.curriculum_audit import audit_curriculum_run
            spec=config['curriculum']
            if any(digest(run/'source'/name)!=expected for name,expected in
                   [('curriculum_env.py',spec['source_sha256']),('curriculum_audit.py',spec['audit_source_sha256']),
                    ('grasp_pose_train.py',spec['parent_trainer_sha256'])]):
                raise ValueError('Curriculum source or control trainer changed')
            item['training_initialization']=audit_curriculum_run(run,config,seed)
        if 'bc_initialization' in config:
            from rl_project.bc_audit import audit_bc_run
            item['bc_initialization']=audit_bc_run(run,config,seed)
        if 'bc_reuse' in config:
            from rl_project.bc_lr_audit import audit_reuse
            item['bc_reuse']=audit_reuse(run,config,seed)
        if 'auxiliary_bc' in config:
            from rl_project.aux_bc_audit import audit_auxiliary
            item['auxiliary_bc']=audit_auxiliary(run,config,seed)
        if 'budget_extension' in config:
            from rl_project.budget_audit import audit_prefix
            item['budget_prefix']=audit_prefix(run,config,seed)
        updates = json.loads((run / 'optimizer_steps.json').read_text())
        maximum = config['steps'] // 1024 * 40
        if (updates['target_kl'] != .02 or updates['maximum_without_early_stop'] != maximum
                or not 0 < updates['optimizer_steps'] <= maximum):
            raise ValueError('Invalid measured optimizer step count')
        if 'visual_representation' in config:
            spec = config['visual_representation']
            checks = json.loads((run/'encoder_checks.json').read_text())
            if (checks['expected_weight_sha256'] != spec['expected_encoder_weight_sha256']
                    or checks['final_weight_sha256'] != spec['expected_encoder_weight_sha256']
                    or checks['frozen_parameters'] != spec['frozen_parameter_count']
                    or checks['trainable_encoder_parameters'] != 0
                    or checks['trainable_policy_parameters'] != spec['trainable_policy_parameter_count']
                    or digest(run/'source'/('siglip_resolution.py' if config.get('experiment')=='bowl_native224_siglip_target_kl_v1' else 'siglip_features.py')) != spec['source_sha256']):
                raise ValueError('Frozen encoder or projection differs from protocol')
            if config.get('experiment')=='bowl_native224_siglip_target_kl_v1':
                if (digest(run/'source/siglip_features.py')!=spec['parent_source_sha256']
                        or digest(run/'source/siglip_train.py')!=config['parent_experiment_source_sha256']
                        or manifest['image_shape']!=[3,224,224]):
                    raise ValueError('Inherited encoder or raw camera provenance differs')
            item['encoder_checks_sha256'] = digest(run/'encoder_checks.json')
        item['updates'] = updates
        if 'exploration' in config:
            squashed = config.get('experiment') == 'bowl_squashed_gsde_target_kl_v1'
            helper = 'squashed_gsde.py' if squashed else 'gsde.py'
            parent = 'gsde_train.py' if squashed else 'kl_bowl_train.py'
            if (digest(run/'source'/helper) != config['exploration']['source_sha256']
                    or digest(run/'source'/parent) != config['parent_experiment_source_sha256']):
                raise ValueError('Exploration helper or parent trainer changed')
        treatment.append(item)
    result=dict(controls=controls, treatment=treatment,
                engineering_smoke=config['engineering_smoke'], algorithm_change=change)
    if sparse_reward_change:
        secondary=json.loads((ROOT/config['secondary_control_config']).read_text())
        result['secondary_controls']=[]
        for seed in secondary['seeds']:
            run=ROOT/config['secondary_control_runs']/f'seed{seed}'
            params=json.loads((run/'manifest.json').read_text())['ppo']
            result['secondary_controls'].append(check_model(run,secondary,params,seed,None))
        result['secondary_algorithm_change']={'target_kl':[None,.02]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
