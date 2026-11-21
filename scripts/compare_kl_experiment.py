"""Compare all final KL-intervention seeds with their audited native controls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

from compare_drawer_rewards import read_group
from optimizer_logs import read_updates


EXPERIMENT_FIELDS = {
    'experiment', 'target_kl', 'control_config', 'control_config_sha256',
    'control_runs', 'control_manifest_sha256', 'ppo_parameters', 'experiment_source_sha256',
}


def check_pair(control_config, treatment_config, control, treatment):
    """Compare every remaining protocol field and every explicit PPO parameter."""
    if treatment_config.get('experiment') == 'drawer_visual_sparse_target_kl_v1':
        from rl_project.sparse_kl_train import validate_config
        from rl_project.paths import ROOT
        validate_config(treatment_config)
        if (treatment_config['engineering_smoke']
                or control_config!=json.loads((ROOT/treatment_config['control_config']).read_text())
                or sorted(control)!=control_config['seeds'] or sorted(treatment)!=sorted(control)):
            raise ValueError('Unpaired or engineering sparse reward experiment')
        for seed in control:
            if (treatment[seed]['ppo']!=control[seed]['ppo']
                    or sorted(control[seed]['final'])!=sorted(treatment[seed]['final'])):
                raise ValueError('PPO or evaluation states changed with sparse reward')
        return
    if treatment_config.get('experiment') == 'bowl_bc_reuse_low_learning_rate_v1':
        from rl_project.bc_lr_train import check_protocol,validate_config
        validate_config(treatment_config)
        check_protocol(control_config,treatment_config)
        if treatment_config['engineering_smoke'] or sorted(control)!=control_config['seeds'] or sorted(treatment)!=sorted(control):
            raise ValueError('Unpaired or engineering reused-BC comparison')
        for seed in control:
            expected=dict(control[seed]['ppo'],learning_rate=3e-5)
            if treatment[seed]['ppo']!=expected or sorted(control[seed]['final'])!=sorted(treatment[seed]['final']):
                raise ValueError('A PPO option other than learning rate changed')
        return
    if treatment_config.get('experiment') == 'bowl_bc_initialized_ppo_v1':
        from rl_project.bc_train import check_protocol,validate_config
        validate_config(treatment_config)
        check_protocol(control_config,treatment_config)
        if treatment_config['engineering_smoke'] or sorted(control)!=control_config['seeds'] or sorted(treatment)!=sorted(control):
            raise ValueError('Unpaired or engineering BC comparison')
        for seed in control:
            if treatment[seed]['ppo']!=control[seed]['ppo'] or sorted(control[seed]['final'])!=sorted(treatment[seed]['final']):
                raise ValueError('PPO or evaluation states changed with BC')
        return
    if treatment_config.get('experiment') == 'bowl_prefix_curriculum_target_kl_v1':
        from rl_project.curriculum_train import check_protocol
        check_protocol(control_config,treatment_config)
        if sorted(control)!=control_config['seeds'] or sorted(treatment)!=sorted(control):
            raise ValueError('Unpaired curriculum seeds')
        for seed in control:
            if treatment[seed]['ppo']!=control[seed]['ppo'] or sorted(control[seed]['final'])!=sorted(treatment[seed]['final']):
                raise ValueError('PPO or evaluation states changed with curriculum')
        return
    if treatment_config.get('experiment') == 'bowl_native224_siglip_target_kl_v1':
        from rl_project.siglip_resolution_train import check_protocol
        check_protocol(control_config,treatment_config)
        if sorted(control)!=control_config['seeds'] or sorted(treatment)!=sorted(control):
            raise ValueError('Unpaired resolution experiment seeds')
        for seed in control:
            if treatment[seed]['ppo']!=control[seed]['ppo']:
                raise ValueError('PPO changed in native-resolution comparison')
            if sorted(control[seed]['final'])!=sorted(treatment[seed]['final']):
                raise ValueError('Unpaired resolution validation states')
        return
    if treatment_config.get('experiment') in ('bowl_gsde_target_kl_v1','bowl_squashed_gsde_target_kl_v1'):
        if treatment_config['experiment'] == 'bowl_squashed_gsde_target_kl_v1':
            from rl_project.squashed_gsde_train import check_protocol
            from rl_project.squashed_gsde import exploration_parameters
        else:
            from rl_project.gsde_train import check_protocol
            from rl_project.gsde import exploration_parameters
        check_protocol(control_config,treatment_config)
        if sorted(control) != control_config['seeds'] or sorted(treatment) != sorted(control):
            raise ValueError('Unpaired exploration experiment seeds')
        for seed in control:
            if treatment[seed]['ppo'] != exploration_parameters(control[seed]['ppo']):
                raise ValueError('More than declared exploration package changed')
            if sorted(control[seed]['final']) != sorted(treatment[seed]['final']):
                raise ValueError('Unpaired validation states')
        return
    if treatment_config.get('experiment') == 'bowl_frozen_siglip_target_kl_v1':
        from rl_project.siglip_train import check_protocol, projection_parameters
        check_protocol(control_config,treatment_config)
        if sorted(control) != control_config['seeds'] or sorted(treatment) != sorted(control):
            raise ValueError('Unpaired visual experiment seeds')
        for seed in control:
            if treatment[seed]['ppo'] != projection_parameters(control[seed]['ppo']):
                raise ValueError('More than visual representation changed')
            if sorted(control[seed]['final']) != sorted(treatment[seed]['final']):
                raise ValueError('Unpaired validation states')
        return
    if treatment_config.get('experiment') in ('bowl_grasp_clearance_target_kl_v1','bowl_edge_grasp_pose_target_kl_v1'):
        if treatment_config['experiment']=='bowl_edge_grasp_pose_target_kl_v1':
            from rl_project.grasp_pose_train import check_protocol
        else:
            from rl_project.grasp_clearance_train import check_protocol
        check_protocol(control_config, treatment_config)
        if sorted(control) != control_config['seeds'] or sorted(treatment) != sorted(control):
            raise ValueError('Unpaired reward experiment seeds')
        for seed in control:
            if treatment[seed]['ppo'] != control[seed]['ppo']:
                raise ValueError('PPO changed in reward comparison')
            if sorted(treatment[seed]['final']) != sorted(control[seed]['final']):
                raise ValueError('Unpaired validation states')
        return
    expected_experiment = {'open_drawer': 'drawer_visual_shaped_target_kl_v1',
                           'place_bowl': 'bowl_visual_shaped_target_kl_v1'}[control_config.get('task', 'open_drawer')]
    if (treatment_config.get('engineering_smoke') or treatment_config.get('target_kl') != .02
            or treatment_config.get('experiment') != expected_experiment
            or control_config != {k: v for k, v in treatment_config.items() if k not in EXPERIMENT_FIELDS}
            or sorted(control) != sorted(treatment)):
        raise ValueError('Unmatched or engineering protocols')
    for seed in control:
        expected = dict(control[seed]['ppo'], target_kl=.02)
        if treatment[seed]['ppo'] != expected:
            raise ValueError('More than target_kl changed in PPO')
        if sorted(control[seed]['final']) != sorted(treatment[seed]['final']):
            raise ValueError('Unpaired validation states')


def main():
    """Audit a completed intervention and its native control, then export all paired final results and diagnostic plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True, help='Completed baseline stage directory')
    parser.add_argument('--treatment', type=Path, required=True, help='Completed intervention directory')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    status = json.loads((args.treatment / 'status.json').read_text())
    if status['phase'] != 'complete' or status['active_pid'] is not None:
        raise ValueError('Wait for all training, audits and videos to finish')
    task = json.loads((args.control / 'audit/summary.json').read_text())['config']['task']
    treatment_config = json.loads((args.treatment / 'audit/summary.json').read_text())['config']
    sparse_reward_change = treatment_config.get('experiment') == 'drawer_visual_sparse_target_kl_v1'
    curriculum_change = treatment_config.get('experiment') == 'bowl_prefix_curriculum_target_kl_v1'
    bc_change = treatment_config.get('experiment') == 'bowl_bc_initialized_ppo_v1'
    bc_lr_change = treatment_config.get('experiment') == 'bowl_bc_reuse_low_learning_rate_v1'
    pose_change = treatment_config.get('experiment') == 'bowl_edge_grasp_pose_target_kl_v1'
    ca, control = read_group(args.control / 'audit', True, task,
        reward_variant='bowl_edge_grasp_pose_potential_v3' if curriculum_change or bc_change or bc_lr_change else 'bowl_grasp_clearance_potential_v2' if pose_change else None)
    reward_change = treatment_config.get('experiment') == 'bowl_grasp_clearance_target_kl_v1'
    vision_change = treatment_config.get('experiment') == 'bowl_frozen_siglip_target_kl_v1'
    resolution_change = treatment_config.get('experiment') == 'bowl_native224_siglip_target_kl_v1'
    exploration_change = treatment_config.get('experiment') == 'bowl_gsde_target_kl_v1'
    mapping_change = treatment_config.get('experiment') == 'bowl_squashed_gsde_target_kl_v1'
    cb, treatment = read_group(args.treatment / 'audit', not sparse_reward_change, task,
        reward_variant='bowl_edge_grasp_pose_potential_v3' if pose_change or curriculum_change or bc_change or bc_lr_change else 'bowl_grasp_clearance_potential_v2' if reward_change else None)
    trainer = 'kl_train.py' if task == 'open_drawer' else 'kl_bowl_train.py'
    if sparse_reward_change:
        trainer='sparse_kl_train.py'
    if curriculum_change:
        trainer='curriculum_train.py'
    if bc_change:
        trainer='bc_train.py'
    if bc_lr_change:
        trainer='bc_lr_train.py'
    if reward_change:
        trainer = 'grasp_clearance_train.py'
    if pose_change:
        trainer = 'grasp_pose_train.py'
    if vision_change:
        trainer = 'siglip_train.py'
    if exploration_change:
        trainer = 'gsde_train.py'
    if mapping_change:
        trainer = 'squashed_gsde_train.py'
    if resolution_change:
        trainer = 'siglip_resolution_train.py'
    check_pair(ca, cb, control, treatment)
    paired = json.loads((args.treatment / 'paired_protocol.json').read_text())
    expected_change = ({'reward': ['bowl_reach_place_potential_v1', 'bowl_grasp_clearance_potential_v2']}
                       if reward_change else {'target_kl': [None, .02]})
    if sparse_reward_change:
        expected_change={'reward':['drawer_reach_pull_potential_v1','original_sparse']}
    if bc_change:
        expected_change={'policy_initialization':['random',cb['bc_initialization']['kind']]}
    if bc_lr_change:
        expected_change={'learning_rate':[3e-4,3e-5]}
    if curriculum_change:
        expected_change={'training_initialization':['original_states',cb['curriculum']['kind']]}
    if pose_change:
        expected_change={'reward':['bowl_grasp_clearance_potential_v2','bowl_edge_grasp_pose_potential_v3']}
    if vision_change:
        expected_change = {'visual_representation': ['scratch_naturecnn_84','frozen_siglip_base16_224_from84_bf16_grid2x2']}
    if exploration_change:
        expected_change = {'exploration': ['independent_gaussian_std_init1',cb['exploration']['kind']]}
    if mapping_change:
        expected_change = {'squash_output': [False, True]}
    if resolution_change:
        expected_change = {'camera_render_shape': [[3,84,84],[3,224,224]]}
    if (paired['engineering_smoke'] or paired['algorithm_change'] != expected_change
            or [r['seed'] for r in paired['controls']] != ca['seeds']
            or [r['seed'] for r in paired['treatment']] != ca['seeds']):
        raise ValueError('Missing actual model parameter audit')
    seeds, episodes, curves, diagnostics, snapshots = [], [], {}, {}, {}
    marginal_noise = {} if exploration_change else None
    mapping_noise = {'control':{},'treatment':{}} if mapping_change else None
    for group, directory, cfg in [('control', args.control, ca), ('treatment', args.treatment, cb)]:
        curves[group] = list(csv.DictReader((directory / 'audit/curves.csv').open()))
        diagnostics[group] = {}
        with zipfile.ZipFile(directory / 'audit/evidence.zip') as archive:
            for seed in ca['seeds']:
                run = directory / 'runs' / f'seed{seed}'
                manifest = archive.read(f'seed{seed}/manifest.json')
                m = json.loads(manifest)
                if m['project_dirty'] or (run / 'manifest.json').read_bytes() != manifest:
                    raise ValueError('Dirty source or live manifest differs from audited evidence')
                if group == 'control':
                    if (hashlib.sha256(manifest).hexdigest() != cb['control_manifest_sha256'][str(seed)]
                            or m['config_sha256'] != cb['control_config_sha256']):
                        raise ValueError('Not the prespecified control')
                elif hashlib.sha256(archive.read(f'seed{seed}/source/{trainer}')).hexdigest() != cb['experiment_source_sha256']:
                    raise ValueError('Intervention source mismatch')
                audited = next(r for r in paired['controls' if group == 'control' else 'treatment'] if r['seed'] == seed)
                for name, key in [('final_model.zip', 'model_sha256'), ('final_vecnormalize.pkl', 'normalization_sha256')]:
                    if hashlib.sha256((run / name).read_bytes()).hexdigest() != audited[key]:
                        raise ValueError('Model differs from actual parameter audit')
                progress = run / 'progress.csv'
                rows = read_updates(progress, cfg['steps'])
                snapshots[f'{group}/seed{seed}/progress.csv'] = progress.read_bytes()
                diagnostics[group][seed] = rows
                if mapping_change:
                    noise_path = run/'action_noise.csv'
                    raw_noise = noise_path.read_bytes()
                    if raw_noise != archive.read(f'seed{seed}/action_noise.csv'):
                        raise ValueError('Action distribution trace changed after audit')
                    snapshots[f'{group}/seed{seed}/action_noise.csv'] = raw_noise
                    mapping_noise[group][seed] = list(csv.DictReader(noise_path.open()))
                if group == 'treatment':
                    snapshots[f'{group}/seed{seed}/optimizer_steps.json'] = (run / 'optimizer_steps.json').read_bytes()
                    if exploration_change:
                        noise_path = run/'action_noise.csv'
                        raw_noise = noise_path.read_bytes()
                        if raw_noise != archive.read(f'seed{seed}/action_noise.csv'):
                            raise ValueError('Marginal-noise trace changed after audit')
                        snapshots[f'{group}/seed{seed}/action_noise.csv'] = raw_noise
                        marginal_noise[seed] = list(csv.DictReader(noise_path.open()))
    for seed in ca['seeds']:
        a, b = control[seed], treatment[seed]
        record = dict(seed=seed)
        for group, result in [('control', a), ('treatment', b)]:
            rows = diagnostics[group][seed]
            record[group] = {k: v for k, v in result.items() if k not in ('ppo', 'final')}
            record[group]['final_success_rate'] = statistics.mean(result['final'].values())
            record[group]['median_last_100_approx_kl'] = statistics.median(float(r['train/approx_kl']) for r in rows[-100:])
            record[group]['last_logged_action_std'] = float(rows[-1]['train/std'])
            if group == 'treatment' and exploration_change:
                record[group]['last_logged_sde_weight_std'] = record[group].pop('last_logged_action_std')
                record[group]['last_observed_marginal_action_std'] = float(marginal_noise[seed][-1]['marginal_std_mean'])
                record[group]['last_observed_expected_outside_bounds_fraction'] = float(marginal_noise[seed][-1]['expected_outside_bounds_fraction'])
            if mapping_change:
                record[group]['last_logged_sde_weight_std'] = record[group].pop('last_logged_action_std')
                noise = mapping_noise[group][seed][-1]
                record[group]['last_observed_latent_action_std'] = float(noise[
                    'marginal_std_mean' if group=='control' else 'latent_std_mean'])
                if group=='control':
                    record[group]['last_observed_expected_hard_clip_fraction'] = float(noise['expected_outside_bounds_fraction'])
                else:
                    for key in ('marginal_std_mean','expected_saturation_fraction',
                                'expected_inverse_clamp_fraction','quadrature_128_256_max_abs_difference'):
                        record[group]['last_observed_'+key] = float(noise[key])
            record[group]['last_logged_clip_fraction'] = float(rows[-1]['train/clip_fraction'])
        record['treatment']['optimizer_steps'] = json.loads(snapshots[f'treatment/seed{seed}/optimizer_steps.json'])
        record['difference_pp'] = 100 * (record['treatment']['final_success_rate'] - record['control']['final_success_rate'])
        seeds.append(record)
        for initial in sorted(a['final']):
            episodes.append(dict(seed=seed, initial_state_id=initial, control=a['final'][initial], treatment=b['final'][initial]))
    result = dict(seeds=seeds, mean_difference_pp=statistics.mean(r['difference_pp'] for r in seeds),
                  sample_sd_difference_pp=statistics.stdev(r['difference_pp'] for r in seeds),
                  primary='All fixed-budget final checkpoints; native validation states 30–39',
                  diagnostic_note='Include the final callback dump without a repeated time field. Ordinary logs refer to the preceding rollout update; the plot aligns each of the verified complete rollout updates to its consumed transitions. Logged approximate KL is not a recomputation of final-policy KL. Early stopping changes how many minibatches contribute to it and is not a hard KL bound.',
                  control_summary_sha256=hashlib.sha256((args.control / 'audit/summary.json').read_bytes()).hexdigest(),
                  treatment_summary_sha256=hashlib.sha256((args.treatment / 'audit/summary.json').read_bytes()).hexdigest())
    if curriculum_change:
        result['curriculum_note']='Training counts mix original and assisted starts; each seed includes an explicit breakdown and extra teacher costs. Primary validation always starts at original states without teacher actions.'
    if exploration_change:
        result['exploration_note'] = ('gSDE train/std is a noise-weight statistic, not marginal action std. '
            'The action-std plot uses analytical marginals on four current training observations at rollout starts and the final endpoint. '
            'Control Gaussian std is state independent. No equal-distribution or isolated temporal-correlation claim.')
    if mapping_change:
        result['action_mapping_note'] = ('Only squash_output changes in PPO parameters. Both curves show latent Gaussian std on current observations. '
            'Treatment bounded-action std is separately estimated by deterministic Gauss-Hermite quadrature, not the latent std. '
            'This changes action amplitudes and densities as well as the boundary map; it is not equal-variance exploration. '
            'FP32 tanh may saturate; inverse-clamp tail probability and quadrature convergence are retained diagnostics, not guarantees.')
    if resolution_change:
        result['camera_resolution_note'] = ('Only native camera resolution changes from 84 to 224; SigLIP still receives 224 pixels in both groups. '
            'Frozen weights, fixed image batch, precision, 2x2 readout, trainable projections and all PPO parameters remain matched. '
            'This is a native image resolution comparison, not a separate estimate of pretraining benefit.')
    if bc_change:
        result['bc_initialization_note']=('Treatment includes supervised actor/visual-feature/distribution initialization and training-demonstration normalization. '
            'BC-only evaluation uses the separately saved pre-PPO checkpoint; the curve at PPO step zero follows the first training reset. '
            'Supervised updates and teacher data/collection work are additional costs, not PPO transitions.')
        for row in seeds:
            row['treatment']['bc_initialization']=next(r['bc_initialization'] for r in paired['treatment'] if r['seed']==row['seed'])
    if bc_lr_change:
        result['bc_reuse_note']=('Both arms start from byte-identical BC policy and normalization checkpoints. '
            'Only subsequent PPO learning rate changes from 3e-4 to 3e-5; new supervised updates are zero. '
            'Historical demonstration and BC fitting costs are shared. Actual gradient counts and wall time may differ due to KL early stopping.')
        for row in seeds:
            audit=next(r for r in paired['treatment'] if r['seed']==row['seed'])
            if not audit['bc_reuse']['verified'] or audit['bc_reuse']['new_supervised_updates']!=0:
                raise ValueError('Unverified initialization reuse')
            row['treatment']['bc_reuse']=audit['bc_reuse']
            row['treatment']['bc_initialization']=audit['bc_initialization']
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    with (args.output / 'paired.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)
    with zipfile.ZipFile(args.output / 'optimizer_evidence.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        hashes = {}
        for path, content in snapshots.items():
            archive.writestr(path, content)
            hashes[path] = hashlib.sha256(content).hexdigest()
        archive.writestr('sha256.json', json.dumps(hashes, indent=2))
    plot(ca['seeds'], curves, diagnostics, args.output / 'paired_curves.png',
         marginal_noise=marginal_noise, mapping_noise=mapping_noise,
         labels=(('BC + PPO lr=3e-4', 'Same BC + PPO lr=3e-5') if bc_lr_change else
                 ('From-scratch PPO', 'BC-initialized PPO') if bc_change else
                 ('Shaped + KL', 'Sparse + KL') if sparse_reward_change else
                 ('Origin reach + grasp/lift', 'Edge pose + grasp/lift') if pose_change else
                 ('SigLIP from 84', 'SigLIP native 224') if resolution_change else
                 ('gSDE hard clip', 'gSDE tanh') if mapping_change else
                 ('Independent Gaussian', 'gSDE refresh=8') if exploration_change else
                 ('Scratch NatureCNN', 'Frozen SigLIP') if vision_change else
                 ('Reach/place reward', 'Grasp/clearance reward') if reward_change else None))
    print(json.dumps(result, indent=2))


def plot(seeds, curves, diagnostics, output, *, labels=None, marginal_noise=None, mapping_noise=None):
    """Plot every seed validation curve, approximate KL, clipping, and the applicable action-noise diagnostic."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(seeds), 4, figsize=(14, 8), sharex=True)
    labels = labels or ('No KL target', 'target_kl=0.02')
    for row, seed in enumerate(seeds):
        for group, color, label in [('control', '#667781', labels[0]), ('treatment', '#137d80', labels[1])]:
            values = {int(p['step']): float(p['success_rate']) for p in curves[group] if int(p['seed']) == seed}
            steps = sorted(values)
            axes[row, 0].plot(steps, [100*values[s] for s in steps], color=color, label=label)
            logs = diagnostics[group][seed]
            for col, key in enumerate(('train/approx_kl', 'train/clip_fraction', 'train/std'), start=1):
                if col == 3 and mapping_noise is not None:
                    rows = mapping_noise[group][seed]
                    field = 'marginal_std_mean' if group=='control' else 'latent_std_mean'
                    x,y = [int(r['step']) for r in rows], [float(r[field]) for r in rows]
                elif col == 3 and group == 'treatment' and marginal_noise is not None:
                    rows = marginal_noise[seed]
                    x,y = [int(r['step']) for r in rows], [float(r['marginal_std_mean']) for r in rows]
                else:
                    x,y = [r['optimizer_environment_steps'] for r in logs], [float(r[key]) for r in logs]
                axes[row, col].plot(x,y,color=color,label=label,linewidth=.8)
        axes[row, 0].set_ylabel(f'Seed {seed}')
        axes[row, 0].set_ylim(-3, 103)
        axes[row, 1].set_yscale('log')
        axes[row, 2].set_ylim(0, 1)
        for col in range(4):
            axes[row, col].grid(alpha=.2)
            if row == len(seeds)-1:
                axes[row, col].set_xlabel('Training transitions')
    std_title = 'Action std (observed marginals)' if marginal_noise is not None else 'Logged action std'
    if mapping_noise is not None:
        std_title = 'Latent Gaussian std (observed)'
    for col, title in enumerate(('Validation success (%)', 'Logged approximate KL', 'Logged clip fraction', std_title)):
        axes[0, col].set_title(title)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
