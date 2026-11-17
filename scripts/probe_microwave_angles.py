"""Post-hoc door-angle intervention, separate from official validation scores."""
import argparse
import json
import pickle
from pathlib import Path
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
import numpy as np
from stable_baselines3 import PPO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run/'manifest.json').read_text())
    config = manifest['config']
    if (config['task'] != 'close_microwave' or config['observation_mode'] != 'proprio8'
            or config['fingerprint'] != fingerprint()):
        raise ValueError('Require a compatible robot-only microwave checkpoint')
    if json.loads((args.run/'complete.json').read_text())['timesteps'] != config['steps']:
        raise ValueError('Require completed fixed-budget run')
    model = PPO.load(args.run/'final_model.zip', device='cpu')
    with (args.run/'final_vecnormalize.pkl').open('rb') as stream:
        normalizer = pickle.load(stream)
    normalizer.training = False
    env = LadderEnv('close_microwave', 'validation', config['horizon'])
    records, observations, first_actions = [], [], []
    try:
        for angle in (-2.05, -1.85, -1.65, -1.45, -1.30):
            env.reset(seed=10000, options={'initial_state_id':30})
            env.native.sim.data.set_joint_qpos(env.joint, angle)
            env.native.sim.forward()
            obs = env._observation()
            assert not env.control.check_success()
            observations.append(obs.copy())
            total = 0.0
            for step in range(config['horizon']):
                action,_ = model.predict(normalizer.normalize_obs(obs[None]), deterministic=True)
                if step == 0: first_actions.append(action[0].copy())
                obs,reward,done,truncated,info = env.step(action[0])
                total += reward
                if done or truncated: break
            records.append({'intervened_initial_door_angle_rad':angle,'steps':step+1,
                            'return':total,'final':info})
    finally:
        env.close()
    for obs in observations: np.testing.assert_array_equal(obs, observations[0])
    for action in first_actions: np.testing.assert_array_equal(action, first_actions[0])
    report = {'kind':'post_hoc_counterfactual_diagnostic_not_official_validation',
              'robot_initial_state_id':30,'reset_seed':10000,'model_seed':manifest['seed'],
              'budget':config['steps'],'intervention':'door qpos only after reset; all qvel and robot state held fixed',
              'identical_initial_state8':True,'identical_first_policy_action':True,
              'initial_state8':observations[0].tolist(),'first_action':first_actions[0].tolist(),
              'records':records,
              'limits':'Single trained seed and one robot initialization. Later proprioception can differ through contact; this does not prove visual necessity.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream: json.dump(report,stream,indent=2)
    print([(r['intervened_initial_door_angle_rad'],r['final']['is_success'],r['steps']) for r in records])


if __name__ == '__main__':
    main()
