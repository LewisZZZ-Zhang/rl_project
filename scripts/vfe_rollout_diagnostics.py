"""Frozen VFE diagnostics on prespecified independent, fixed-horizon trajectories.

Historical BC/PPO policies are trajectory generators, not rule-free baselines.
Native success is recorded only for evaluation, never used for action selection,
episode stopping, reward construction, or trajectory selection.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'outputs/vfe_bowl_holdout45_5_bs64_3ep_seed901/checkpoints/latest.pt'
POLICIES = ROOT / 'outputs/frozen_reward_budget/formal/runs/seed701'
LANGUAGE = 'put the black bowl in the top drawer of the cabinet'
MODES = ['ppo', 'bc', 'ppo_pause', 'zero_action', 'random_action']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def collect(out, smoke):
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from rl_project.siglip_resolution import Native224LadderEnv
    from rl_project.frozen_bc_inputs import make_encoder, Raw224SpaceEnv
    from rl_project.ppo_aux_bc import AuxiliaryBCPPO
    from rl_project.proprio import ProprioObservation
    from robosuite.utils import transform_utils as T
    import robosuite.macros as macros

    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=False)
    ids = [30] if smoke else [30, 31, 32]
    modes = ['ppo', 'zero_action'] if smoke else MODES
    horizon = 3 if smoke else 250
    files = {kind: POLICIES / name for kind, name in {
        'ppo_model': 'final_model.zip', 'ppo_norm': 'final_vecnormalize.pkl',
        'bc_model': 'bc_model.zip', 'bc_norm': 'bc_vecnormalize.pkl'}.items()}
    hashes = {k: sha(v) for k, v in files.items()}
    protocol = dict(engineering_only=smoke, task=LANGUAGE, initial_state_ids=ids,
        split='historical policy validation states; independent of VFE demonstration evaluation; not a pristine final test',
        modes=modes, horizon=horizon, pause_action_indices=[60, 99],
        pause='zero EEF delta; repeat preceding gripper command; resume policy at step 100',
        random_action='independent uniform [-0.25,0.25] on all seven coordinates',
        reset_seed='10000 + state_id - 30', random_seed='20261124 + state_id',
        policy_origin='M20 seed701; historical rule-teacher BC and oracle-reward PPO; diagnostic sources only',
        policy_inputs='native224 upright RGB and normalized 8D proprio',
        vfe_inputs='native128 OpenGL RGB, no flip; original VFE HF processor resizes384; raw 8D proprio; fixed language',
        cameras=['agentview', 'robot0_eye_in_hand'], macros_image_convention=macros.IMAGE_CONVENTION,
        native_success_usage='evaluation logging only; no stopping, selection, reward, or policy input',
        fixed_vfe_checkpoint=str(CHECKPOINT.relative_to(ROOT)), vfe_checkpoint_sha256=sha(CHECKPOINT),
        source_sha256=sha(__file__), policy_files={k: str(v.relative_to(ROOT)) for k, v in files.items()},
        policy_sha256=hashes, created_at=time.time(), gradient_updates=0)
    assert macros.IMAGE_CONVENTION == 'opengl'
    write(out / 'protocol.json', protocol)  # fixed before any trajectories or scores
    encoder = make_encoder()
    models = {kind: AuxiliaryBCPPO.load(files[kind+'_model'], device='cuda') for kind in ('ppo', 'bc')}
    norms = {kind: VecNormalize.load(files[kind+'_norm'], DummyVecEnv([Raw224SpaceEnv])) for kind in models}
    for norm in norms.values():
        norm.training = False
        norm.norm_reward = False
    raw = Native224LadderEnv('place_bowl', 'validation', horizon, True)
    episodes = []
    try:
        for sid in ids:
            for mode in modes:
                observation, _ = raw.reset(seed=10000+sid-30, options={'initial_state_id': sid})
                rng = np.random.default_rng(20261124+sid)
                states, images, simulator_states, successes, actions = [], [], [], [], []

                def capture():
                    state = ProprioObservation.observation(raw, None)
                    # Match the official export's robot0_eef_quat -> quat2axisangle.
                    native_obs = raw.native._get_observations(force_update=True)
                    expected = np.concatenate([native_obs['robot0_eef_pos'],
                        T.quat2axisangle(native_obs['robot0_eef_quat']), native_obs['robot0_gripper_qpos']])
                    if not np.allclose(state, expected, atol=2e-6, rtol=0):
                        raise ValueError('Robot state differs from official export convention')
                    image = np.stack([raw.native.sim.render(width=128, height=128, camera_name=c)
                                      for c in protocol['cameras']])
                    assert image.shape == (2,128,128,3) and image.dtype == np.uint8
                    states.append(state)
                    images.append(image)
                    simulator_states.append(raw.native.sim.get_state().flatten().copy())
                    successes.append(bool(raw.control.check_success()))

                capture()
                xml = raw.native.sim.model.get_xml()
                for step in range(horizon):
                    if mode == 'zero_action':
                        action = np.zeros(7, np.float32)
                    elif mode == 'random_action':
                        action = rng.uniform(-.25, .25, 7).astype(np.float32)
                    elif mode == 'ppo_pause' and 60 <= step < 100:
                        action = np.zeros(7, np.float32)
                        action[-1] = actions[-1][-1]
                    else:
                        kind = 'bc' if mode == 'bc' else 'ppo'
                        normalized = norms[kind].normalize_obs({k: v[None] for k,v in observation.items()})
                        features = encoder.encode_observations(normalized)
                        action = models[kind].predict(features, deterministic=True)[0][0]
                    action = np.clip(np.asarray(action, np.float32), -1, 1)
                    assert action.shape == (7,) and np.isfinite(action).all()
                    # Bypass wrapper terminal semantics: every trajectory has H actions.
                    raw.control.step(action)
                    observation = raw._observation()
                    actions.append(action.copy())
                    capture()
                name = f'{mode}_state{sid}'
                path = out / (name+'.npz')
                np.savez_compressed(path, state=np.stack(states), images=np.stack(images),
                    actions=np.stack(actions), simulator_states=np.stack(simulator_states),
                    success=np.asarray(successes, dtype=np.bool_))
                (out / (name+'.xml')).write_text(xml)
                row = dict(name=name, mode=mode, initial_state_id=sid, frames=len(states),
                    actions=len(actions), ever_success=any(successes), end_success=successes[-1],
                    first_success=next((i for i,x in enumerate(successes) if x), None),
                    file=path.name, sha256=sha(path), xml_sha256=sha(out/(name+'.xml')))
                episodes.append(row)
                write(out / 'collection_progress.json', dict(episodes=episodes))
                print(json.dumps(row), flush=True)
    finally:
        raw.close()
        for norm in norms.values():
            norm.close()
    assert {k: sha(v) for k,v in files.items()} == hashes
    write(out / 'collection.json', dict(complete=True, protocol_sha256=sha(out/'protocol.json'),
          episodes=episodes, physical_action_steps=len(episodes)*horizon, gradient_updates=0))


def score(out):
    import csv
    import torch
    import av
    from PIL import Image, ImageDraw
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from vfe.model import ValueFunctionEstimator, VfeModelConfig
    from vfe.precision import configure_trainable_precision, forward_precision_context
    from vfe.data import VfeFrameDataset

    torch.set_num_threads(4)
    protocol = json.loads((out/'protocol.json').read_text())
    collection = json.loads((out/'collection.json').read_text())
    assert collection['complete'] and sha(out/'protocol.json') == collection['protocol_sha256']
    assert sha(CHECKPOINT) == protocol['vfe_checkpoint_sha256']
    target = out/'evaluation'
    target.mkdir(exist_ok=False)
    payload = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    config = VfeModelConfig.from_dict(payload['model_config'])
    assert not payload['run_config']['context_enabled'] and payload['run_config']['fp32_trainable_parameters']
    model = ValueFunctionEstimator(config)
    configure_trainable_precision(model, enabled=True)
    model.load_state_dict(payload['model_state'], strict=True)
    model = model.to('cuda').eval()
    for param in model.parameters():
        param.requires_grad_(False)
    del payload
    rows, summaries = [], []
    for episode in collection['episodes']:
        path = out/episode['file']
        assert sha(path) == episode['sha256']
        with np.load(path, allow_pickle=False) as z:
            images, state, success = z['images'], z['state'], z['success']
        assert len(images) == protocol['horizon']+1
        # Use the exact same tensor conversion as the demonstration dataset.
        tensor_images = torch.stack([torch.stack([
            VfeFrameDataset._image_to_tensor(None, camera, image_size=0) for camera in frame]) for frame in images])
        pred = []
        with torch.inference_mode():
            for start in range(0, len(images), 8):
                stop = min(start+8, len(images))
                with forward_precision_context('cuda', True):
                    logits = model(query_image=tensor_images[start:stop],
                        query_proprio=torch.from_numpy(state[start:stop]).to('cuda'),
                        language=[LANGUAGE]*(stop-start))
                pred.extend((model.expected_value(logits.float())+1).cpu().numpy().tolist())
        p = np.asarray(pred)
        assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
        for i, value in enumerate(pred):
            rows.append(dict(episode=episode['name'], frame=i, predicted_progress=value,
                native_success_eval_only=bool(success[i]), delta_progress=0. if i==0 else value-pred[i-1]))
        summary = dict(**episode, start=float(p[0]), end=float(p[-1]), maximum=float(p.max()),
            net_progress=float(p[-1]-p[0]), total_variation=float(np.abs(np.diff(p)).sum()),
            positive_delta_sum=float(np.maximum(np.diff(p),0).sum()),
            first_success_progress=None if episode['first_success'] is None else float(p[episode['first_success']]),
            pause_net_progress=float(p[100]-p[60]) if episode['mode']=='ppo_pause' and len(p)>100 else None)
        summaries.append(summary)
        fig, ax = plt.subplots(figsize=(8,4))
        ax.plot(p, label='Frozen VFE progress')
        ax.step(range(len(success)), success.astype(float), where='post', alpha=.4, label='Native success (evaluation only)')
        if episode['mode']=='ppo_pause':
            ax.axvspan(60,100,alpha=.12,color='orange',label='Fixed action pause')
        ax.set(xlabel='Executed actions', ylabel='Score', ylim=(-.05,1.05), title=episode['name'])
        ax.legend(); fig.tight_layout(); fig.savefig(target/(episode['name']+'.png'),dpi=150);plt.close(fig)
        with av.open(str(target/(episode['name']+'.mp4')), 'w') as container:
            stream = container.add_stream('libx264',rate=20)
            stream.width=512;stream.height=320;stream.pix_fmt='yuv420p';stream.options={'crf':'22'}
            for i,frame in enumerate(images):
                canvas=Image.new('RGB',(512,320),'white');draw=ImageDraw.Draw(canvas)
                draw.text((8,5),f"{episode['name']} | frame {i} | VFE {p[i]:.3f}",fill='black')
                draw.text((8,22),f"Native success (evaluation only): {bool(success[i])}",fill='black')
                for col,camera in enumerate(frame):
                    canvas.paste(Image.fromarray(camera[::-1].copy()).resize((256,256)),(col*256,48))
                for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(canvas),format='rgb24')):
                    container.mux(packet)
            for packet in stream.encode():container.mux(packet)
        print(json.dumps(summary),flush=True)
    with (target/'predictions.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    assert sha(CHECKPOINT) == protocol['vfe_checkpoint_sha256']
    write(target/'summary.json',dict(complete=True,engineering_only=protocol['engineering_only'],
        episodes=summaries,gradient_updates=0,checkpoint_unchanged=True,
        checkpoint_sha256=protocol['vfe_checkpoint_sha256'],protocol_sha256=sha(out/'protocol.json'),
        source_sha256=sha(__file__), prediction_semantics='linear-demo temporal progress, NOT success probability',
        no_rollout_linear_ground_truth=True, finished_at=time.time()))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['collect','score'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.stage=='collect':collect(args.output,args.smoke)
    else:score(args.output)
