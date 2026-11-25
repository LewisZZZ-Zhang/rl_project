"""Paired stochastic BC/PPO training-state reward diagnostic; no native outcomes or reward-label fitting."""
import argparse,json,time
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image,ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,sha
from rl_project.learned_progress_env import FixedHorizonProgressEnv
from rl_project.shared_rl_vision import SharedRLVision
from rl_project.learned_completion_env import FrozenCompletionScore

SOURCE=ROOT/'outputs/completion_blind_training_v1'
BC=ROOT/'outputs/official_bc_shared_rl224_seed901'
PILOT=ROOT/'outputs/learned_completion_ppo_seed901_v1'
REWARD=ROOT/'outputs/completion_input_probes_v1/completion_input_probes.pt'

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def grouped_summary(pairs):
    if not pairs:return None
    ids=sorted({r['initial_state_id'] for r in pairs})
    deltas=np.asarray([np.mean([r['score_delta'] for r in pairs if r['initial_state_id']==sid]) for sid in ids])
    interval=None
    if len(ids)>1:
        rng=np.random.default_rng(901)
        samples=deltas[rng.integers(0,len(ids),size=(10000,len(ids)))].mean(1)
        interval=np.quantile(samples,[.025,.975]).tolist()
    return dict(episodes=len(pairs),initial_states=len(ids),bc_final_score=float(np.mean([r['bc_final_score'] for r in pairs])),
        ppo_final_score=float(np.mean([r['ppo_final_score'] for r in pairs])),mean_paired_delta=float(deltas.mean()),
        initial_states_with_negative_delta=int((deltas<0).sum()),exploratory_state_bootstrap_interval95=interval)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--policy',type=Path,default=PILOT);a=p.parse_args();pilot=a.policy.resolve()
    a.output=a.output.resolve();a.output.mkdir(exist_ok=False,parents=True)
    for folder in ['traces','videos']:(a.output/folder).mkdir()
    torch.set_num_threads(2);horizon=8 if a.smoke else 250
    source=json.loads((SOURCE/'summary.json').read_text());assert source['complete']
    assert sha(SOURCE/'private/mapping.json')==source['private_mapping_sha256'] and sha(SOURCE/'private/records.json')==source['private_records_sha256']
    mapping=json.loads((SOURCE/'private/mapping.json').read_text());records={r['clip_id']:r for r in json.loads((SOURCE/'private/records.json').read_text())}
    if a.smoke:mapping=mapping[:2]
    else:assert len(mapping)==60 and {(r['initial_state_id'],r['repeat']) for r in mapping}=={(sid,rep) for sid in range(30) for rep in range(2)}
    old=json.loads((BC/'training.json').read_text());new=json.loads((pilot/'training.json').read_text());new_protocol=json.loads((pilot/'protocol.json').read_text())
    assert old['complete'] and new['complete'] and not new['engineering_only']
    assert sha(BC/'bc_model.zip')==old['model_sha256'] and sha(pilot/'final_model.zip')==new['final_model_sha256']
    assert sha(BC/'bc_vecnormalize.pkl')==sha(pilot/'fixed_raw_vecnormalize.pkl')==old['norm_sha256']
    assert sha(REWARD)==new_protocol['completion_checkpoint_sha256']
    protocol=dict(engineering_only=a.smoke,source_sha256=sha(__file__),baseline_source_summary_sha256=sha(SOURCE/'summary.json'),
        bc_model_sha256=old['model_sha256'],ppo_model_sha256=new['final_model_sha256'],reward_checkpoint_sha256=sha(REWARD),
        candidate_path=str(pilot),candidate_bc_reference_kl_coefficient=new_protocol.get('bc_reference_kl_coefficient',0),
        horizon=horizon,pairs=len(mapping),episodes=2*len(mapping),action_steps=2*len(mapping)*horizon,reset_settling_steps=10*len(mapping),
        initial_states=[0] if a.smoke else list(range(30)),reset_and_action_seeds='Exactly original BC collection mapping; two policy samples share random numbers',
        pairing_check='Replay BC sampling and require all historical actions/states bitwise equal; candidate reset images/state equal; standardized action-noise difference<1e-5',
        diagnostic='Compare same frozen continuous objective C(T)-C(0), plus candidate-to-BC Gaussian KL on visited observations',
        primary='Mean paired endpoint score difference over all30 training initial states, both repetitions; also reward-fit0..23 vs reward-validation24..29',
        inference='Exploratory initial-state-cluster bootstrap10000, seed901; no population/generalization guarantee',
        native_success_queried=False,gradient_updates=0,reward_label_training_reuse=False,
        limitation='Diagnostic only, no true training-state success measured; adaptive research, correlated repetitions, not new held-out evaluation',started_at=time.time())
    write(a.output/'protocol.json',protocol)
    models={'bc':PPO.load(BC/'bc_model.zip',device='cuda'),'ppo':PPO.load(pilot/'final_model.zip',device='cuda')}
    for model in models.values():
        model.policy.set_training_mode(False);model.policy.requires_grad_(False)
        assert not model.use_sde and not model.policy.squash_output
        assert np.array_equal(model.action_space.low,np.full(7,-1)) and np.array_equal(model.action_space.high,np.ones(7))
    norm=VecNormalize.load(BC/'bc_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]));norm.training=False;norm.norm_reward=False
    rms=(norm.obs_rms['state'].mean.copy(),norm.obs_rms['state'].var.copy(),norm.obs_rms['state'].count)
    vision=SharedRLVision();scorer=FrozenCompletionScore(REWARD);env=FixedHorizonProgressEnv(horizon=horizon)
    pairs=[];episodes=[];videos=[];maximum_noise_error=0.;maximum_cached_score_error=0.
    try:
        for pair_index,item in enumerate(mapping):
            name=item['clip_id'];source_trace=SOURCE/'private'/f'{name}.npz';assert sha(source_trace)==records[name]['trace_sha256']
            with np.load(source_trace,allow_pickle=False) as z:reference_actions=z['actions'];reference_state=z['state'];reference_sim=z['simulator_states']
            common_noise=None;initial_images=None;pair_rows={}
            for kind in ['bc','ppo']:
                obs,_=env.reset(seed=item['reset_seed'],options={'initial_state_id':item['initial_state_id']})
                assert np.array_equal(obs['state'],reference_state[0]) and np.array_equal(env.native.sim.get_state().flatten(),reference_sim[0])
                images=np.stack([obs['agentview'],obs['wrist']])
                if kind=='bc':initial_images=images.copy()
                else:assert np.array_equal(images,initial_images)
                torch.manual_seed(item['action_seed']);torch.cuda.manual_seed_all(item['action_seed'])
                actions=[];noise=[];states=[];native=[];scores=[];kl_values=[];mean_differences=[]
                video=a.output/'videos'/f'state{item["initial_state_id"]}_repeat{item["repeat"]}.mp4'
                writer=imageio.get_writer(video,fps=20) if kind=='ppo' else None
                try:
                    for step in range(horizon+1):
                        state=obs['state'].copy();sim=env.native.sim.get_state().flatten().copy()
                        if kind=='bc':assert np.array_equal(state,reference_state[step]) and np.array_equal(sim,reference_sim[step])
                        states.append(state);native.append(sim)
                        encoded=vision.encoder.encode_observations(norm.normalize_obs({k:v[None] for k,v in obs.items()}))
                        pooled=np.stack([encoded['agentview'][0],encoded['wrist'][0]])
                        score=float(scorer.predict_pooled(pooled[None],state[None])[0]);scores.append(score)
                        with torch.inference_mode():
                            tensors=models[kind].policy.obs_to_tensor(encoded)[0]
                            db=models['bc'].policy.get_distribution(tensors);dp=models['ppo'].policy.get_distribution(tensors)
                            kl_values.append(float(torch.distributions.kl_divergence(dp.distribution,db.distribution).sum()))
                            mean_differences.append(float((dp.distribution.mean-db.distribution.mean).square().mean().sqrt()))
                            if step<horizon:
                                active=db if kind=='bc' else dp
                                raw=active.get_actions(deterministic=False)
                                noise.append(((raw-active.distribution.mean)/active.distribution.stddev).cpu().numpy()[0].copy())
                                action=np.clip(raw.cpu().numpy()[0],models[kind].action_space.low,models[kind].action_space.high)
                        if writer is not None:
                            canvas=Image.new('RGB',(448,256),'white');draw=ImageDraw.Draw(canvas)
                            draw.text((5,4),f'PPO train-state diagnostic | state{item["initial_state_id"]} repeat{item["repeat"]}',fill='black')
                            draw.text((5,17),f'Step{step} | learned C={score:.3f} (not native success)',fill='black')
                            for camera,key in enumerate(['agentview','wrist']):canvas.paste(Image.fromarray(obs[key].transpose(1,2,0)),(224*camera,32))
                            writer.append_data(np.asarray(canvas))
                        if step==horizon:
                            if kind=='bc' and not a.smoke:
                                cache_path=SOURCE/'cache'/f'{name}.pt';assert sha(cache_path)==records[name]['cache_sha256']
                                cache=torch.load(cache_path,map_location='cpu',weights_only=True)
                                assert np.array_equal(pooled,cache['pooled'].numpy()) and np.array_equal(state,cache['state'].numpy())
                                expected=float(scorer.predict_pooled(cache['pooled'].numpy()[None],cache['state'].numpy()[None])[0])
                                maximum_cached_score_error=max(maximum_cached_score_error,abs(score-expected));assert abs(score-expected)<1e-6
                            break
                        if kind=='bc':assert np.array_equal(action,reference_actions[step]),(name,step,'BC sampled action')
                        actions.append(action.copy());obs,reward,done,truncated,info=env.step(action)
                        assert reward==0 and done==(step+1==horizon) and not truncated and info=={}
                finally:
                    if writer is not None:writer.close()
                noise=np.stack(noise)
                if kind=='bc':common_noise=noise
                else:
                    error=float(np.max(np.abs(noise-common_noise)));maximum_noise_error=max(maximum_noise_error,error);assert error<1e-5
                    videos.append(dict(path=video.relative_to(ROOT).as_posix(),sha256=sha(video),frames=horizon+1))
                trace=a.output/'traces'/f'{kind}_state{item["initial_state_id"]}_repeat{item["repeat"]}.npz'
                np.savez_compressed(trace,actions=np.stack(actions),state=np.stack(states),simulator_states=np.stack(native),completion_score=np.asarray(scores),
                    standardized_action_noise=noise,candidate_to_bc_gaussian_kl=np.asarray(kl_values),policy_mean_action_rms_difference=np.asarray(mean_differences))
                row=dict(policy=kind,initial_state_id=item['initial_state_id'],repeat=item['repeat'],source_clip_id=name,initial_score=scores[0],final_score=scores[-1],
                    net_score=scores[-1]-scores[0],mean_candidate_to_bc_gaussian_kl=float(np.mean(kl_values)),
                    mean_action_rms_difference=float(np.mean(mean_differences)),trace_sha256=sha(trace))
                pair_rows[kind]=row;episodes.append(row)
            assert pair_rows['bc']['initial_score']==pair_rows['ppo']['initial_score']
            pair=dict(initial_state_id=item['initial_state_id'],repeat=item['repeat'],bc_final_score=pair_rows['bc']['final_score'],ppo_final_score=pair_rows['ppo']['final_score'],
                score_delta=pair_rows['ppo']['final_score']-pair_rows['bc']['final_score'],bc_visited_mean_kl=pair_rows['bc']['mean_candidate_to_bc_gaussian_kl'])
            pairs.append(pair);write(a.output/'pairs.json',pairs);write(a.output/'episodes.json',episodes)
            if (pair_index+1)%10==0 or a.smoke:print(json.dumps(dict(pairs_completed=pair_index+1,total=len(mapping),native_outcome_queries=0)),flush=True)
        frozen=scorer.close()
    finally:env.close();norm.close()
    assert np.array_equal(norm.obs_rms['state'].mean,rms[0]) and np.array_equal(norm.obs_rms['state'].var,rms[1]) and norm.obs_rms['state'].count==rms[2]
    assert sha(BC/'bc_model.zip')==old['model_sha256'] and sha(pilot/'final_model.zip')==new['final_model_sha256']
    assert all(p.grad is None and not p.requires_grad for model in models.values() for p in model.policy.parameters())
    results=dict(all_training_states=grouped_summary(pairs),reward_fit_states=grouped_summary([r for r in pairs if r['initial_state_id']<24]),
        reward_validation_states=grouped_summary([r for r in pairs if r['initial_state_id']>=24]))
    write(a.output/'videos.json',dict(videos=videos))
    write(a.output/'summary.json',dict(complete=True,engineering_only=a.smoke,results=results,bc_historical_actions_and_states_bitwise_equal=True,
        candidate_initial_images_and_states_equal=True,maximum_common_action_noise_difference=maximum_noise_error,maximum_bc_cached_score_error=maximum_cached_score_error,
        mean_candidate_to_bc_kl_on_bc_states=float(np.mean([r['bc_visited_mean_kl'] for r in pairs])),normalization_unchanged=True,
        policies_unchanged=True,native_outcome_queries=0,gradient_updates=0,reward_label_training_reuse=False,scorer=frozen,
        protocol_sha256=sha(a.output/'protocol.json'),pairs_sha256=sha(a.output/'pairs.json'),episodes_sha256=sha(a.output/'episodes.json'),finished_at=time.time()))
    print(json.dumps(dict(complete=True,engineering_only=a.smoke,results=results)),flush=True)

if __name__=='__main__':main()
