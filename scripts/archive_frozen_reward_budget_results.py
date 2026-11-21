"""Archive completed frozen-vision results, with actual model, trajectory and video verification."""
import argparse
import json
import statistics
from pathlib import Path
import shutil
import time
import zipfile
import imageio.v2 as imageio
import imageio_ffmpeg
import torch
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require,load_demonstrations
from rl_project.frozen_reward_budget_train import validate_config
from rl_project.frozen_reward_budget_audit import audit_prefix,rows as csv_rows,compare_rows
from audit_frozen_reward_stage import audit_run,final_rows
from run_frozen_reward_budget_controls import audit_control


def video_check(path,frames):
    """Verify actual video timing and report the decoded display shape."""
    require(imageio_ffmpeg.count_frames_and_secs(str(path))[0]==frames,'Video frame count changed')
    r=imageio.get_reader(path)
    try:require(r.get_meta_data()['fps']==20,'Video FPS changed');shape=list(r.get_data(0).shape)
    finally:r.close()
    return shape


def main():
    """Independently audit all budget, prefix, control, replay and video evidence before archiving."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--finish',type=Path,required=True)
    ap.add_argument('--progress',type=Path,required=True);ap.add_argument('--demos',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--engineering-validation',action='store_true',help='Exercise this archiver on completed engineering evidence; never publish as formal results');a=ap.parse_args()
    stage,finish,progress,demos=[p.resolve() for p in (a.stage,a.finish,a.progress,a.demos)];cfg=read(stage/'audit/summary.json')['config'];validate_config(cfg)
    require(cfg['engineering_smoke']==a.engineering_validation,'Engineering/formal mode differs')
    require(cfg['seeds']==([997,998,999] if a.engineering_validation else [701,702,703]) and cfg['steps']==(4096 if a.engineering_validation else 4014080),'Wrong fixed protocol')
    first_seed=cfg['seeds'][0];raw_count=18+6*(len(cfg['retained_steps'])+1);demo_count=8+len(cfg['retained_steps'])
    boundary=cfg['budget_extension']['prefix_steps'];timeline=sorted([*cfg['retained_steps'],boundary])
    require(not a.output.exists(),'Archive destination already exists')
    for path in (stage/'status.json',finish/'status.json'):
        status=read(path);require(status['phase']=='complete','Incomplete campaign stage')
        require(all(r['exit_code']==0 for r in status.get('jobs',status.get('completed',[]))),'Failed campaign subprocess')
    status=read(finish/'status.json')
    require([r['phase'] for r in status['completed']]==['training_audit','independent_prefix_replay','matched_controls',
        'independent_replays','independent_replays','independent_replays','progress_videos','comparison_demos'],'Missing prescribed postprocessing phase')
    for name,h in status['dependencies_sha256'].items():require(sha(ROOT/name)==h,'Postprocessing source changed')
    torch.set_num_threads(1);data=load_demonstrations(cfg['visual_input_contract']);seeds=[];raw_videos=[];traces={};models=[];pairs=0;actions=0
    protected={};diagnostics=[];pure_root=finish/'continued_bc';replay_sources={};prefixes=[]
    prefix_root=finish/'prefix_replay';prefix_proof=read(prefix_root/'verification.json')
    require(prefix_proof['passed'] and prefix_proof['engineering_only']==cfg['engineering_smoke']
        and prefix_proof['source_sha256']==sha(ROOT/'scripts/verify_frozen_reward_budget_prefix.py')
        and prefix_proof['stage_summary_sha256']==sha(stage/'audit/summary.json')
        and [r['seed'] for r in prefix_proof['seeds']]==cfg['seeds'],'Invalid independent prefix replay')
    for seed in cfg['seeds']:
        run=stage/'runs'/f'seed{seed}';pure=pure_root/'runs'/f'seed{seed}';row=audit_run(run,cfg,seed,data);control=audit_control(pure,run)
        prefix=audit_prefix(run,cfg,seed);record=next(r for r in prefix_proof['seeds'] if r['seed']==seed)
        require(all(record[k]==v for k,v in prefix.items()) and record['independent_final_evaluation_rows_matched']==10,
            'Independent prefix proof differs from actual models')
        require(prefix==next(r for r in read(stage/'audit/summary.json')['prefixes'] if r['seed']==seed),'Training prefix audit differs')
        expected_run=ROOT/cfg['budget_extension']['prefix_runs']/f'seed{seed}'
        expected_rows=final_rows(expected_run/'validation.csv',boundary)
        prefix_csv=prefix_root/f'seed{seed}_validation.csv';actual_rows=final_rows(prefix_csv,0)
        require(sha(prefix_csv)==record['validation_sha256'],'Prefix validation changed')
        compare_rows(expected_rows,actual_rows,('episode','return','success','goal_gap','initial_state_id'))
        for source in [run/'post_update_prefix/latest_model.zip',run/'post_update_prefix/latest_vecnormalize.pkl',
                       expected_run/'final_model.zip',expected_run/'final_vecnormalize.pkl']:
            protected[str(source.relative_to(ROOT))]=sha(source)
        prefixes.append(dict(prefix,independent_final_evaluation_rows_matched=10,validation_sha256=sha(prefix_csv),
            validation_environment_actions=record['validation_environment_actions']))
        require(control['independently_verified'],'Missing actual matched control audit')
        row.update(matched_pure_bc_verified=True,matched_bc_success_rate=control['success_rate'],matched_bc_optimizer_steps=control['actual_supervised_optimizer_steps']);seeds.append(row)
        folder=finish/f'replays_seed{seed}';v=read(folder/'verification.json')
        require(v['passed'] and v['seed']==seed and v['visual_input_contract']==cfg['visual_input_contract'] and v['encoder_unchanged']
            and v['source_sha256']==sha(ROOT/'scripts/verify_frozen_reward_budget_replays.py'),'Wrong independent replay provenance')
        expected={(kind,mode,repeat,sid) for kind in ('bc','ppo','pure_bc') for mode in ('deterministic','sampled') for repeat in (0,1) for sid in range(30,40)}
        require(len(v['episodes'])==120 and {(r['kind'],r['mode'],r['repeat'],r['initial_state_id']) for r in v['episodes']}==expected,'Incomplete repeated replay set')
        cases={'bc':(run,'bc_model.zip','bc_vecnormalize.pkl','bc_validation.csv',0),'ppo':(run,'final_model.zip','final_vecnormalize.pkl','validation.csv',cfg['steps']),
            'pure_bc':(pure,'final_model.zip','final_vecnormalize.pkl','validation.csv',0)}
        payload={};record_lookup={}
        for kind,(root,m,n,csv,step) in cases.items():
            model=next(r for r in v['models'] if r['kind']==kind)
            require(model['seed']==seed and model['model_sha256']==sha(root/m) and model['normalization_sha256']==sha(root/n)
                and abs(model['approximate_kl_4_to_256'])<1e-6 and model['max_absolute_logprob_difference']<1e-4,'Probability/model evidence changed')
            models.append(model);protected[str((root/m).relative_to(ROOT))]=sha(root/m);protected[str((root/n).relative_to(ROOT))]=sha(root/n)
            primary={int(r['initial_state_id']):r for r in final_rows(root/csv,step)}
            for r in [r for r in v['episodes'] if r['kind']==kind]:
                path=folder/r['trace_file'];require(sha(path)==r['trace_sha256'],'Repeated trace changed');d=read(path);rows=d['trajectory']
                require(len(rows)==r['steps'] and [x['step'] for x in rows]==list(range(1,len(rows)+1)),'Replay length differs')
                require(all(not(x['terminated'] or x['truncated']) for x in rows[:-1]) and (rows[-1]['terminated'] or rows[-1]['truncated']),'Replay termination differs')
                require(all(x['native_reward']==float(x['is_success']) for x in rows) and bool(rows[-1]['is_success'])==r['success'],'Native replay reward differs')
                if r['repeat']==0:
                    diagnostics.append(dict(seed=seed,kind=kind,mode=r['mode'],initial_state_id=r['initial_state_id'],
                        success=bool(r['success']),steps=len(rows),ever_grasp_contact=any(x['grasp_contact'] for x in rows),
                        grasp_contact_steps=sum(bool(x['grasp_contact']) for x in rows),max_bowl_lift=max(x['bowl_lift'] for x in rows),
                        final_goal_gap=rows[-1]['goal_gap']))
                if r['mode']=='deterministic':
                    ref=primary[r['initial_state_id']];require(float(r['success'])==float(ref['success']) and abs(rows[-1]['goal_gap']-float(ref['goal_gap']))<=1e-7,'Independent deterministic score differs')
                key=(kind,r['mode'],r['initial_state_id']);content=path.read_bytes()
                if r['repeat']==0:payload[key]=content
                else:require(payload[key]==content,'Actual repeated trajectories differ');pairs+=1
                actions+=len(rows);traces[f'seed{seed}/{path.name}']=path;record_lookup[(kind,r['mode'],r['initial_state_id'],r['repeat'])]=r
        require(len(v['videos'])==(18 if seed==first_seed else 0),'Unexpected seed selection for videos')
        for video in v['videos']:
            r=record_lookup[(video['kind'],video['mode'],video['initial_state_id'],0)];path=ROOT/video['path']
            require(video['initial_state_id'] in (30,31,32) and sha(path)==video['sha256'] and video['frames']==r['steps']+1,'Wrong fixed final video')
            require(video_check(path,video['frames'])==video['display_shape'] and video['policy_raw_shape']==[3,224,224],'Display/policy resolution differs')
            raw_videos.append(video);replay_sources[str(path.relative_to(ROOT))]=video['sha256']
    require(pairs==180 and len(models)==9 and len(traces)==360,'Missing exact pairs or model checks')
    mid=read(progress/'verification.json');require(mid['passed'] and mid['seed']==first_seed and mid['encoder_unchanged']
        and mid['source_sha256']==sha(ROOT/'scripts/render_frozen_reward_budget_progress.py') and mid['stage_summary_sha256']==sha(stage/'audit/summary.json')
        and mid['visual_input_contract']==cfg['visual_input_contract'],'Intermediate source differs')
    require(len(mid['episodes'])==6*len(timeline) and {(r['checkpoint_step'],r['mode'],r['initial_state_id']) for r in mid['episodes']}=={(step,m,s) for step in timeline for m in ('deterministic','sampled') for s in (30,31,32)},'Incomplete intermediate videos')
    for r in mid['episodes']:
        step=r['checkpoint_step'];post_update=step==boundary
        checkpoint=stage/'runs'/f'seed{first_seed}'/('post_update_prefix' if post_update else f'checkpoints/step{step}')
        expected_timing='post-update original-budget boundary' if post_update else 'scheduled pre-update checkpoint'
        require(r['checkpoint_timing']==expected_timing,'Checkpoint update timing is mislabeled')
        csv=prefix_root/f'seed{first_seed}_validation.csv' if post_update else checkpoint/'validation.csv'
        primary={int(x['initial_state_id']):x for x in final_rows(csv,0 if post_update else step)}
        for filename in ('latest_model.zip','latest_vecnormalize.pkl'):
            protected[str((checkpoint/filename).relative_to(ROOT))]=sha(checkpoint/filename)
        path=progress/r['trace_file'];video=progress/r['video_file'];d=read(path)
        require(sha(path)==r['trace_sha256'] and sha(video)==r['video_sha256'] and r['model_sha256']==sha(checkpoint/'latest_model.zip')
            and r['normalization_sha256']==sha(checkpoint/'latest_vecnormalize.pkl') and len(d['trajectory'])==r['steps'],'Intermediate artifact binding differs')
        if r['mode']=='deterministic':require(float(r['success'])==float(primary[r['initial_state_id']]['success']) and abs(d['trajectory'][-1]['goal_gap']-float(primary[r['initial_state_id']]['goal_gap']))<=1e-7,'Intermediate score changed')
        require(video_check(video,r['steps']+1)==r['display_shape'],'Intermediate display differs')
        traces['progress/'+path.name]=path;item=dict(r,path=str(video.relative_to(ROOT)),sha256=sha(video));raw_videos.append(item);replay_sources[str(video.relative_to(ROOT))]=sha(video)
    panels=read(demos/'index.json');require(panels['passed'] and panels['seed']==first_seed and panels['initial_state_id']==30
        and panels['source_sha256']==sha(ROOT/'scripts/build_frozen_reward_budget_demos.py'),'Demo source changed')
    require({r['name'] for r in panels['demos']}==({'bc_to_ppo','matched_supervision','bc_to_pure','progress','final_actions','budget_deterministic','budget_sampled'}|{f'actions_{step}' for step in timeline}) and len(panels['demos'])==demo_count,'Missing fixed comparison demo')
    require(panels['compose_source_sha256']==sha(ROOT/'scripts/build_frozen_bc_demos.py'),'Compose helper changed')
    parent_file=ROOT/panels['historical_replay_verification'];parent=read(parent_file)
    require(sha(parent_file)==panels['historical_replay_verification_sha256'] and parent['passed']
        and parent['seed']==first_seed and parent['visual_input_contract']==cfg['visual_input_contract'],'Historical short-budget replay changed')
    parent_run=ROOT/cfg['budget_extension']['prefix_runs']/f'seed{first_seed}'
    parent_model=next(r for r in parent['models'] if r['kind']=='ppo')
    require(parent_model['model_sha256']==sha(parent_run/'final_model.zip')
        and parent_model['normalization_sha256']==sha(parent_run/'final_vecnormalize.pkl'),'Historical short-budget model changed')
    for filename in ('final_model.zip','final_vecnormalize.pkl'):
        protected[str((parent_run/filename).relative_to(ROOT))]=sha(parent_run/filename)
    historical_sources=[]
    for mode in ('deterministic','sampled'):
        record=next(r for r in parent['episodes'] if r['kind']=='ppo' and r['mode']==mode and r['repeat']==0 and r['initial_state_id']==30)
        video=next(r for r in parent['videos'] if r['kind']=='ppo' and r['mode']==mode and r['initial_state_id']==30)
        path=ROOT/video['path'];trace=parent_file.parent/record['trace_file']
        require(sha(path)==video['sha256'] and sha(trace)==record['trace_sha256'],'Historical short-budget media changed')
        require(video_check(path,record['steps']+1)==video['display_shape'],'Historical short-budget video timing changed')
        replay_sources[str(path.relative_to(ROOT))]=sha(path)
        historical_sources.append(dict(video=str(path.relative_to(ROOT)),video_sha256=sha(path),trace=str(trace.relative_to(ROOT)),
            trace_sha256=sha(trace),model_sha256=parent_model['model_sha256'],mode=mode))
    for r in panels['demos']:
        path=demos/(r['name']+'_state30.mp4');require(sha(path)==r['sha256'],'Demo changed');video_check(path,r['frames'])
        require(r['frames']==max(x['frames'] for x in r['sources']) and r['seed']==first_seed and r['initial_state_id']==30,'Demo timing differs')
        initial=[]
        for source in r['sources']:
            require(source['video'] in replay_sources and sha(ROOT/source['video'])==source['video_sha256']==replay_sources[source['video']]
                and sha(ROOT/source['trace'])==source['trace_sha256'],'Demo source not verified')
            initial.append(read(ROOT/source['trace'])['initial'])
        require(all(x==initial[0] for x in initial),'Demo initial physical state differs')
    roots=(stage,finish,progress,demos);actual={str(p.resolve()) for root in roots for p in root.rglob('*.mp4')}
    expected={str((ROOT/r['path']).resolve()) for r in raw_videos}|{str((demos/(r['name']+'_state30.mp4')).resolve()) for r in panels['demos']}
    require(actual==expected and len(raw_videos)==raw_count,'Unexpected or missing videos')
    files={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for root in roots for p in sorted(root.rglob('*')) if p.is_file()}
    staging=a.output.with_name('.frozen-results-staging-'+str(time.time_ns()));staging.mkdir(parents=True,exist_ok=False)
    for name,data in [('training_audit',read(stage/'audit/summary.json')),('continued_audit',read(pure_root/'audit/summary.json')),('training_status',read(stage/'status.json')),
        ('postprocessing_status',read(finish/'status.json')),('prefix_replay_verification',prefix_proof),('replay_verification',read(finish/'verification.json')),('progress_verification',mid),('demo_index',panels),('video_inventory',raw_videos)]:
        (staging/(name+'.json')).write_text(json.dumps(data,indent=2)+'\n')
    for seed in cfg['seeds']:
        for label,source in [('ppo',stage/'runs'/f'seed{seed}'),('pure_bc',pure_root/'runs'/f'seed{seed}')]:
            target=staging/label/f'seed{seed}';target.mkdir(parents=True)
            names=['manifest.json','validation.csv','bc_validation.csv','bc_initialization.json','auxiliary_batches.jsonl','complete.json']
            names+=['auxiliary_accounting.json','optimizer_steps.json','encoder_checks.json','initialization_reuse.json','bc_revalidation.csv'] if label=='ppo' else ['continuation_accounting.json']
            for filename in names:
                require((source/filename).is_file(),'Missing report evidence: '+str(source/filename));shutil.copyfile(source/filename,target/filename)
            if label=='ppo':
                for i in range(4):shutil.copyfile(source/f'train_{i}.monitor.csv',target/f'train_{i}.monitor.csv')
                protected[str((source/'bc_optimizer.pt').relative_to(ROOT))]=sha(source/'bc_optimizer.pt')
        target=staging/'prefix'/f'seed{seed}';target.mkdir(parents=True)
        prefix_source=stage/'runs'/f'seed{seed}'/'post_update_prefix'
        for path in prefix_source.iterdir():
            if path.suffix in ('.json','.jsonl','.csv'):shutil.copyfile(path,target/path.name)
        shutil.copyfile(prefix_root/f'seed{seed}_validation.csv',target/'independent_validation.csv')
        shutil.copyfile(finish/f'replays_seed{seed}'/'verification.json',staging/f'replays_seed{seed}.json')
    (staging/'diagnostics.json').write_text(json.dumps(dict(episodes=diagnostics,
        note='180 unique policy episodes; repeat1 is consistency evidence, not another evaluation sample. Grasp is two-finger contact; lift threshold 0.02 m.'),indent=2)+'\n')
    with zipfile.ZipFile(staging/'trajectories.zip','x',zipfile.ZIP_DEFLATED) as z:
        for name,path in traces.items():z.write(path,name)
    with zipfile.ZipFile(staging/'source_inventory.zip','x',zipfile.ZIP_DEFLATED) as z:z.writestr('manifest.json',json.dumps(files,indent=2))
    post_sources=dict(status['dependencies_sha256']);post_sources.update({f'scripts/{n}':sha(ROOT/'scripts'/n) for n in ['render_frozen_reward_budget_progress.py','build_frozen_reward_budget_demos.py',Path(__file__).name]})
    proof=dict(passed=True,engineering_only=cfg['engineering_smoke'],config=cfg,formal_config_sha256=sha(ROOT/'configs/native-5090/frozen-siglip-reward-budget/formal.json'),
        source_parent_archive_sha256=cfg['budget_extension']['parent_archive_sha256'],source_initialization_archive_sha256=cfg['bc_reuse']['source_archive_sha256'],training_source_sha256=cfg['source_sha256'],postprocessing_source_sha256=post_sources,
        protected_artifacts=protected,visual_input_contract=cfg['visual_input_contract'],seeds=seeds,prefixes=prefixes,exact_prefix_verified=True,
        prefix_steps=boundary,repeated_prefix_transitions=3*boundary,independent_prefix_replay_episodes=30,
        independent_prefix_physical_actions=prefix_proof['independent_validation_actions'],prefix_replay_verification_sha256=sha(prefix_root/'verification.json'),
        independent_replay_episodes=360,exact_replay_pairs=180,
        probability_checked_models=9,videos_verified=True,raw_videos=raw_count,demos=demo_count,preprocessing_and_action_parity_verified=True,
        integration_archive_sha256=sha(ROOT/'doc/results/frozen_vision_preparation/integration_v1/archive_sha256.json'),
        ppo_transitions=sum(r['ppo_steps'] for r in seeds),new_bc_initialization_updates=0,inherited_bc_initialization_updates=30000,
        matched_pure_bc_updates=sum(r['matched_bc_optimizer_steps'] for r in seeds),auxiliary_batches=sum(r['auxiliary_optimizer_steps'] for r in seeds),
        independent_replay_physical_actions=actions,intermediate_video_physical_actions=mid['physical_action_steps'],
        files=len(files),bytes=sum(r['bytes'] for r in files.values()),storage_scope='single_host',independent_second_copy=False,
        human_visual_review=False,verified_at=time.time(),historical_video_references=historical_sources,
        historical_replay_verification_sha256=sha(parent_file))
    rates=[r['success_rate'] for r in seeds]
    proof.update(mean_success_rate=statistics.mean(rates),sample_std_success_rate=statistics.stdev(rates),
        stable_pass=statistics.mean(rates)>=.8 and min(rates)>=.6,selection='all prespecified seeds, fixed-budget final',test_evaluated=False)
    for path,meta in files.items():require(sha(ROOT/path)==meta['sha256'],'Source changed during archive')
    (staging/'verification.json').write_text(json.dumps(proof,indent=2)+'\n')
    (staging/'archive_sha256.json').write_text(json.dumps({str(p.relative_to(staging)):sha(p) for p in staging.rglob('*') if p.is_file()},indent=2)+'\n')
    staging.rename(a.output);print(json.dumps({k:proof[k] for k in ['passed','files','bytes','raw_videos','demos','ppo_transitions','matched_pure_bc_updates']}))


if __name__=='__main__':main()
