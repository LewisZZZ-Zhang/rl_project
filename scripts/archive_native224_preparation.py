"""Verify all saved native224 and frozen-feature arrays; archive metadata only."""
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from rl_project.paths import ROOT
from collect_bowl_demonstrations import array_hash


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    raw=ROOT/'outputs/bowl_demonstrations/native224_v1';features=ROOT/'outputs/bowl_demonstrations/native224_siglip_cache_v1'
    original=ROOT/'outputs/bowl_demonstrations/frozen_teacher_v1';target=ROOT/'doc/results/frozen_vision_preparation/native224_v1'
    a,b,old=[read(p/'summary.json') for p in (raw,features,original)]
    for path,data in ((raw,a),(features,b)):
        status=read(path/'status.json')
        if status['phase']!='complete' or status['summary_sha256']!=sha(path/'summary.json'):raise ValueError('Incomplete preparation')
        if data['ppo_transitions']!=0:raise ValueError('Unexpected learner interaction')
    if (not a['all_repeats_exact'] or not a['all_original84_frames_exact'] or not a['all_original_states_actions_rewards_exact']
            or a['collection_physical_action_steps']!=13238 or a['unique_teacher_transitions']!=6619
            or a['teacher_successes']!=29 or b['selected_transitions']!=6369
            or b['selected_training_states']!=[i for i in range(30) if i!=28]
            or b['protocol']['dataset_summary_sha256']!=sha(raw/'summary.json')
            or a['protocol']['original_dataset_summary_sha256']!=sha(original/'summary.json')
            or not b['encoder_unchanged'] or not b['buffers_unchanged'] or b['gradient_updates']!=0):
        raise ValueError('Data provenance or accounting differs')
    for name,h in a['protocol']['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Rerender dependency changed')
    if b['protocol']['source_sha256']!=sha(ROOT/'scripts/cache_native224_siglip.py'):raise ValueError('Encoder cache script changed')
    checks=b['online_offline_checks'];expected={(sid,index,batch) for sid in (0,14,28)
        for index in {0,1,40,80,100,160,a['episodes'][sid]['steps']} for batch in (1,4)}
    if (len(checks)!=42 or {(r['initial_state_id'],r['observation_index'],r['batch_size']) for r in checks}!=expected
            or not all(r['pixels_exact'] and r['features_exact'] for r in checks)):
        raise ValueError('Missing live/cached feature comparison')
    inventories={};total_frames=0
    for sid in range(30):
        rows=[d['episodes'][sid] for d in (a,b,old)]
        if any(r['initial_state_id']!=sid for r in rows):raise ValueError('Wrong data ordering')
        arrays=[]
        for root,row in zip((raw,features,original),rows):
            path=root/row['file']
            if sha(path)!=row['file_sha256']:raise ValueError('Array file hash differs')
            with np.load(path,allow_pickle=False) as z:values={k:z[k] for k in z.files}
            if {k:array_hash(v) for k,v in values.items()}!=row['array_sha256']:raise ValueError('Stored array hash mismatch')
            if set(values)!={'state','agentview','wrist','actions','rewards','terminated','truncated'}:raise ValueError('Unexpected data columns')
            arrays.append(values)
            if root!=original:inventories[str(path.relative_to(ROOT))]=dict(bytes=path.stat().st_size,sha256=sha(path))
        n=rows[0]['steps'];total_frames+=n+1
        for key in ('state','actions','rewards','terminated','truncated'):
            if not np.array_equal(arrays[0][key],arrays[1][key]) or not np.array_equal(arrays[0][key],arrays[2][key]):
                raise ValueError('Original state/action/reward alignment changed')
        for camera in ('agentview','wrist'):
            if arrays[0][camera].shape!=(n+1,3,224,224) or arrays[0][camera].dtype!=np.uint8:raise ValueError('Incorrect native raster')
            if arrays[1][camera].shape!=(n+1,3072) or arrays[1][camera].dtype!=np.float32 or not np.isfinite(arrays[1][camera]).all():raise ValueError('Invalid frozen features')
        if rows[1]['source_file_sha256']!=rows[0]['file_sha256'] or rows[0]['original_dataset_file_sha256']!=rows[2]['file_sha256']:
            raise ValueError('Broken source chain')
    target.mkdir(parents=True,exist_ok=False)
    for path,name in ((raw,'render'),(features,'features')):
        (target/name).mkdir()
        for filename in ('summary.json','protocol.json','status.json'):shutil.copy2(path/filename,target/name/filename)
    result=dict(passed=True,episodes=30,successes=29,selected_transitions=6369,total_transitions=6619,
        observations_including_terminal=total_frames,native_camera_frames=total_frames*2,
        rerender_physical_actions=13238,feature_check_physical_actions=b['physical_action_steps'],
        online_offline_exact_checks=42,ppo_transitions=0,gradient_updates=0,
        source_sha256=sha(Path(__file__)),files=inventories,total_bytes=sum(r['bytes'] for r in inventories.values()),
        storage_scope='single_host',independent_second_copy=False,verified_at=time.time(),
        limitations=['Frozen pixel/feature preparation only; full downstream BC/PPO integration is not yet verified.',
            'Existing train/validation/test split is unchanged; no new demonstration or learned success result.',
            'Simulation-state records are not added to policy inputs.'])
    (target/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    (target/'archive_sha256.json').write_text(json.dumps({str(p.relative_to(target)):sha(p) for p in target.rglob('*') if p.is_file()},indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'}))


if __name__=='__main__':main()
