"""Add a disclosed post-hoc example using only already-recorded raw videos."""
import hashlib
import json
from pathlib import Path
import shutil
import time
import imageio_ffmpeg
from build_drawer_demo import compose
from write_bc_report import load_final_evidence

ROOT=Path(__file__).resolve().parents[1]
def read(p):
    """Decode the JSON artifact at p."""
    return json.loads(p.read_text())
def sha(p):
    """Return the SHA256 hexadecimal digest of the file bytes at p."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    """Create a disclosed post-hoc BC-retention example from existing first-seed videos and archive its selection and source hashes."""
    evidence=load_final_evidence()
    if evidence is None:raise ValueError('Require complete formal results')
    stage=ROOT/'outputs/bc_initialization/formal';cfg=evidence['summary']['config'];seed=cfg['seeds'][0]
    bc=stage/'bc_deterministic/replay';final=stage/'replay';scratch=(ROOT/cfg['control_runs']).parent/'replay'
    records={name:read(folder/'replay.json') for name,folder in [('bc',bc),('final',final),('scratch',scratch)]}
    candidates=[r['initial_state_id'] for r in records['bc']['episodes'] if r['final']['is_success']
        and not next(x for x in records['final']['episodes'] if x['initial_state_id']==r['initial_state_id'])['final']['is_success']]
    if not candidates:raise ValueError('No matching example in the already-recorded prespecified videos')
    state=min(candidates);output=ROOT/'outputs/bc_initialization/illustration_v1';output.mkdir(exist_ok=False)
    video=output/f'bc_retention_state{state}.mp4'
    compose('Post-hoc illustration: partial BC ability lost after PPO',
        [('From-scratch PPO',scratch),('BC only',bc),('BC + PPO',final)],state,video,seed=seed,task='place_bowl')
    meta=read(video.with_suffix('.json'));frames,_=imageio_ffmpeg.count_frames_and_secs(str(video))
    if frames!=meta['frames'] or [r['native_success'] for r in meta['sources']]!=[False,True,False]:
        raise ValueError('Illustration does not show the declared observed outcomes')
    if len({r['initial_sha256'] for r in meta['sources']})!=1:raise ValueError('Unmatched initial state')
    sources={str(ROOT/r['video']):sha(ROOT/r['video']) for r in meta['sources']}
    verification=dict(passed=True,post_hoc=True,selection='Lowest state ID among the already-prespecified first-seed raw videos where BC succeeded and final PPO failed',
        seed=seed,initial_state_id=state,candidate_state_ids=sorted(candidates),new_raw_videos=0,new_simulator_steps=0,
        supplemental_demos=1,primary_scores_unchanged=True,video=str(video),frames=frames,video_sha256=sha(video),
        source_videos_sha256=sources,source_sha256=sha(Path(__file__)),composer_sha256=sha(ROOT/'scripts/build_drawer_demo.py'),
        formal_comparison_sha256=sha(ROOT/'doc/results/bc_initialization/final/bc_comparison/comparison.json'),
        storage_scope='single_host',independent_second_copy=False,verified_at=time.time())
    target=ROOT/'doc/results/bc_initialization/illustration';target.mkdir(exist_ok=False)
    shutil.copy2(video.with_suffix('.json'),target/'demo.json');shutil.copy2(Path(__file__),target/'source.py')
    (target/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification))


if __name__=='__main__':main()
