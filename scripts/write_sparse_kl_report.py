"""Append the sparse-KL reward ablation only after complete evidence is archived."""
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FORMAL_COMMIT = 'a9dc2ce3ac15866b73fb20ced75dc67b2d3246df'


def sha(path):
    """Return the SHA256 hexadecimal digest of the artifact bytes at path."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_final_evidence(base=None):
    """Validate hashes, fixed-final outcomes, and both controls for the sparse-KL archive, or return None if absent."""
    base = Path(base) if base is not None else ROOT/'doc/results/sparse_kl_drawer/final'
    if not base.exists():return None
    hashes = json.loads((base/'archive_sha256.json').read_text())
    for name,digest in hashes.items():
        if sha(base/name) != digest:raise ValueError('Archived sparse-KL evidence changed: '+name)
    def read(name):
        """Decode a JSON artifact relative to the selected sparse-KL archive directory."""
        return json.loads((base/name).read_text())
    summary = read('audit/summary.json');cfg = summary['config'];campaign = read('campaign_status.json')
    backup = read('backup_verified.json');primary = read('comparison/comparison.json');secondary = read('secondary_comparison/comparison.json')
    config_path = ROOT/'configs/native-5090/sparse-kl-drawer/formal.json'
    if (cfg != json.loads(config_path.read_text()) or cfg['engineering_smoke']
            or cfg['seeds'] != [601,602,603] or cfg['steps'] != 1003520
            or cfg['reward'] != 'original_sparse' or cfg['target_kl'] != .02
            or campaign['phase'] != 'complete' or campaign['active_pid'] is not None
            or campaign['project_commit'] != FORMAL_COMMIT or len(campaign['completed']) != 6
            or any(r['exit_code'] for r in campaign['completed'])
            or campaign['config_sha256'] != sha(config_path)
            or campaign['summary_sha256'] != sha(base/'audit/summary.json')
            or not backup['verified_sha256'] or backup['storage_scope'] != 'single_host'
            or backup['independent_second_copy'] or backup['raw_videos'] != 15 or backup['demos'] != 5
            or [r['seed'] for r in summary['seeds']] != cfg['seeds']):
        raise ValueError('Missing complete frozen formal evidence')
    for comparison,key in [(primary,'control_runs'),(secondary,'secondary_control_runs')]:
        if (comparison['treatment_summary_sha256'] != sha(base/'audit/summary.json')
                or comparison['control_summary_sha256'] != sha((ROOT/cfg[key]).parent/'audit/summary.json')
                or [r['seed'] for r in comparison['seeds']] != cfg['seeds']):
            raise ValueError('Unpaired comparison')
    diagnostics = {mode:read(f'diagnosis_{mode}.json') for mode in ('deterministic','sampled')}
    expected = {(s,i) for s in cfg['seeds'] for i in cfg['eval_state_ids']}
    models = {str(r['seed']):r['checkpoint_sha256']['final_model.zip'] for r in summary['seeds']}
    for mode,data in diagnostics.items():
        if (data['config'] != cfg or data['model_sha256'] != models or data['action_mode'] != mode
                or len(data['episodes']) != len(expected)
                or {(r['seed'],r['initial_state_id']) for r in data['episodes']} != expected):
            raise ValueError('Incomplete diagnostic group')
    with zipfile.ZipFile(base/'audit/evidence.zip') as z:
        digests = json.loads(z.read('sha256.json'))
        for name,digest in digests.items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:raise ValueError('Changed audit member')
        for row,a,b in zip(summary['seeds'],primary['seeds'],secondary['seeds']):
            seed = row['seed'];manifest = json.loads(z.read(f'seed{seed}/manifest.json'))
            if (manifest['project_dirty'] or manifest['project_commit'] != FORMAL_COMMIT
                    or manifest['config'] != cfg or row['actual_model_steps'] != cfg['steps']
                    or row['steps'] != cfg['steps']):raise ValueError('Wrong model training source')
            values = list(csv.DictReader(io.StringIO(z.read(f'seed{seed}/validation.csv').decode())))
            last = max(int(r['evaluation']) for r in values)
            final = [r for r in values if int(r['evaluation']) == last]
            if len(final) != 10 or {int(r['initial_state_id']) for r in final} != set(cfg['eval_state_ids']):
                raise ValueError('Missing primary evaluation state')
            rate = statistics.mean(float(r['success']) for r in final)
            det = [r for r in diagnostics['deterministic']['episodes'] if r['seed'] == seed]
            if (rate != row['success_rate'] or rate != a['treatment']['final_success_rate']
                    or rate != b['treatment_final_success_rate'] or rate != statistics.mean(r['success'] for r in det)):
                raise ValueError('Inconsistent final success rate')
    rates = [r['success_rate'] for r in summary['seeds']]
    if (summary['mean_success_rate'] != statistics.mean(rates)
            or summary['stable_pass'] != (statistics.mean(rates) >= .8 and min(rates) >= .6)):
        raise ValueError('Incorrect aggregate score or stability decision')
    return dict(summary=summary,primary=primary,secondary=secondary,diagnostics=diagnostics,campaign=campaign,backup=backup)


def append_sparse_kl_results(text):
    """Update report accounting and insert the completed open-drawer reward-deletion comparison."""
    evidence = load_final_evidence()
    if evidence is None:return text
    summary = evidence['summary']
    text = text.replace('累计 **77 次研究训练、51,132,416 个 PPO 训练转移**。',
        '再加入方法 13 三次开抽屉奖励消融，累计 **80 次研究训练、54,142,976 个 PPO 训练转移**。')
    text = text.replace('全部研究现有 333 段原始回放和 46 段并排 demo；',
        '全部研究现有 348 段原始回放和 51 段并排 demo；')
    section = """## 21. 方法 13：成功之后能否删除人工塑形奖励

### 21.1 问题与预定对照

开抽屉方法 5 在视觉、塑形奖励和 KL 更新限制下稳定通过，但这不能证明塑形是必要条件。因此回到已解决的任务，保留八维自身状态、双 84×84 CNN、七维动作、全部 PPO 参数和预算，只删除训练塑形。直接对照方法 5；次级对照原来的视觉稀疏组，只增加 target_kl=0.02。各 seed 601–603 从零训练 1,003,520 步，使用四环境和 250 步时限，不使用教师、示范或预训练策略。

任务原生奖励成功时为 1，其余为 0；没有额外接近、抓取、时间或动作惩罚。固定预算最终模型在原始验证初态 30–39 上的成功率为主成绩；不以最佳检查点或单段视频替代。

### 21.2 固定最终模型的结果

| Seed | 视觉稀疏，无 KL 限制 | 视觉塑形＋KL（方法 5） | 视觉稀疏＋KL（方法 13） | 方法 13 训练成功/回合 |
|---|---:|---:|---:|---:|
"""
    for row,a,b in zip(summary['seeds'],evidence['primary']['seeds'],evidence['secondary']['seeds']):
        section += (f"| {row['seed']} | {b['control_final_success_rate']:.0%} | {a['control']['final_success_rate']:.0%} | "
                    f"{row['success_rate']:.0%} | {row['training_successes']:,}/{row['training_episodes']:,} |\n")
    section += (f"\n方法 13 最终平均成功率 **{summary['mean_success_rate']:.1%}**，三个 seed 样本标准差 "
                f"{100*summary['sample_std_success_rate']:.1f} 个百分点。相对方法 5 的配对平均差为 "
                f"{evidence['primary']['mean_difference_pp']:.1f} 个百分点；相对原视觉稀疏无 KL 组为 "
                f"{evidence['secondary']['mean_difference_pp']:.1f} 个百分点。\n\n")
    if summary['stable_pass']:
        section += '本配置达到预定跨 seed 稳定门槛，支持在当前任务和预算下删除人工塑形；后续可单独删除视觉，检验八维稀疏＋KL 是否仍足够。不能据此推断所有任务都无需塑形。\n\n'
    elif summary['observed_feasible']:
        section += '预定中途检查点出现可行表现，但最终模型未跨 seed 稳定通过；删除塑形后的稳定性仍不足。中途成功不能替代最终分数，也不证明稀疏奖励在更大预算下不可行。\n\n'
    else:
        section += '本轮在预定预算内未达到可行或稳定门槛，尚未找到能删除塑形的稳定替代方案。这支持塑形在当前视觉与优化配置中的作用，不证明所有任务必须手工塑形或稀疏奖励永远无法学会。\n\n'
    section += '![固定 KL 下移除塑形的配对曲线](results/sparse_kl_drawer/final/comparison/paired_curves.png)\n\n'
    section += '### 21.3 行为证据与保存范围\n\n'
    for mode,label in [('deterministic','确定性'),('sampled','固定 RNG 采样')]:
        rows = evidence['diagnostics'][mode]['episodes']
        section += f"{label}最终策略诊断覆盖三个 seed × 十个原始验证初态，原生成功 {sum(r['success'] for r in rows)}/30。"
    section += ('确定性诊断逐回合与主评估核对。固定 seed601、初态 30–32 保存 15 段原始回放；'
                '另有奖励消融、KL 消融、训练进度、早期探索和中期探索五段并排 demo。录像用于解释行为，不能代替全 seed 结果。\n\n'
                '模型与录像保存在 5090 的 outputs/sparse_kl_drawer/formal；Git 中只保存审计表、来源哈希、诊断轨迹和视频索引。'
                '完整性核验为单服务器 SHA256 检查，没有独立第二副本。额外诊断与视频交互不计入 PPO 训练转移。\n')
    marker = '## 参考资料'
    return text.replace(marker,section+'\n'+marker,1) if marker in text else text+'\n'+section
