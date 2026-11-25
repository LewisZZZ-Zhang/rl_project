"""Bind visually assigned candidate labels to public evidence before mapping/native audit."""
import argparse,json,shutil,time
from collections import Counter
from pathlib import Path
from rl_project.frozen_bc_inputs import sha
from rl_project.paths import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--annotations',type=Path,required=True);a=p.parse_args()
    root=ROOT/'outputs/completion_candidate_training_v1';out=ROOT/'doc/results/completion_candidate_training_v1'
    target=out/'weak_labels.json';assert not target.exists()
    summary=json.loads((root/'summary.json').read_text());assert summary['complete'] and not summary['engineering_only']
    assert not summary['scores_computed'] and not summary['oracle_labels_collected']
    assert sha(root/'public/items.json')==summary['public_items_sha256']
    public={r['clip_id']:r for r in json.loads((root/'public/items.json').read_text())}
    draft=json.loads(a.annotations.read_text());assert len(draft)==180 and {r[0] for r in draft}==set(range(180))
    labels=[]
    for i,label,reason,confidence,context_reviewed in sorted(draft):
        assert label in ['complete','incomplete','uncertain'] and confidence in ['low','medium','high']
        name=f'N{i:03d}';item=public[name];sheet=root/'public'/f'observations_{i//6:02d}.png'
        for k in ['observation','context']:assert sha(root/'public'/item[k])==item[k+'_sha256']
        labels.append(dict(clip_id=name,label=label,confidence=confidence,reason=reason,
            observation_sha256=item['observation_sha256'],context_sha256=item['context_sha256'],
            observation_presented_via_contact_sheet=True,contact_sheet=sheet.name,contact_sheet_sha256=sha(sheet),
            context_visually_reviewed=bool(context_reviewed)))
    result=dict(annotation_type='Assistant visual weak labels; not independently adjudicated human ground truth',
        annotator='Current Codex assistant; exact underlying model version unavailable in runtime interface',
        task='put the black bowl in the top drawer of the cabinet',target='Current visual completion, not elapsed progress or ever-success',
        dataset_summary_sha256=sha(root/'summary.json'),public_items_sha256=summary['public_items_sha256'],
        source_sha256=sha(__file__),draft_sha256=sha(a.annotations),observations=180,
        presentation='All30 contact sheets in randomized-ID order;32 ambiguous samples additionally reviewed with supplied past-only context',
        hidden_at_annotation=['initial-state/episode mapping','train-validation membership','sample frame number','policy action/state arrays','completion model scores','native success'],
        prior_exposure='Annotator saw prior same-task BC/PPO images, aggregated scores and earlier validation audits; new seed/shuffle is not independent human blinding',
        policy='Keep uncertain labels excluded from fit; freeze all labels in Git before mapping/native audit; do not correct after audit',
        class_counts=dict(Counter(r['label'] for r in labels)),context_reviews=sum(r['context_visually_reviewed'] for r in labels),
        native_audit_seen=False,completion_scores_seen=False,labels=labels,created_at=time.time())
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for name in ['summary.json','protocol.json','material_verification.json']:shutil.copyfile(root/name,out/name)
    shutil.copyfile(root/'public/items.json',out/'public_items.json')
    report=out/'REPORT.md';s=report.read_text();marker='## 采集完成与视觉标签冻结'
    assert marker not in s
    report.write_text(s+'\n\n'+marker+'\n\n60条新种子轨迹、180观察已采集；全部180缓存特征与actor输入逐位一致，60条视频完整解码251帧并核对哈希。未计算完成度分数，未读取原生成功，策略和RMS不变。\n\n30张contact sheet全部逐项查看，32个模糊样本额外查看过去视觉上下文。视觉弱标签：60完成、68未完成、52不确定；尚未打开初态/训练验证映射或原生审计。所有样本保留理由、置信度、观察/context/展示图哈希，并明确是否实际查看context。标签文件SHA256：'+sha(target)+'。\n\n这些是助手视觉弱标签，不是独立人工GT。后续先提交冻结，再只审计24–29验证初态，不根据原生结果修订标签。数据视频/缓存留outputs，不入Git。\n')
    print(json.dumps(dict(complete=True,label_sha256=sha(target),class_counts=result['class_counts'],context_reviews=result['context_reviews']),ensure_ascii=False))

if __name__=='__main__':main()
