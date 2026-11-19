"""Build repository-local presentation slides from audited study tables."""

import csv
import html
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]


def formal_content():
    """Use complete matching seed tables, or display an explicit pending panel."""
    study_path = ROOT / "configs/native-5090/rebaseline/study-v2-lr-confirmatory.json"
    study = json.loads(study_path.read_text())
    results = ROOT / "doc/results/native_5090_rebaseline/course_ab/audit"
    table = results / "final_per_seed.csv"
    if not table.exists():
        pending = '<div class="pending">正式五 seed 实验正在运行<br><small>此处不使用验证预实验代替最终测试结果。</small></div>'
        return {"STATUS": "工作稿 · 正式结果待完成", "FORMAL_REWARD": pending,
                "FORMAL_SUCCESS": pending, "FORMAL_DISTANCE": pending,
                "FORMAL_SUMMARY": "十次独立训练与六张正式图表尚待完成。"}
    if (results / "study.json").read_bytes() != study_path.read_bytes():
        raise ValueError("Presentation results do not match the frozen study")
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {(c["name"], seed) for c in study["configurations"] for seed in study["seeds"]}
    observed = [(r["configuration"], int(r["seed"])) for r in rows]
    if set(observed) != expected or len(observed) != len(expected):
        raise ValueError("Missing or duplicate independent training seeds")
    if any(int(r["step"]) != study["steps"] for r in rows):
        raise ValueError("Final presentation table has unequal training budgets")
    cells = []
    for config in study["configurations"]:
        values = [float(r["success_rate"]) for r in rows if r["configuration"] == config["name"]]
        if any(not 0 <= value <= 1 for value in values):
            raise ValueError("Invalid success rate")
        cells.append(f'{html.escape(config["name"])}：{statistics.mean(values):.0%} ± {100 * statistics.stdev(values):.1f} 个百分点')
    def figures(metrics):
        """Require each requested figure and reference its local export."""
        parts = []
        for name in ("A", "B"):
            for metric in metrics:
                filename = f"{name}_{metric}.png"
                if not (results / filename).is_file():
                    raise FileNotFoundError(filename)
                parts.append(f'<img src="results/native_5090_rebaseline/course_ab/audit/{filename}" alt="{name} {metric}">')
        return '<div class="figures">' + "".join(parts) + '</div>'
    return {"STATUS": "5090 复现完成 · 讲者信息待补充",
            "FORMAL_REWARD": figures(["reward"]),
            "FORMAL_SUCCESS": figures(["success_rate"]),
            "FORMAL_DISTANCE": figures(["closure_distance"]),
            "FORMAL_SUMMARY": "；".join(cells) + "（五个训练 seed 的均值 ± 样本标准差）。"}


def main():
    """Render an offline HTML deck with repository-local figure references."""
    template = (ROOT / "doc/SLIDES.template.html").read_text()
    content = formal_content()
    kl = json.loads((ROOT / 'doc/results/kl_drawer/final/audit/summary.json').read_text())
    if [r['seed'] for r in kl['seeds']] != [601, 602, 603] or not kl['stable_pass']:
        raise ValueError('KL presentation requires the completed matched experiment')
    content.update(KL_FINAL=' / '.join(f"{100*r['success_rate']:.0f}" for r in kl['seeds'])+'%',
                   KL_TRAINING_SUCCESSES=f"{sum(r['training_successes'] for r in kl['seeds']):,}",
                   KL_SUMMARY=f"仅加入 target_kl=0.02：最终均值 {100*kl['mean_success_rate']:.1f}%，达到跨 seed 稳定通过标准。")
    for key, value in content.items():
        template = template.replace("{{" + key + "}}", value)
    if "{{" in template:
        raise ValueError("Unfilled presentation template field")
    output = ROOT / "doc/SLIDES.html"
    output.write_text(template)
    print(output)


if __name__ == "__main__":
    main()
