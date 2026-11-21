"""Archive healthy scheduled M20 snapshots without polling or changing trainers.

Default is a read-only preview. Use --write after reviewing the scheduled snapshot.
Terminal or anomalous snapshots require explicit investigation, not this helper.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/frozen_reward_budget"
DOC = ROOT / "doc/results/frozen_reward_budget"


def read(path):
    """Decode an existing JSON record."""
    return json.loads(path.read_text())


def digest(data):
    """Hash the exact bytes copied to the evidence archive."""
    return hashlib.sha256(data).hexdigest()


def prepare():
    """Validate the recorded interval, source, seed identities and archive bytes."""
    target = DOC / "monitor_checks_v1"
    previous = read(target / "verification.json")
    monitor_hash = digest((ROOT / "scripts/monitor_frozen_reward_budget_campaign.py").read_bytes())
    assert monitor_hash == previous["monitor_source_sha256"], "Monitor source changed"
    schedule = read(BASE / "monitor_schedule_v1.json")
    assert schedule["interval_seconds"] == 1800
    first_bytes = (DOC / "monitor_first_check_v1.json").read_bytes()
    first = json.loads(first_bytes)
    sources = sorted((BASE / "scheduled_monitor_v1").glob("[0-9]*.json"))
    sources = [p for p in sources if int(p.stem) <= int(schedule["last_training_check_at"])]
    assert sources and sources[0].read_bytes() == first_bytes
    records = [read(p) for p in sources]
    assert records[-1]["checked_at"] == schedule["last_training_check_at"]
    assert str(sources[-1].relative_to(ROOT)) == schedule["last_snapshot"]
    intervals = [b["checked_at"] - a["checked_at"] for a, b in zip(records, records[1:])]
    assert all(1800 <= value < 1805 for value in intervals), "Unexpected scheduled interval"
    identities = [(r["seed"], r["pid"]) for r in first["seeds"]]
    assert [seed for seed, _ in identities] == [701, 702, 703]
    for record in records:
        assert record["training_phase"] == "running" and not record["alerts"]
        assert record["coordinator"]["live"]
        assert [(r["seed"], r["pid"]) for r in record["seeds"]] == identities
        for row in record["seeds"]:
            assert row["live"] and not row["final_complete"] and not row["nonfinite_metrics"]
            assert row["budget_steps"] == 4014080 and 0 < row["steps"] < 4014080
    assert all(y["steps"] > x["steps"] for a, b in zip(records, records[1:])
               for x, y in zip(a["seeds"], b["seeds"])), "A seed did not advance"
    payloads = {p.name: p.read_bytes() for p in sources[1:]}
    for name, expected in previous["artifacts"].items():
        assert name in payloads and digest(payloads[name]) == expected
        assert (target / name).read_bytes() == payloads[name]
    new = {name: data for name, data in payloads.items() if name not in previous["artifacts"]}
    for name, data in new.items():
        assert not (target / name).exists() or (target / name).read_bytes() == data
    verification = dict(passed=True, checks=len(records), actual_intervals_seconds=intervals,
                        all_seeds_advanced=True, alerts=[], monitor_source_sha256=monitor_hash,
                        artifacts={name: digest(data) for name, data in payloads.items()},
                        next_check_at=schedule["next_training_check_at"])
    return target, new, verification


def describe(data, name):
    """Describe a dated observation without claiming final or prefix audit success."""
    record = json.loads(data)
    stamp = datetime.fromtimestamp(record["checked_at"], ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    rows = record["seeds"]
    steps = "／".join(f"{r['steps']:,}" for r in rows)
    remaining = [r["estimated_remaining_training_hours"] for r in rows]
    captures = "／".join("已保存" if r["prefix_capture_present"] else "未保存" for r in rows)
    scores = "／".join(f"{100*r['intermediate_success_rate']:.0f}%" for r in rows)
    return (f"\n## 定时检查（{stamp}，上海）\n\n"
            f"[原始记录](monitor_checks_v1/{name})无告警或非有限数值，701／702／703均存活，"
            f"分别完成{steps}步。外推剩余训练约{min(remaining):.1f}–{max(remaining):.1f}小时，后处理另计。"
            f"原预算边界模型依次为{captures}；文件存在不等于前缀一致性审核通过，独立审核仍待后处理。"
            f"最近中途验证为{scores}，不作为最终成绩，不改变固定预算或检查点选择。\n")


def main():
    """Preview or save immutable scheduled records; never stage, commit or train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    target, new, verification = prepare()
    if args.write and new:
        for name, data in new.items():
            path = target / name
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(data)
        path = target / "verification.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(verification, indent=2) + "\n")
        temp.replace(path)
        readme = DOC / "README.md"
        text = readme.read_text()
        for name, data in new.items():
            if f"](monitor_checks_v1/{name})" not in text:
                text += describe(data, name)
        readme.write_text(text)
    print(json.dumps(dict(written=args.write, new_snapshots=list(new),
                          checks=verification["checks"], next_check_at=verification["next_check_at"])))


if __name__ == "__main__":
    main()
