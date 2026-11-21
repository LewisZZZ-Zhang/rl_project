"""Compose synchronized report panels from the local LIBERO drawer replays."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def sections(outputs, native=False):
    """Return named ablation, progress, and action-mode clip selections for the requested historical or native layout."""
    if native:
        root = outputs / "native_5090_rebaseline"
        state = root / "drawer_open_state_long/replay"
        sparse = root / "drawer_open_visual_sparse/replay"
        shaped_state = root / "drawer_open_state_shaped/replay"
        final = root / "drawer_open_visual_shaped/replay"
        rollouts = root / "drawer_open_visual_shaped/rollouts"
        early, middle = (rollouts / f"step{s}_deterministic" for s in (100352, 501760))
        result = {
            "matrix": ("Four-group ablation  |  Native 5090 final policies", [
                ("8D / sparse", state), ("8D + RGB / sparse", sparse),
                ("8D / shaped", shaped_state), ("8D + RGB / shaped", final)]),
            "observation": ("Observation ablation  |  Native 5090, sparse reward", [
                ("8D robot state", state), ("8D state + two RGB views", sparse)]),
            "reward": ("Training reward ablation  |  Native 5090 visual policies", [
                ("Native sparse reward", sparse), ("Reach and pull shaping", final)]),
            "progress": ("Training progress  |  Native 5090 visual shaping", [
                ("100,352 steps", early), ("501,760 steps", middle), ("1,003,520 steps", final)]),
        }
        for name, step in (("early", 100352), ("middle", 501760)):
            result[f"exploration_{name}"] = (f"Exploration replay  |  Native 5090 at {step:,} steps", [
                ("Deterministic action", rollouts / f"step{step}_deterministic"),
                ("Sampled action", rollouts / f"step{step}_sampled")])
        return result
    study = outputs / "drawer_reward_study"
    sparse = outputs / "ladder_open_drawer_visual_long_replay_seed601"
    proprio = outputs / "ladder_open_drawer_long_replay_seed601"
    final = study / "replay"
    state_shaped = study / "state_replay"
    early = study / "rollouts/step100352"
    middle = study / "rollouts/step501760"
    result = {
        "matrix": ("Four-group ablation  |  Final policies, 1,003,520 steps per seed", [
            ("8D / sparse", proprio), ("8D + RGB / sparse", sparse),
            ("8D / shaped", state_shaped), ("8D + RGB / shaped", final)]),
        "observation": ("Observation ablation  |  Sparse reward, final policies", [
            ("8D robot state", proprio), ("8D state + two RGB views", sparse)]),
        "reward": ("Training reward ablation  |  8D state + two RGB views, final policies", [
            ("Native sparse reward", sparse), ("Reach and pull shaping", final)]),
        "progress": ("Training progress  |  Visual policy, reach and pull shaping", [
            ("100,352 steps", early / "seed601"), ("501,760 steps", middle / "seed601"),
            ("1,003,520 steps", final)]),
    }
    for name, stage, steps in [("early", early, 100352), ("middle", middle, 501760)]:
        result[f"exploration_{name}"] = (
            f"Exploration replay  |  Same visual policy at {steps:,} steps", [
                ("Deterministic action", stage / "seed601"),
                ("Sampled action", stage / "seed601_sampled")])
    return result


def compose(title, sources, state, output, *, seed=601, task='open_drawer'):
    """Validate matched 20-Hz replays and compose a synchronized panel, holding shorter clips at their final frame and saving source metadata."""
    task_label = {'open_drawer': 'Open top drawer', 'place_bowl': 'Place bowl in top drawer'}[task]
    width, height = 480, 360
    heading = ImageFont.truetype("DejaVuSans.ttf", 21)
    label = ImageFont.truetype("DejaVuSans.ttf", 17)
    clips, index = [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for name, directory in sources:
            report = json.loads((directory / "replay.json").read_text())
            episode, = (e for e in report["episodes"] if e["initial_state_id"] == state)
            prefix = directory / f"state_{state}"
            video = prefix.with_suffix(".mp4")
            trajectory = json.loads((directory / f"{prefix.name}_trajectory.json").read_text())
            records = [episode["initial"], *trajectory]
            reader = stack.enter_context(imageio.get_reader(video))
            frames, _ = imageio_ffmpeg.count_frames_and_secs(str(video))
            if (report["seed"] != seed or frames != len(records) or frames != episode["steps"] + 1
                    or reader.get_meta_data()["fps"] != 20
                    or [r["step"] for r in trajectory] != list(range(1, frames))):
                raise ValueError(f"Replay timing or seed mismatch: {directory}")
            start = directory / f"{prefix.name}_initial.png"
            initial_hash = hashlib.sha256(start.read_bytes()).hexdigest()
            index.append(dict(label=name, video=str(video), initial_sha256=initial_hash,
                              model_sha256=report["model_sha256"], steps=episode["steps"],
                              native_success=episode["final"]["is_success"]))
            if report.get("action_mode") == "sampled":
                name += f"  |  RNG {report['action_seed_base'] + state - 30}"
            clips.append((name, records, reader))
        if len({s["initial_sha256"] for s in index}) != 1:
            raise ValueError("The saved initial frames differ")
        if title.startswith("Exploration") and len({s["model_sha256"] for s in index}) != 1:
            raise ValueError("The exploration pair uses different policies")
        if output.exists():
            raise FileExistsError(output)
        tmp = output.with_suffix(".partial.mp4")
        count = max(len(records) for _, records, _ in clips)
        last_images = [None] * len(clips)
        with imageio.get_writer(tmp, fps=20, macro_block_size=1, ffmpeg_params=["-threads", "2"]) as writer:
            for step in range(count):
                canvas = Image.new("RGB", (width * len(clips), height + 128), "#16202a")
                draw = ImageDraw.Draw(canvas)
                draw.text((12, 5), title, font=heading)
                draw.text((12, 34), f"{task_label}   /   training seed {seed}   /   validation state {state}   /   20 Hz", font=label)
                for i, (name, records, reader) in enumerate(clips):
                    x = width * i
                    last = len(records) - 1
                    if step <= last:
                        last_images[i] = Image.fromarray(reader.get_next_data()).resize((width, height), Image.Resampling.LANCZOS)
                    canvas.paste(last_images[i], (x, 86))
                    draw.text((x + 12, 60), name, font=label)
                    record = records[min(step, last)]
                    metric = (f"opening {-100 * record['joint_qpos']:.1f} cm" if task == 'open_drawer'
                              else f"goal distance {100 * record['goal_gap']:.1f} cm")
                    status = "SUCCESS" if record["is_success"] else ("TIME LIMIT" if step >= last else "")
                    draw.text((x + 12, height + 96), f"Step {min(step, last):3d}   |   {metric}   {status}", font=label)
                writer.append_data(np.asarray(canvas))
        if imageio_ffmpeg.count_frames_and_secs(str(tmp))[0] != count:
            raise ValueError("Rendered panel frame count differs from the source")
        tmp.replace(output)
    output.with_suffix(".json").write_text(json.dumps(dict(title=title, seed=seed, task=task, state=state, fps=20, frames=count,
                                                          sources=index), indent=2) + "\n")


def main():
    """Select a named drawer panel and initial state, then compose it from the requested replay layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=sections(Path()))
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--native", action="store_true", help="Use the completed native 5090 replication")
    parser.add_argument("--state", type=int, default=30, choices=(30, 31, 32))
    args = parser.parse_args()
    title, sources = sections(args.outputs, args.native)[args.section]
    root = "native_5090_rebaseline" if args.native else "drawer_reward_study"
    destination = args.outputs / root / "demo" / f"{args.section}_state{args.state}.mp4"
    compose(title, sources, args.state, destination)


if __name__ == "__main__":
    main()
