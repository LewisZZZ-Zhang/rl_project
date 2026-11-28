"""Render official demonstrations at native224 and cache the frozen PPO features."""

import argparse
import json
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET

import h5py
import imageio.v2 as imageio
import numpy as np
import torch

from rl_project.paths import ROOT
from rl_project.report_native_env import ReportNativeEnv, task_spec
from run_report_ppo import make_encoder, sha, write


def portable_xml(xml):
    """Resolve recorded asset paths against the installed LIBERO/robosuite."""
    from libero.libero.utils.utils import postprocess_model_xml
    tree = ET.fromstring(postprocess_model_xml(xml))
    for element in tree.findall(".//*[@file]"):
        path = element.get("file")
        if "/assets/" in path and "robosuite" not in path:
            path = str(ROOT / "third_party/LIBERO/libero/libero/assets" / path.split("/assets/", 1)[1])
            element.set("file", path)
        if not Path(element.get("file")).exists():
            raise FileNotFoundError(element.get("file"))
    return ET.tostring(tree, encoding="unicode")


def prepare(task, source, output, probe=False):
    """Pair a rendered pre-action simulator state with its recorded action."""
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    spec = task_spec(task)
    if source.name != spec["name"] + "_demo.hdf5":
        raise ValueError("Demonstration file does not match the registered task")
    encoder = make_encoder("cuda")
    language, mask = encoder.encode_instruction(spec["instruction"])
    np.savez(output / "language.npz", language=language, language_mask=mask)
    env = ReportNativeEnv(task)
    env.control.reset()
    camera_names = ('agentview', 'robot0_eye_in_hand')
    def camera_geometry():
        model = env.native.sim.model
        return {name: np.concatenate([model.cam_pos[model.camera_name2id(name)],
                model.cam_quat[model.camera_name2id(name)], [model.cam_fovy[model.camera_name2id(name)]]])
                for name in camera_names}
    online_cameras = camera_geometry()
    started, rows = time.time(), []
    try:
        with h5py.File(source, "r") as data:
            keys = sorted(data["data"], key=lambda x: int(x.split("_")[-1]))
            if keys != [f"demo_{i}" for i in range(50)]:
                raise ValueError("Expected all 50 official demonstrations")
            selected = keys[:1] if probe else keys
            count = sum(min(8, len(data['data'][k]['actions'])) if probe else len(data['data'][k]['actions']) for k in selected)
            required_bytes = count * (2 * 196 * 768 + 8 + 7) * 4
            if shutil.disk_usage(output).free < required_bytes + 10 * 1024**3:
                raise RuntimeError(f'Insufficient cache disk space: need {required_bytes} bytes plus 10GiB reserve')
            arrays = {key: np.lib.format.open_memmap(output / f"{key}.npy", mode="w+", dtype=np.float32,
                      shape=(count, *shape)) for key, shape in
                      {"agentview": (196, 768), "wrist": (196, 768), "state": (8,), "actions": (7,)}.items()}
            offset = 0
            for key in selected:
                demo = data['data'][key]
                states, actions = demo['states'], demo['actions']
                if len(states) != len(actions) or actions.shape[1:] != (7,):
                    raise ValueError("Recorded pre-action state/action lengths differ")
                env.control.reset()
                env.control.reset_from_xml_string(portable_xml(demo.attrs['model_file']))
                env.native.sim.reset()
                for name, geometry in camera_geometry().items():
                    np.testing.assert_allclose(geometry, online_cameras[name], rtol=0, atol=1e-6,
                                               err_msg='Demonstration and online camera geometry differ')
                length = min(8, len(actions)) if probe else len(actions)
                alignment = []
                for first in range(0, length, 4):
                    observations = []
                    for j in range(first, min(first + 4, length)):
                        env.control.set_init_state(states[j])
                        obs = env._observation()
                        observations.append(obs)
                        if j in (0, length // 2, length - 1) and key == 'demo_0':
                            imageio.imwrite(output / f'{key}_frame{j}.png', np.concatenate(
                                [obs[k].transpose(1, 2, 0) for k in ('agentview', 'wrist')], axis=1))
                        # Upstream create_dataset stores post-action obs[j], but
                        # states[j]/actions[j] are pre-action. Compare j to obs[j-1].
                        if j and 'ee_pos' in demo['obs']:
                            alignment.append(float(np.max(np.abs(obs['state'][:3] - demo['obs']['ee_pos'][j-1]))))
                    raw = {k: np.stack([o[k] for o in observations]) for k in observations[0]}
                    encoded = encoder.encode_observations(raw, [spec['instruction']] * len(observations))
                    end = first + len(observations)
                    action = np.asarray(actions[first:end], np.float32)
                    if not np.isfinite(action).all() or np.abs(action).max() > 1.00001:
                        raise ValueError('Demonstrations contain invalid OSC actions')
                    for k in ('agentview', 'wrist', 'state'):
                        arrays[k][offset+first:offset+end] = encoded[k]
                    arrays['actions'][offset+first:offset+end] = action
                rows.append(dict(demo=key, start=offset, stop=offset+length, samples=length,
                                 split='train' if int(key.split('_')[-1]) < 45 else 'validation',
                                 previous_stored_obs_eef_error_max=max(alignment) if alignment else None))
                offset += length
                write(output / 'progress.json', dict(stage='render_and_encode', task=task, demos=len(rows),
                      total_demos=len(selected), samples=offset, elapsed_seconds=time.time()-started))
            for array in arrays.values():
                array.flush()
        encoder.assert_frozen()
        write(output / 'dataset.json', dict(complete=True, engineering_only=probe, task=task,
              source=str(source), source_sha256=sha(source), instruction=spec['instruction'],
              source_revision='f13aa24a3da8c43c7225569f28c562979fa0e35a',
              native224=True, feature_dtype='float32', state_dimension=8, action_dimension=7,
              offline_online_camera_geometry_equal=True,
              pairing='render states[t] before actions[t]; do not use stored post-action RGB',
              split='demo_0..44 training; demo_45..49 validation; no claimed official-state holdout',
              episodes=rows, samples=offset, elapsed_seconds=time.time()-started,
              files={p.name: sha(p) for p in output.iterdir() if p.suffix in ('.npy', '.npz')},
              encoder_source_sha256=sha(ROOT/'src/rl_project/multimodal_encoder.py'),
              environment_source_sha256=sha(ROOT/'src/rl_project/report_native_env.py')))
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['T1', 'T2', 'T3', 'T4'], required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    prepare(args.task, args.source, args.output, args.probe)
