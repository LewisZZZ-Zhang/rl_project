"""Export existing LIBERO scenes using the original runtime, without changing assets."""
import json, os, sys
from pathlib import Path
import numpy as np

BASE = Path(os.environ['BC_WORKSPACE'])
OUT = Path(os.environ['WARP_WORKSPACE']) / 'assets'
sys.path.insert(0, str(BASE / 'source'))
from joint_common import JointEnv, TASKS

env = JointEnv(None, None)
manifest = []
try:
    for task, name in enumerate(TASKS):
        env.reset(task=task, initial=0)
        native = env.env.env
        (OUT / f'task{task}.xml').write_text(native.sim.model.get_xml())
        np.savez(OUT / f'task{task}.npz', qpos=native.sim.data.qpos.copy(),
                 qvel=native.sim.data.qvel.copy(), ctrl=native.sim.data.ctrl.copy(),
                 official_initial_states=np.asarray(env.initial_states[task]))
        manifest.append(dict(task=task, name=name, nq=native.sim.model.nq,
                             nv=native.sim.model.nv, control_hz=20,
                             timestep=native.sim.model.opt.timestep,
                             cameras=['agentview', 'robot0_eye_in_hand']))
    (OUT / 'scenes.json').write_text(json.dumps(manifest, indent=2))
finally:
    env.close()
