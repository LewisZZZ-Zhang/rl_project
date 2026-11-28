"""Cloud-only batched LIBERO physics/render bootstrap; not a training result."""
import os, sys, json, time
from pathlib import Path

B = Path(os.environ['WARP_WORKSPACE'])
sys.path.insert(0, str(B / 'dependencies'))
import numpy as np
import mujoco
import mujoco_warp as mjw
import warp as wp

def stage(data):
    p = B / 'output/stage.tmp'
    p.write_text(json.dumps(data, indent=2)); p.replace(B / 'output/stage.json')

wp.init()
if not wp.is_cuda_available():
    raise RuntimeError('GPU experiment requires CUDA; CPU execution is not this experiment')
wp.set_device('cuda:0')
rows = []
for task in range(3):
    n = 128
    stage(dict(stage='loading_real_LIBERO_scene', task=task, worlds=n))
    cpu = mujoco.MjModel.from_xml_path(str(B / f'assets/task{task}.xml'))
    initial = np.load(B / f'assets/task{task}.npz')
    data = mujoco.MjData(cpu)
    data.qpos[:] = initial['qpos']; data.qvel[:] = initial['qvel']
    data.ctrl[:] = initial['ctrl']; mujoco.mj_forward(cpu, data)
    model = mjw.put_model(cpu)
    batch = mjw.put_data(cpu, data, nworld=n, nconmax=128, njmax=1024)
    stage(dict(stage='compiling_physics', task=task, worlds=n))
    mjw.step(model, batch); wp.synchronize()
    with wp.ScopedCapture() as capture:
        mjw.step(model, batch)
    wp.capture_launch(capture.graph); wp.synchronize()
    start = time.perf_counter()
    for _ in range(25): wp.capture_launch(capture.graph)
    wp.synchronize()
    seconds = time.perf_counter() - start
    cameras = [mujoco.mj_id2name(cpu, mujoco.mjtObj.mjOBJ_CAMERA, i)
               in ('agentview', 'robot0_eye_in_hand') for i in range(cpu.ncam)]
    assert sum(cameras) == 2, cameras
    stage(dict(stage='compiling_batched_camera_renderer', task=task, worlds=n))
    rc = mjw.create_render_context(cpu, nworld=n, cam_res=(128,128),
                                  cam_active=cameras, render_rgb=True, use_textures=True)
    mjw.refit_bvh(model, batch, rc); mjw.render(model, batch, rc); wp.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        mjw.refit_bvh(model, batch, rc); mjw.render(model, batch, rc)
    wp.synchronize()
    render_seconds = (time.perf_counter() - start) / 5
    packed = rc.rgb_data.numpy()
    from PIL import Image
    rgb = np.stack([(packed[0] >> 16) & 255, (packed[0] >> 8) & 255, packed[0] & 255], -1).astype(np.uint8)
    for camera, frame in enumerate(rgb.reshape(-1,128,128,3)):
        Image.fromarray(frame).save(B / f'output/task{task}-camera{camera}.png')
    rows.append(dict(task=task, worlds=n, device=str(wp.get_device()), physics_world_steps_per_second=n*25/seconds,
                     render_batch_seconds=render_seconds, rgb_shape=list(packed.shape),
                     scope='physics and camera bootstrap; no OSC controller or policy rollout yet'))
    stage(dict(stage='task_complete', rows=rows))
    del rc, batch, model, capture
(B/'output/bootstrap-result.json').write_text(json.dumps(rows, indent=2))
