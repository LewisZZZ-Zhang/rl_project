"""Force-controlled fixture probe of RoboDojo plug/socket collision geometry.

This is NOT robot training: the plug is held by a virtual compliant fixture.
Only episode initialization teleports bodies. All subsequent motion uses forces.
Measured insertion is not the native benchmark's full-task success predicate.
"""
from probe_bootstrap import *
from pathlib import Path
from scipy.spatial.transform import Rotation
from pxr import UsdPhysics
from PIL import Image

out = Path(args.out)
plug_key = next(k for k in objs if 'charger' in k)
socket_key = next(k for k in objs if 'socket' in k)
plug, socket = objs[plug_key], objs[socket_key]
pv, sv = physx_views[plug_key], physx_views[socket_key]

def pose(view):
    v = npy(view.get_transforms())[0]
    return v[:3], Rotation.from_quat(v[3:7])

sp, sr = pose(sv)
scale = npy(socket.get_local_scale())
plug_scale = npy(plug.get_local_scale())
api = UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(socket._prim_path))
api.CreateKinematicEnabledAttr(True)
mass = float(plug.get_mass())
dt = float(cfg.sim.dt)
print('PROBE_SETUP', plug_key, socket_key, sp, scale, plug_scale, mass, dt, flush=True)

def capture(name):
    env.obs_manager.render_for_capture()
    ob = env.obs_manager.get_obs(env_idx_list=[0])[0]
    rgb = np.asarray(ob['vision']['cam_head']['color'])
    Image.fromarray(rgb).save(out / (name + '.png'))

def bounded(v, maximum):
    return v * min(1., maximum / max(np.linalg.norm(v), 1e-12))

def tensor(v):
    return torch.as_tensor(np.asarray(v), dtype=torch.float32, device=plug._rigid_prim_view._device)

cases = []
# Metadata provides the socket's three nominal insertion targets.
# Test both symmetric plug yaws; offset controls use the middle socket.
for hole, xy in [('middle', [0.008, 0.007]), ('right', [0.044, 0.005]), ('left', [-0.030, 0.007])]:
    for yaw in [0, 180]:
        cases.append((f'{hole}_yaw{yaw}', xy, 0., yaw))
for offset in [-0.008, 0.008]:
    cases.append((f'middle_offset{offset:+.3f}', [0.008, 0.007], offset, 0))

rows = []
for name, xy, offset, yaw in cases:
    desired_r = sr * Rotation.from_euler('z', yaw, degrees=True) * Rotation.from_euler('x', 90, degrees=True)
    insert_local = np.array([0., -0.014, 0.]) * plug_scale
    target_xy = np.array([xy[0] + offset, xy[1]]) * scale[:2]
    start_frame = sp + sr.apply([*target_xy, 0.070 * scale[2]])
    start_origin = start_frame - desired_r.apply(insert_local)
    qxyzw = desired_r.as_quat()
    plug.set_world_pose(position=start_origin, orientation=np.r_[qxyzw[3], qxyzw[:3]])
    plug._rigid_prim_view.set_velocities(tensor(np.zeros((1, 6))))
    trace = []
    for i in range(1000):
        # 0.4 s hold, 2.4 s descent, then hold. Same path for every case.
        alpha = np.clip((i * dt - 0.4) / 2.4, 0., 1.)
        target_frame = sp + sr.apply([*target_xy, (0.070 - 0.066 * alpha) * scale[2]])
        target_origin = target_frame - desired_r.apply(insert_local)
        p, r = pose(pv)
        vel = npy(pv.get_velocities())[0]
        force = bounded(150. * (target_origin - p) - 3. * vel[:3] + np.array([0., 0., mass * 9.81]), 2.)
        torque = bounded(0.02 * (desired_r * r.inv()).as_rotvec() - 0.001 * vel[3:], 0.010)
        plug._rigid_prim_view.apply_forces_and_torques_at_pos(
            forces=tensor([force]), torques=tensor([torque]), is_global=True)
        env.sim_step(render=False)
        if i % 10 == 0 or i == 999:
            p, r = pose(pv)
            local = sr.inv().apply(p + r.apply(insert_local) - sp)
            trace.append(dict(step=i, local_insert_frame_m=local.tolist(), target_frame_z_m=float((0.070-0.066*alpha)*scale[2]),
                              angle_error_deg=float(np.degrees((desired_r*r.inv()).magnitude())),
                              force_N=force.tolist(), socket_shift_m=float(np.linalg.norm(pose(sv)[0]-sp))))
        if i in (0, 400, 999):
            capture(f'{name}_step{i}')
    tail = trace[-20:]
    item = dict(case=name, offset_m=offset, yaw_deg=yaw,
                final_frame_z_m=trace[-1]['local_insert_frame_m'][2],
                min_frame_z_m=min(t['local_insert_frame_m'][2] for t in trace),
                final_angle_error_deg=trace[-1]['angle_error_deg'],
                max_socket_shift_m=max(t['socket_shift_m'] for t in trace),
                trace=trace)
    rows.append(item)
    (out / 'partial.json').write_text(json.dumps(rows, indent=2))
    print('CASE_COMPLETE', name, {k:v for k,v in item.items() if k != 'trace'}, flush=True)

result = dict(status='completed', kind='compliant_fixture_contact_probe', task='plug_in_charger',
              layout=args.layout, steps_per_case=1000, cases=rows,
              socket_fixed=True, force_limit_N=2., torque_limit_Nm=.010, mass_kg=mass,
              socket_scale=scale.tolist(), plug_scale=plug_scale.tolist(),
              interpretation='Geometry/control feasibility only. No learned policy, no SFT prefix, no robot grasp, no full-task success claim.')
(out / 'result.json').write_text(json.dumps(result, indent=2))
print('PROBE_COMPLETED', flush=True)
env.close()
app.close()
