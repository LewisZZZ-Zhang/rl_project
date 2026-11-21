"""Small PPO pilot: lateral correction during force-controlled insertion.

Uses a virtual compliant fixture, privileged relative pose and a fixed downward
motion. Does not train grasping, orientation control, SFT, or the robot arm.
Sparse reward requires 5 consecutive successful control steps. Fixed final model.
"""
from probe_bootstrap import *
from pathlib import Path
from scipy.spatial.transform import Rotation
from pxr import UsdPhysics
from PIL import Image
import torch.nn as nn

torch.set_num_threads(1)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
out = Path(args.out)
plug_key = next(k for k in objs if 'charger' in k)
socket_key = next(k for k in objs if 'socket' in k)
plug, socket = objs[plug_key], objs[socket_key]
pv, sv = physx_views[plug_key], physx_views[socket_key]

def pose(view):
    v = npy(view.get_transforms())[0]
    return v[:3], Rotation.from_quat(v[3:7])

sp, sr = pose(sv)
UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(socket._prim_path)).CreateKinematicEnabledAttr(True)
mass = float(plug.get_mass())
assert np.allclose(npy(socket.get_local_scale()), 1.)
assert np.allclose(npy(plug.get_local_scale()), 1.)
desired_r = sr * Rotation.from_euler('x', 90, degrees=True)
insert_local = np.array([0., -.014, 0.])
goal_xy = np.array([.044, .005])

def tensor(v):
    return torch.as_tensor(np.asarray(v), dtype=torch.float32, device=plug._rigid_prim_view._device)

def bounded(v, maximum):
    return v * min(1., maximum / max(np.linalg.norm(v), 1e-12))

def capture(name):
    # Accumulate a few frames after the physical state has changed.
    for _ in range(4):
        env.obs_manager.render_for_capture()
    ob = env.obs_manager.get_obs(env_idx_list=[0])[0]
    Image.fromarray(np.asarray(ob['vision']['cam_head']['color'])).save(out / (name + '.png'))

class Insertion:
    def reset(self, offset):
        self.ref_xy = goal_xy + np.asarray(offset)
        self.t = 0
        self.hold = 0
        self.steps = []
        origin = sp + sr.apply([*self.ref_xy, .035]) - desired_r.apply(insert_local)
        q = desired_r.as_quat()
        plug.set_world_pose(position=origin, orientation=np.r_[q[3], q[:3]])
        plug._rigid_prim_view.set_velocities(tensor(np.zeros((1, 6))))
        return self.obs()

    def obs(self):
        p, r = pose(pv)
        self.local = sr.inv().apply(p + r.apply(insert_local) - sp)
        self.angle = float(np.degrees((desired_r * r.inv()).magnitude()))
        v = npy(pv.get_velocities())[0]
        return np.asarray([*((self.local - np.r_[goal_xy, .0062]) / .01),
                           *(sr.inv().apply(v[:3]) / .1),
                           *((self.ref_xy-goal_xy) / .01), self.t/80.], dtype=np.float32)

    def step(self, action):
        self.ref_xy = np.clip(self.ref_xy + np.clip(action, -1., 1.) * .0006, goal_xy-.008, goal_xy+.008)
        z = .035 - .031 * min(self.t/60., 1.)
        target = sp + sr.apply([*self.ref_xy, z]) - desired_r.apply(insert_local)
        for _ in range(10):
            p, r = pose(pv)
            vel = npy(pv.get_velocities())[0]
            f = bounded(150.*(target-p)-3.*vel[:3]+np.array([0., 0., mass*9.81]), 2.)
            tau = bounded(.02*(desired_r*r.inv()).as_rotvec()-.001*vel[3:], .010)
            plug._rigid_prim_view.apply_forces_and_torques_at_pos(forces=tensor([f]), torques=tensor([tau]), is_global=True)
            env.sim_step(render=False)
        self.t += 1
        obs = self.obs()
        good = (.003 < self.local[2] < .009 and np.linalg.norm(self.local[:2]-goal_xy) < .0025 and self.angle < 5.)
        self.hold = self.hold+1 if good else 0
        success = self.hold >= 5
        unsafe = self.angle > 45. or self.local[2] < -.002 or np.linalg.norm(self.local[:2]-goal_xy) > .025
        done = success or unsafe or self.t >= 80
        self.steps.append(dict(step=self.t, frame=self.local.tolist(), angle_deg=self.angle, success=success))
        return obs, float(success), done, success

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(9, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
        self.critic = nn.Sequential(nn.Linear(9, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.logstd = nn.Parameter(torch.full((2,), -.7))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, x):
        return torch.distributions.Normal(self.actor(x), self.logstd.exp()), self.critic(x).squeeze(-1)

task = Insertion()
policy = Policy()
optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
test_offsets = [[x*.001, y*.001] for x,y in [(0,0),(-1,0),(1,0),(0,-1),(0,1),(-2,-2),(-2,2),(2,-2),(2,2),(-3,0),(3,0),(0,3)]]

def evaluate(tag, model):
    results = []
    for i, off in enumerate(test_offsets):
        obs = task.reset(off)
        if i in [0,5]:
            capture(f'{tag}_{i}_initial')
        done = False
        while not done:
            with torch.no_grad():
                action = np.zeros(2) if model is None else model(torch.from_numpy(obs))[0].mean.numpy()
            obs, _, done, success = task.step(action)
        result = dict(offset_m=off, success=success, steps=task.steps)
        results.append(result)
        if i in [0,5]:
            capture(f'{tag}_{i}_final')
    print('EVAL', tag, sum(r['success'] for r in results), len(results), flush=True)
    (out / f'{tag}.json').write_text(json.dumps(results, indent=2))
    return results

baseline = evaluate('before', None)
obs = task.reset(rng.uniform(-.003, .003, 2))
completed_episodes = []
training = []
for update in range(32):
    buf = []
    for _ in range(128):
        with torch.no_grad():
            dist, value = policy(torch.from_numpy(obs))
            action = dist.sample()
            logprob = dist.log_prob(action).sum()
        new_obs, reward, done, success = task.step(action.numpy())
        buf.append((obs.copy(), action.numpy(), float(logprob), float(value), reward, done))
        obs = new_obs
        if done:
            completed_episodes.append(dict(success=success, steps=task.t))
            obs = task.reset(rng.uniform(-.003, .003, 2))
    with torch.no_grad():
        next_value = float(policy(torch.from_numpy(obs))[1])
    adv = np.zeros(len(buf), dtype=np.float32)
    last_gae = 0.
    for i in reversed(range(len(buf))):
        nonterminal = 1.-float(buf[i][5])
        delta = buf[i][4] + .98*next_value*nonterminal - buf[i][3]
        last_gae = delta + .98*.95*nonterminal*last_gae
        adv[i] = last_gae
        next_value = buf[i][3]
    observations = torch.tensor(np.asarray([b[0] for b in buf]), dtype=torch.float32)
    actions = torch.tensor(np.asarray([b[1] for b in buf]), dtype=torch.float32)
    old_log = torch.tensor([b[2] for b in buf], dtype=torch.float32)
    returns = torch.tensor(adv+np.asarray([b[3] for b in buf]), dtype=torch.float32)
    advantages = torch.tensor((adv-adv.mean())/(adv.std()+1e-8))
    for epoch in range(4):
        for ids in torch.randperm(128).split(64):
            dist, values = policy(observations[ids])
            ratio = (dist.log_prob(actions[ids]).sum(-1)-old_log[ids]).exp()
            actor_loss = -torch.minimum(ratio*advantages[ids], ratio.clamp(.8,1.2)*advantages[ids]).mean()
            loss = actor_loss + .5*(values-returns[ids]).square().mean() - .001*dist.entropy().sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), .5)
            optimizer.step()
    row = dict(update=update+1, actions=(update+1)*128, completed_episodes=len(completed_episodes),
               successes=sum(e['success'] for e in completed_episodes), final_loss=float(loss.detach()))
    training.append(row)
    (out/'training.json').write_text(json.dumps(training, indent=2))
    print('TRAIN', row, flush=True)

torch.save(policy.state_dict(), out/'final_policy.pt')
after = evaluate('after', policy)
result = dict(status='completed', seed=args.seed, training_actions=4096, physics_substeps_per_action=10,
              baseline_successes=sum(r['success'] for r in baseline), final_successes=sum(r['success'] for r in after),
              evaluation_cases=len(test_offsets), test_offsets_m=test_offsets,
              training_episodes=completed_episodes, training=training,
              scope='Privileged-state lateral fixture PPO pilot. Fixed descent and orientation servo. No robot grasp, SFT, adaptive curriculum, or generalization claim.',
              success='Insertion reference height 3–9 mm above socket origin, xy error <2.5 mm, orientation error <5 deg, held for 5 control steps.',
              reward='1 at success, 0 otherwise', checkpoint='fixed final after 4096 actions')
(out/'result.json').write_text(json.dumps(result, indent=2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1,2,figsize=(10,4))
axes[0].bar(['Straight descent', 'PPO final'], [result['baseline_successes'],result['final_successes']])
axes[0].set(ylim=(0,12), ylabel='Successes / 12 fixed offsets', title='Deterministic execution')
axes[1].plot([r['actions'] for r in training], [r['successes'] for r in training])
axes[1].set(xlabel='Training actions', ylabel='Cumulative training successes')
fig.suptitle('Terminal insertion pilot — virtual fixture, one seed')
fig.tight_layout();fig.savefig(out/'learning_curve.png',dpi=140)
print('RL_COMPLETED', {k:v for k,v in result.items() if k not in ['training','training_episodes']}, flush=True)
env.close()
app.close()
