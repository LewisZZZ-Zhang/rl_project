"""Initialize the existing RoboDojo environment for contact diagnostics.
Adapted from the shared runtime motion_test.py environment setup.
No trained policy or robot task success is implied by this probe.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("RD_SRC", os.getcwd())
for p in (os.path.join(ROOT, "XPolicyLab"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(ROOT)
os.environ.setdefault("ROBODOJO_RUN_ID", "insertion_contact_probe_" + time.strftime("%Y%m%d_%H%M%S"))

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="plug_in_charger")
ap.add_argument("--layout", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--env-cfg", default="arx_x5_depth")
ap.add_argument("--out", required=True)
ap.add_argument("--arm", default="auto")
ap.add_argument("--negative-control", action="store_true",
                help="re-create the 6.1 bug (/physics/updateToUsd=False after env build) to show the test catches it")
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
args.enable_cameras = True
if not getattr(args, "experience", None):
    args.experience = os.path.join(ROOT, "third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit")
if not getattr(args, "kit_args", None):
    args.kit_args = ("--/app/extensions/registryEnabled=false --/renderer/multiGpu/enabled=false "
                     "--/plugins/carb.tasking.plugin/threadCount=16")
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # noqa: E402

add_zero_delay_kit_args(args)
app = AppLauncher(args).app

import carb  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

sys.path.insert(0, "/opt/rd/extras/gtlog")
import rd_gtlog  # noqa: E402  (the GT logger's own pose reader)
import src.eval_client.eval_env as eval_env_mod  # noqa: E402
from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR  # noqa: E402
from utils.load_file import load_yaml  # noqa: E402
from utils.pipeline_utils import process_config, process_randomization  # noqa: E402

os.makedirs(args.out, exist_ok=True)
CAMS = ["cam_head", "cam_left_wrist", "cam_right_wrist"]


def npy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def quat_wxyz_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def pose7_T(p):
    T = np.eye(4)
    T[:3, :3] = quat_wxyz_to_R(p[3:7])
    T[:3, 3] = p[:3]
    return T


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


class _NullClient:
    def __init__(self, *a, **k): pass
    def call(self, *a, **k): return None
    def close(self): pass


# ---------------- env (mirrors src/eval_client/main.py) ----------------
task_registry = __import__(f"task.{BENCHMARK}.task_registry", fromlist=["task_config_path"])
eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, args.env_cfg + ".yml"))
eval_cfg.update(task_name=args.task, num_envs=1, device_id=0, eval_batch=False, policy_name="insertion_contact_probe",
                additional_info="insertion_contact_probe", seed=args.seed, physx_monitor_enabled=False)
deploy_cfg = dict(policy_name="insertion_contact_probe", port=0, host="localhost", protocol="ws", policy_server_url="ws://localhost:0",
                  evaluation_id="insertion_contact_probe", trial_id="insertion_contact_probe", action_case_id="insertion_contact_probe", repeat_index=None)
cfg = OmegaConf.create({
    "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
    "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
    "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
    "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
    "task_env": load_yaml(task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), args.task)),
    "eval_cfg": eval_cfg, "deploy_cfg": deploy_cfg})
OmegaConf.update(cfg, "sim.scene.num_envs", 1, force_add=True)
OmegaConf.update(cfg, "sim.render.antialiasing_mode", "Off", force_add=True)
cfg = process_randomization(cfg)
cfg, _ = process_config(cfg, task_name=args.task)
OmegaConf.update(cfg, "camera.default_frequency", cfg.eval_cfg["observation"].get("collect_freq", 0), force_add=True)
cfg.sim.seed = [0]
eval_env_mod.WsModelClient = _NullClient
env = eval_env_mod.create_eval_env(cfg, app, resume_state=None)
env.reset(seed=[args.layout])

st = carb.settings.get_settings()
if args.negative_control:
    st.set_bool("/physics/updateToUsd", False)
settings = {k: st.get(k) for k in ["/physics/updateToUsd", "/physics/fabricEnabled", "/physics/suppressReadback",
                                   "/physics/updateVelocitiesToUsd"]}
print("[motion] settings", settings, "device", env.device, "use_fabric", env.use_fabric, flush=True)

rm = env.robot_manager
robots = {r.arm_name: r for r in rm.robot_list if r.type == "target"}
stage = __import__("omni.usd").usd.get_context().get_stage()
objs = {k: o for k, o in env.scene_manager.get_objects(env_ids=[0], object_type="rigid").items()}
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

sim_view = SimulationManager.get_physics_sim_view()
physx_views = {}
for k, o in objs.items():
    try:
        physx_views[k] = sim_view.create_rigid_body_view(o._prim_path)
    except Exception as e:
        print("[motion] physx view failed", k, e, flush=True)

