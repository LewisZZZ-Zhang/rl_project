"""Original horizontal Panda gripper; seven-channel world-delta OSC only."""
from forcevla_connector.runtime import configure_mujoco_gl
configure_mujoco_gl()
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from robosuite.environments.manipulation.lift import Lift
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from forcevla_connector.environment import make_connector_controller_config


def attr(x): return ' '.join(str(float(v)) for v in x)

class PandaDistanceEnv(Lift):
    def __init__(self,scene,render=False):
        self.scene=scene; self.render_images=render
        super().__init__(robots='Panda',controller_configs=make_connector_controller_config(kp=(150.,150.,150.,100.,100.,100.)),
            table_full_size=(1.,1.4,.05),table_friction=(scene.friction,.001,.0001),
            has_renderer=False,has_offscreen_renderer=render,use_camera_obs=False,use_object_obs=False,
            initialization_noise=None,control_freq=20,horizon=200,hard_reset=False,seed=scene.seed)
        self.reset()

    def _load_model(self):
        super(Lift,self)._load_model()
        robot=self.robots[0]
        robot.robot_model.set_base_xpos(robot.robot_model.base_xpos_offset['table'](.8))
        arena=TableArena(table_full_size=self.table_full_size,table_friction=self.table_friction,table_offset=(0.,0.,.90))
        arena.set_origin([0,0,0])
        block=ET.SubElement(arena.worldbody,'body',name='distance_block',pos=attr(self.scene.start))
        ET.SubElement(block,'freejoint',name='distance_block_joint')
        size=np.array([.08,.10,.12]);inertia=self.scene.mass_kg*(np.sum(size**2)-size**2)/12
        ET.SubElement(block,'inertial',pos='0 0 0',mass=str(self.scene.mass_kg),diaginertia=attr(inertia))
        ET.SubElement(block,'geom',name='distance_block_geom',type='box',size='.04 .05 .06',mass=str(self.scene.mass_kg),
            friction=f'{self.scene.friction} .001 .0001',rgba=attr(self.scene.color),group='1',solref='.01 1')
        ET.SubElement(arena.worldbody,'camera',name='distance_front',pos='1.0 .1 1.6',xyaxes='0 1 0 -.6 0 .8',fovy='55')
        ET.SubElement(arena.worldbody,'camera',name='semantic_side',pos='-.8 .3 1.5',xyaxes='0 -1 0 .6 0 .8',fovy='55')
        self.model=ManipulationTask(mujoco_arena=arena,mujoco_robots=[robot.robot_model],mujoco_objects=[])
        self.model.root.find('option').set('integrator','implicitfast')
        self.model.root.find('option').set('timestep','.002')

    def _setup_references(self):
        super(Lift,self)._setup_references()
        self.block_body_id=self.sim.model.body_name2id('distance_block')
        self.block_joint_id=self.sim.model.joint_name2id('distance_block_joint')
        self.block_geom_id=self.sim.model.geom_name2id('distance_block_geom')
        self.gripper_geoms={self.sim.model.geom_name2id(n) for n in self.robots[0].gripper['right'].contact_geoms}

    def _setup_observables(self): return super(Lift,self)._setup_observables()

    def _reset_internal(self):
        super(Lift,self)._reset_internal()
        n=self.scene.axis
        r=np.column_stack([np.cross([0,0,1],n),[0,0,1],n])
        block_r=np.column_stack([np.cross(n,[0,0,1]),n,[0,0,1]])
        self.sim.data.set_joint_qpos('distance_block_joint',np.r_[self.scene.start,np.roll(Rotation.from_matrix(block_r).as_quat(),1)])
        self.sim.data.set_joint_qvel('distance_block_joint',np.zeros(6))
        self.robots[0].set_gripper_joint_positions(np.array([0.,0.]),gripper_arm='right')
        self.sim.forward()
        self._solve_ik(self.scene.start-n*.075,r)
        c=self.robots[0].part_controllers['right'];c.update(force=True);c.reset_goal()
        c.initial_joint=self.sim.data.qpos[c.qpos_index].copy()
        self.initial_eef_state=self.observe(images=False)['state'].copy()

    def _solve_ik(self,target,rotation):
        c=self.robots[0].part_controllers['right'];m,d=self.sim.model._model,self.sim.data._data
        site=self.robots[0].eef_site_id['right'];jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
        limits=m.jnt_range[m.dof_jntid[c.qvel_index]]
        for _ in range(400):
            err=np.r_[target-d.site_xpos[site],Rotation.from_matrix(rotation@d.site_xmat[site].reshape(3,3).T).as_rotvec()]
            if np.linalg.norm(err)<1e-5:return
            mujoco.mj_jacSite(m,d,jp,jr,site);jac=np.vstack([jp[:,c.qvel_index],jr[:,c.qvel_index]])
            dq=jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*1e-4,err)
            d.qpos[c.qpos_index]=np.clip(d.qpos[c.qpos_index]+np.clip(dq,-.08,.08),limits[:,0]+.01,limits[:,1]-.01)
            self.sim.forward()
        raise ValueError(f'unreachable initial pose {np.linalg.norm(err)}')

    def observe(self,images=None):
        c=self.robots[0].part_controllers['right'];c.update(force=True)
        qpos=self.robots[0]._ref_gripper_joint_pos_indexes['right']
        out={'state':np.r_[c.ref_pos,Rotation.from_matrix(c.ref_ori_mat).as_rotvec(),np.sum(np.abs(self.sim.data.qpos[qpos]))].astype(np.float32),
             'time_s':float(self.sim.data.time),'instruction':self.scene.instruction}
        if self.render_images and images is not False:
            out['images']={name:self.sim.render(camera_name=name,height=256,width=256)[::-1].copy() for name in ('distance_front','robot0_eye_in_hand')}
        return out

    def truth(self):
        return {'block_position':self.sim.data.body_xpos[self.block_body_id].copy(),
            'gripper_contact':any((c.geom1==self.block_geom_id and c.geom2 in self.gripper_geoms) or (c.geom2==self.block_geom_id and c.geom1 in self.gripper_geoms)
                for c in self.sim.data._data.contact)}

    def step(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(7,) or not np.isfinite(a).all():raise ValueError('expected seven pose/gripper channels')
        normalized=np.r_[np.clip(a[:3]/.025,-1,1),np.clip(a[3:6]/.35,-1,1),np.clip(a[6],-1,1)]
        super().step(normalized)
        return self.observe()

    def _check_success(self):return False

def make_distance_env(scene,render=False):return PandaDistanceEnv(scene,render)
