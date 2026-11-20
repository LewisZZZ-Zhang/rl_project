"""Task-specific edge-grasp pose potential, paired with grasp-clearance v2."""
import numpy as np

from rl_project.grasp_clearance_reward import (
    GraspClearanceReward, WEIGHTS, CLEARANCE_MARGIN, CLEARANCE_SCALE,
)

REWARD = 'bowl_edge_grasp_pose_potential_v3'
# World-frame offset from the bowl body origin, not its center of mass.
# Frozen from training-state engineering probes, without validation tuning.
GRASP_OFFSET = np.array([.04, 0., .015])
# Fixed downward gripper orientation. The two finger identities are
# interchangeable, hence the equivalent pi rotation about the gripper z axis.
TARGET_ORIENTATIONS = (np.diag([1., -1., -1.]), np.diag([-1., 1., -1.]))


def orientation_alignment(rotation):
    """Cosine half-angle squared to the nearest equivalent downward grasp pose."""
    cosines = [np.clip((np.trace(target @ rotation.T)-1.)/2., -1., 1.)
               for target in TARGET_ORIENTATIONS]
    return float((1.+max(cosines))/2.)


def potential_value(pose_distance, alignment, goal_distance, height_deficit, grasp_contact):
    pose = (1.-np.tanh(pose_distance/.18))*alignment
    place = 1.-np.tanh(goal_distance/.30)
    clearance = 1.-np.tanh(max(0.,height_deficit)/CLEARANCE_SCALE)
    grasp = float(grasp_contact)
    return float(WEIGHTS['reach']*pose + WEIGHTS['grasp']*grasp
                 + WEIGHTS['clearance']*grasp*clearance + WEIGHTS['place']*place - 1.)


class GraspPoseReward(GraspClearanceReward):
    """Change only the reach component; inherit terminal and timeout semantics."""
    def potential(self, info):
        native=self.env.native;data=native.sim.data;robot=native.robots[0]
        bowl=data.body_xpos[self.bowl]
        target=data.get_site_xpos('wooden_cabinet_1_top_region')
        eef=data.site_xpos[robot.eef_site_id]
        rotation=data.site_xmat[robot.eef_site_id].reshape(3,3)
        contact=bool(native._check_grasp(robot.gripper,native.objects_dict['akita_black_bowl_1']))
        return potential_value(float(np.linalg.norm(eef-(bowl+GRASP_OFFSET))),
            orientation_alignment(rotation),info['goal_gap'],
            float(target[2]+CLEARANCE_MARGIN-bowl[2]),contact)
