"""Candidate potential for acquiring the bowl and lifting it before placement."""
import numpy as np
from rl_project.bowl_reward_train import BowlProgressReward

REWARD = 'bowl_grasp_clearance_potential_v2'
WEIGHTS = dict(reach=0.20, grasp=0.25, clearance=0.25, place=0.30)
CLEARANCE_MARGIN = 0.04
CLEARANCE_SCALE = 0.20


def potential_value(reach_distance, goal_distance, height_deficit, grasp_contact):
    """Bounded state potential; lift credit is gated by current two-finger contact."""
    reach = 1.0 - np.tanh(reach_distance / 0.18)
    place = 1.0 - np.tanh(goal_distance / 0.30)
    clearance = 1.0 - np.tanh(max(0.0, height_deficit) / CLEARANCE_SCALE)
    grasp = float(grasp_contact)
    return float(WEIGHTS['reach']*reach + WEIGHTS['grasp']*grasp
                 + WEIGHTS['clearance']*grasp*clearance + WEIGHTS['place']*place - 1.0)


class GraspClearanceReward(BowlProgressReward):
    """Keep original termination, timeout bootstrapping and robot/RGB observations."""
    def potential(self, info):
        native = self.env.native
        data = native.sim.data
        bowl = data.body_xpos[self.bowl]
        target = data.get_site_xpos('wooden_cabinet_1_top_region')
        eef = data.site_xpos[native.robots[0].eef_site_id]
        contact = bool(native._check_grasp(native.robots[0].gripper,
                                          native.objects_dict['akita_black_bowl_1']))
        return potential_value(float(np.linalg.norm(eef-bowl)), info['goal_gap'],
                               float(target[2]+CLEARANCE_MARGIN-bowl[2]), contact)
