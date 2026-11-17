"""Integration checks for actual tasks, reset reproducibility and sensor isolation."""

import numpy as np
import pytest

from rl_project.ladder_env import LadderEnv


@pytest.mark.parametrize("task,success_qpos,failure_qpos", [
    ("close_microwave", 0.0, -1.5), ("open_drawer", -0.15, 0.0)])
def test_articulated_goals_and_robot_only_input(task, success_qpos, failure_qpos):
    env = LadderEnv(task, split="validation")
    try:
        obs, info = env.reset(seed=17, options={"initial_state_id": 30})
        assert not info["is_success"] and obs.shape == (8,)
        env.native.sim.forward()
        baseline = env._observation()
        for qpos, success in ((success_qpos, True), (failure_qpos, False)):
            env.native.sim.data.set_joint_qpos(env.joint, qpos)
            env.native.sim.forward()
            assert bool(env.control.check_success()) == success
            np.testing.assert_array_equal(env._observation(), baseline)
        traces = []
        for _ in range(2):
            obs, _ = env.reset(seed=17, options={"initial_state_id": 30})
            trace = [obs]
            for action in np.random.default_rng(12).uniform(-1, 1, (10, 7)):
                trace.append(env.step(action)[0])
            traces.append(trace)
        np.testing.assert_array_equal(*traces)
        with pytest.raises(ValueError, match="split"):
            env.reset(options={"initial_state_id": 40})
    finally:
        env.close()
