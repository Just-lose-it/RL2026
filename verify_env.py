"""Verify each perturbation against a real, matched MuJoCo transition."""

from contextlib import closing

import numpy as np

from hopper_env import FIELDS, make_env


def transition(env):
    obs, _ = env.reset(seed=123)
    action = np.array([0.5, -0.4, 0.25], dtype=np.float32)
    step = env.step(action)
    physics = env.unwrapped.data.qpos.copy()
    return obs, step, physics


def main():
    with closing(make_env()) as env:
        assert env.observation_space.shape == (11,)
        assert env.action_space.shape == (3,)
        initial, baseline, baseline_physics = transition(env)

    for family in FIELDS:
        if family == "NONE":
            continue
        with closing(make_env(family, 0)) as env:
            _, zero, zero_physics = transition(env)
            np.testing.assert_array_equal(zero[0], baseline[0])
            np.testing.assert_array_equal(zero_physics, baseline_physics)
            assert zero[1:] == baseline[1:]
        with closing(make_env(family, 0.5)) as env:
            gear = env.unwrapped.model.actuator_gear.copy()
            reset_obs, step, physics = transition(env)
            _, repeated, repeated_physics = transition(env)
            np.testing.assert_array_equal(reset_obs, initial)
            np.testing.assert_array_equal(step[0], repeated[0])
            np.testing.assert_array_equal(physics, repeated_physics)
            np.testing.assert_array_equal(env.unwrapped.model.actuator_gear, gear)
            assert step[1:] == repeated[1:]
            if family == "OBS":
                assert not np.allclose(step[0], baseline[0])
                np.testing.assert_array_equal(physics, baseline_physics)
                assert step[1:] == baseline[1:]
            elif family == "REW":
                assert step[1] != baseline[1]
                assert step[2:] == baseline[2:]
                np.testing.assert_array_equal(step[0], baseline[0])
                np.testing.assert_array_equal(physics, baseline_physics)
            else:
                assert not np.allclose(physics, baseline_physics)
            print(f"{family}: verified, including zero severity and seeded replay")


if __name__ == "__main__":
    main()
