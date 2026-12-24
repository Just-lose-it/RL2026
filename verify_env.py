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


def foot_contact_friction(env):
    env.reset(seed=123)
    base = env.unwrapped
    qpos = base.data.qpos.copy()
    qpos[1] -= 0.05
    base.set_state(qpos, base.data.qvel.copy())
    ids = {base.model.geom(name).id for name in ("floor", "foot_geom")}
    return next(contact.friction[0] for contact in base.data.contact
                if set(contact.geom) == ids)


def verify_physical_shifts():
    with closing(make_env()) as clean, closing(make_env("DAMP", 1.0)) as damped:
        base = clean.unwrapped.model.dof_damping
        assert np.count_nonzero(base) == 3
        np.testing.assert_array_equal(damped.unwrapped.model.dof_damping, 2 * base)
        np.testing.assert_array_equal(damped.unwrapped.model.actuator_gear,
                                      clean.unwrapped.model.actuator_gear)
        for env in (clean, damped):
            env.reset(seed=123)
        np.testing.assert_allclose(damped.unwrapped.data.qfrc_passive,
                                   2 * clean.unwrapped.data.qfrc_passive)
    print("DAMP: passive joint force doubles with unchanged motor gear")
    with closing(make_env()) as clean, closing(make_env("FRIC", 0.5)) as slippery:
        np.testing.assert_allclose(foot_contact_friction(slippery),
                                   0.5 * foot_contact_friction(clean))
    with closing(make_env()) as clean, closing(make_env("PUSH", 4.0)) as pushed:
        for env in (clean, pushed):
            env.reset(seed=123)
        action = np.zeros(3)
        for _ in range(49):
            np.testing.assert_array_equal(clean.step(action)[0], pushed.step(action)[0])
        assert not np.allclose(clean.step(action)[0], pushed.step(action)[0])
        assert not pushed.unwrapped.data.xfrc_applied.any()
        clean.reset(seed=123)
        pushed.reset(seed=123)
        np.testing.assert_array_equal(clean.step(action)[0], pushed.step(action)[0])
    print("FRIC: foot contact friction scales as intended")
    print("PUSH: onset at step 50, force clears, reset restarts schedule")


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
            elif family in ("FRIC", "PUSH"):
                # Contact and scheduled pushes need dedicated checks below.
                pass
            else:
                assert not np.allclose(physics, baseline_physics)
            print(f"{family}: verified, including zero severity and seeded replay")
    verify_physical_shifts()


if __name__ == "__main__":
    main()
