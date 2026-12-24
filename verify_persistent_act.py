"""Check the training offsets and the matched evaluation schedules in MuJoCo."""

from contextlib import closing

import numpy as np

from evaluate_persistent_act import EVAL_SEEDS, FIRST, FOLLOWUP, GAP, ScheduledPush, schedule
from hopper_env import make_env
from ppo_transfer import HOLD_CHANCE, HOLD_LENGTH, PersistentActionHopper


def verify_offsets():
    action = np.array([0.2, -0.1, 0.3], dtype=np.float32)
    sigma = 0.16
    blocks = 0
    with closing(PersistentActionHopper(sigma)) as train, closing(make_env()) as clean:
        for seed in [*range(30), 0]:
            train.reset(seed=seed)
            clean.reset(seed=seed)
            draws = np.random.default_rng([seed, 1]).normal(0, sigma, 50)
            clock = np.random.default_rng([seed, 2])
            start = 0
            while start < len(draws):
                held = clock.random() < HOLD_CHANCE
                blocks += int(held)
                stop = min(len(draws), start + (HOLD_LENGTH if held else 1))
                for _ in range(start, stop):
                    actual = train.step(action)
                    expected = clean.step(action + float(draws[start]))
                    np.testing.assert_array_equal(actual[0], expected[0])
                    assert actual[1:4] == expected[1:4]
                    if actual[2] or actual[3]:
                        break
                if actual[2] or actual[3]:
                    break
                start = stop
    assert blocks > 0
    print("Matched manual action offsets, including held blocks and resets")


def verify_schedule():
    assert FOLLOWUP < GAP[0]
    for seed in EVAL_SEEDS:
        events = schedule(seed)
        assert FIRST[0] <= events[0] <= FIRST[1]
        assert all(GAP[0] <= b-a <= GAP[1] for a, b in zip(events, events[1:]))
        assert schedule(seed, "RANDOM_FIRST") == tuple(range(events[0], 1001, 100))
        gaps_only = schedule(seed, "RANDOM_GAPS")
        assert gaps_only[0] == 50
        for a, b in zip(gaps_only, events):
            assert a - b == 50 - events[0]
    assert len({schedule(s)[:2] for s in EVAL_SEEDS}) > 1
    with closing(ScheduledPush()) as scheduled, closing(make_env()) as clean:
        # Move the first event forward for this physics check so a zero-action
        # policy cannot fall before the test impulse.
        for _ in range(2):
            scheduled.reset(seed=63000)
            assert scheduled.events == schedule(63000) and not scheduled.applied
            scheduled.events = (3, 7)
            clean.reset(seed=63000)
            action = np.zeros(3)
            for i in range(1, 8):
                a = scheduled.step(action)[0]
                b = clean.step(action)[0]
                if i < 3:
                    np.testing.assert_array_equal(a, b)
                if i == 3:
                    assert not np.allclose(a, b)
                assert not scheduled.unwrapped.data.xfrc_applied.any()
            assert scheduled.applied == [3, 7]
    print("Verified event timing, one-step forces and reset")


if __name__ == "__main__":
    verify_offsets()
    verify_schedule()
