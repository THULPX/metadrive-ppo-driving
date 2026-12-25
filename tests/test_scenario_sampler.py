import unittest

import gymnasium as gym

from run import ScenarioSampler


class ScenarioEnv(gym.Env):
    def reset(self, *, seed=None, options=None):
        return seed, {}


class ScenarioSamplerTest(unittest.TestCase):
    def test_training_seed_selects_sequence_inside_split(self):
        env = ScenarioSampler(ScenarioEnv(), 100, 12)
        first, _ = env.reset(seed=0)
        rest = [env.reset()[0] for _ in range(15)]
        repeat, _ = env.reset(seed=0)
        self.assertEqual([first, *rest], [repeat, *(env.reset()[0] for _ in range(15))])
        self.assertTrue(all(100 <= seed < 112 for seed in [first, *rest]))

    def test_reference_keeps_its_single_scenario(self):
        env = ScenarioSampler(ScenarioEnv(), 5, 1)
        self.assertEqual(env.reset(seed=0)[0], 5)
