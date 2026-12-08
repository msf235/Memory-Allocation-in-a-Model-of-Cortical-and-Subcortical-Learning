from collections import defaultdict

import ipdb
import numpy as np
from gymnasium import spaces

from decomp_rl.environment import discrete_navigation as dn
from decomp_rl.policy import base
from decomp_rl.policy_evaluation import dynamic_programming as dp
from decomp_rl.policy_update import discrete_greedy as dg
from decomp_rl.util import spaces as spaces_util

Position = spaces_util.Position
env = dn.Discrete2DEnv(11, 11, [], (0, 0), goal_regions=None, render_mode="human")
policy = base.get_uniform_tabular_policy(env.observation_space, env.action_space_map)
observation_space = env.observation_space
shape = tuple(observation_space.nvec)
num_states = np.prod(shape)
num_actions = env.action_space.n
# V = np.zeros(num_states, dtype=np.float64)
# Accessing a non-existing key creates zero value.
# Akin to zeros initialization.
V = defaultdict(int)

Vnext = dp.policy_evaluation_sweep(V, policy, env)
Vnextr = np.flipud(np.array(list(Vnext.values())).reshape((11, 11))[-5:, -5:])
print(Vnextr)
Vnext = dp.policy_evaluation_sweep(Vnext, policy, env)
Vnextr = np.flipud(np.array(list(Vnext.values())).reshape((11, 11))[-5:, -5:])
print(Vnextr)
# ipdb.set_trace()
for _ in range(20):
    Vnext = dp.policy_evaluation_sweep(Vnext, policy, env)
    Vnextr = np.flipud(np.array(list(Vnext.values())).reshape((11, 11))[-5:, -5:])
    print(Vnextr)
breakpoint()
policy_new = dg.get_greedy_policy(
    Vnext, env.transition_probabilities, env.transition_rewards
)
breakpoint()
