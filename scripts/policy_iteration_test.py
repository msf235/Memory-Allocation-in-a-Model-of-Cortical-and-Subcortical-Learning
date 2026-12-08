from collections import defaultdict

import ipdb
import numpy as np
from matplotlib import pyplot as plt

from decomp_rl.environment import discrete_navigation as dn
from decomp_rl.policy import base
from decomp_rl.policy_evaluation import dynamic_programming as dp
from decomp_rl.policy_update import discrete_greedy as dg
from decomp_rl.util import spaces as spaces_util

np.set_printoptions(precision=1, linewidth=120)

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

tp = env.transition_probabilities
tr = env.transition_rewards

Vnext = dp.dp_policy_evaluation_sweep(V, policy, tp, tr)

Vnextr = np.flipud(np.array(list(Vnext.values())).reshape((11, 11)))
print(Vnextr[-5:, -5:])
Vnext = dp.dp_policy_evaluation_sweep(Vnext, policy, tp, tr)
Vnextr = np.flipud(np.array(list(Vnext.values())).reshape((11, 11)))
print(Vnextr[-5:, -5:])
# ipdb.set_trace()
for _ in range(20):

    Vnext = dp.dp_policy_evaluation_sweep(Vnext, policy, tp, tr)

    Vnextr = np.flipud(np.array(list(Vnext.values())).reshape((11, 11)))
    print()
    print(Vnextr[-5:, -5:])
Vnextr = np.flipud(np.array(list(Vnext.values())).reshape((11, 11)))
# plt.imshow(Vnextr)
# plt.show()
# breakpoint()
policy_new = dg.get_greedy_policy(Vnext, tp, tr)
breakpoint()
