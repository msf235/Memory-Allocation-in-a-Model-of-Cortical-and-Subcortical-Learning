import dataclasses
from collections import defaultdict

import ipdb
import numpy as np
from matplotlib import pyplot as plt
from stable_baselines3.common import policies

from decomp_rl.environment import discrete_navigation as dn
from decomp_rl.policy import base
from decomp_rl.policy_evaluation import sarsa
from decomp_rl.policy_update import discrete_greedy as dg
from decomp_rl.util import policy_sampler, rollout
from decomp_rl.util import spaces as spaces_util

np.set_printoptions(precision=1, linewidth=120)


""" ``policy'' ~ distribution over actions (conditioned on state)
``policy_sampler'' ~ Takes in state and outputs action (sampled from a distribution)
"""

Position = spaces_util.Position
env = dn.Discrete2DEnv(
    11,
    11,
    [],
    (0, 0),
    goal_regions=None,
    # render_mode="human"
    render_mode=None,
)
policy = base.get_uniform_tabular_policy(env.observation_space, env.action_space_map)
# policy_s = policy_sampler.DiscretePolicySampler(policy)


@dataclasses.dataclass(frozen=False)
class OneStepAfterGoal:
    """Instantiates a function that returns true on the step _after_ the goal has been
    reached. Adding this ``extra'' step is helpful for forming SARSATrajectory.
    """

    done: bool = False

    def __call__(self, trajectory) -> bool:
        if self.done and trajectory.terminal:
            return False
        self.done = trajectory.terminal
        return True


# def not_done_check(trajectory):
#     return not trajectory.terminal

not_done_check = OneStepAfterGoal()

trajs = [rollout.generate_trajectory(policy, env, not_done_check) for _ in range(20)]

sarsa_transs = [rollout.flatten_trajectory_sarsa(traj) for traj in trajs]
sarsa_trans_valss = [[s.values() for s in sarsa_trans] for sarsa_trans in sarsa_transs]

# Accessing a non-existing second-level key (i.e. Q[s][a]) creates zero value.
# Akin to zeros initialization.
Q = defaultdict(lambda: defaultdict(float))

tp = env.transition_probabilities
tr = env.transition_rewards

for _ in range(25):
    for sarsa_trans_vals in sarsa_trans_valss:
        Q = sarsa.offline_sarsa(Q, sarsa_trans_vals)


# Qr = np.flipud(np.array(list(Q.values())).reshape((11, 11)))
# plt.imshow(Vnextr)
# plt.show()
# breakpoint()
policy_new = dg.get_greedy_policy_from_Q(Q)
