import copy
import random
from collections import defaultdict

import numpy as np
from matplotlib import pyplot as plt

import irr_task.util as util
from decomp_rl.data import types
from decomp_rl.environment import discrete_navigation as dn
from decomp_rl.policy import base
from decomp_rl.policy_evaluation import sarsa, temporal_difference
from decomp_rl.policy_update import discrete_greedy as dg
from decomp_rl.policy_update import follow_trajs
from decomp_rl.util import policy
from decomp_rl.util import policy_complexity_metric as pcm
from decomp_rl.util import rollout
from decomp_rl.util import spaces as spaces_util

Region = spaces_util.Region
Position = spaces_util.Position

max_steps = util.MaxSteps(9)
goal = util.OneStepAfterGoal()
goal_past = util.KStepsAfterGoal(1)

env = dn.Discrete2DEnv(
    9,
    1,
    [],
    (0, 0),
    goal_regions=[spaces_util.Region(7, 0, 7, 0)],
    render_mode=None,
    # render_mode="human",
)
env.reset()

tp = env.transition_probabilities
tr = env.transition_rewards
uniform_policy = base.get_uniform_tabular_policy(
    env.observation_space, env.action_space_map
)
actions = set(env.action_space)

env.reset()

# demon_random_trajs = util.make_random_trajs(env_blank, max_steps, 2)
# demon_random_trans_list = [
#     rollout.flatten_trajectory_with_rew(traj) for traj in demon_random_trajs
# ]
# rand_demon_trans = concat_trans(demon_random_trans_list)


## (4) Learn from self-exploration and random demonstration
##
## Phases 1 and 2


def stop(traj):
    val = goal(traj) and max_steps(traj)
    if not val:
        goal.reset()
    return val


n_runs = 20
mem_usage_rs = []
mem_usage_rs_sum = []
mem_usage_q_sarsa = []
mem_usage_q_sarsa_sum = []
for k0 in range(n_runs):
    # for k0 in [4]:
    # for k0 in [1]:
    rng = random.Random(k0)

    init_traj = types.TrajectoryWithRew(
        obs=[Position(0, 0), Position(1, 0), Position(2, 0)],
        acts=["right", "right"],
        rews=[0.0, 0.0],
        terminal=False,
        infos=None,
    )
    self_explore_trajs = [init_traj]
    init_trans = rollout.flatten_trajectory_with_rew(init_traj)
    prob_estimator = util.TabularImitationPolicy(init_trans, env)

    # trajectory random search
    traj_library = types.TopK(1)
    traj_library.add(init_traj, 0.0)
    trajs = traj_library.get_items()
    mem_usage_rs_run = [(len(init_traj) - 1) * 3]

    for k1 in range(1000):
        trajs = traj_library.get_items()
        rew_traj_policy = copy.deepcopy(uniform_policy)
        util.update_policy_traj(rew_traj_policy, trajs)
        new_traj = rollout.generate_trajectory(rew_traj_policy, env, stop, rng)
        # goal.reset()
        rews = new_traj.rews[:-1]
        tot_rew = sum(rews) / len(rews)
        mem = 0
        for traj in trajs:
            mem += (len(traj) - 1) * 3
        mem += (len(new_traj) - 1) * 3
        mem_usage_rs_run.append(mem)
        if tot_rew > 0.14285:
            break
        if tot_rew > 0:
            traj_library.add(new_traj, tot_rew)
            # breakpoint()

    mem_usage_rs.append(mem_usage_rs_run)
    mem_usage_rs_sum.append(sum(mem_usage_rs_run))

    # trajectory Q-sarsa
    rng = random.Random(k0)
    traj_library = types.TopK(1)
    traj_library.add(init_traj, 0.0)
    trajs = traj_library.get_items()
    Q = defaultdict(lambda: defaultdict(float))
    mem_usage_q_sarsa_run = [(len(init_traj) - 1) * 3]

    rew_traj_policy = copy.deepcopy(uniform_policy)
    util.update_policy_traj(rew_traj_policy, trajs)
    for k1 in range(1000):
        trajs = traj_library.get_items()
        new_traj = rollout.generate_trajectory(rew_traj_policy, env, stop, rng)
        rews = new_traj.rews[:-1]
        tot_rew = sum(rews) / len(rews)
        mem = 0
        for traj in trajs:
            mem += (len(traj) - 1) * 3
        mem += (len(new_traj) - 1) * 3
        mem += util.num_nonzero_in_q(Q)
        mem_usage_q_sarsa_run.append(mem)
        if tot_rew > 0.14285:
            break
        if tot_rew > 0:
            new_trans = rollout.flatten_trajectory_sarsa(new_traj)
            vals = [tran.values() for tran in new_trans]
            Q = sarsa.offline_sarsa_lambd(Q, vals, lambd=0.6)
            rew_traj_policy = dg.update_greedy_policy_from_Q(
                rew_traj_policy, Q, env.action_space_map, epsilon=0.01
            )
            # util.update_policy_traj(rew_traj_policy, trajs)
            traj_library.add(new_traj, tot_rew)
            # print(new_traj)

    mem_usage_q_sarsa.append(mem_usage_q_sarsa_run)
    mem_usage_q_sarsa_sum.append(sum(mem_usage_q_sarsa_run))

print(mem_usage_rs_sum)
print(mem_usage_q_sarsa_sum)
breakpoint()


for tran in init_trans:
    state = (tran["obs"], tran["next_obs"])
    # acts = trans["acts"]
    out = prob_estimator(state)
    uniform_policy[state[0]] = out
ret = rollout.generate_trajectory(uniform_policy, env, stop)
trans = rollout.flatten_trajectory_with_rew(ret)
prob_estimator.extend(trans)
# for tran in trans:
#     state = (tran["obs"], tran["next_obs"])
#     # acts = trans["acts"]
#     out = prob_estimator(state)
#     uniform_policy[state[0]] = out
# breakpoint()
# states.append(state)
