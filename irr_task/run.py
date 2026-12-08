"""Script implementation of IRR task, testing using and adjusting an imitation value function,
versus building a new value function from sampled trajectories."""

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

Position = spaces_util.Position
np.set_printoptions(precision=1, linewidth=120)

## (1) setup
task_scores = util.TaskScores()

prob_estimator = util.prob_estimator
env_blank = util.env_blank
expert1_trans = util.expert1_trans
env1 = util.env1
uniform_policy = util.uniform_policy
expert_traj1 = util.expert_traj1

state_probs = util.compute_stationary(
    env_blank.transition_probabilities, uniform_policy
)
all_actions = list(env_blank.action_space)
res = pcm.mi_exact_mc(uniform_policy, all_actions, state_probs)
breakpoint()

states = list(env_blank.observation_space)
# pcm.mi_exact_mc(uniform_policy, states)
breakpoint()


## (6) Learn from expert trajectories.
##
## Phases 3-4 (combined)
# TODO: draw trans from trajectories according to reward
# sampler = util.RewardWeightedTrajSampler()

# Which trajectories to add:
# expert trajectories Td (check rewards)
# exploration trajectories Te (some of these come from before?)
# Need to strip nonzero rewards from Td, since these rewards are based
# on broader goal regions. I should probably do this early on so
# rewards are fixed in make_expert_traj. Should wrap env to zero out
# rewards.

# trajs = util.self_explore_trajs[:5]
# rews = [sum(traj.rews) / len(traj) for traj in trajs]
# sampler.add_trajs(trajs, rews)
# trajs_sampled = sampler.sample(3)

# New score system adds this (phase 3) with the next (phase 4). I should
# combine these methods so that the agent is simultaneously following
# demonstrations while also learning to get true environment reward.
# Perhaps I could just create an environment that returns reward for both,
# and then track the actual reward based on termination. I could also
# add this info to the info dictionary returned.

# attempt_traj = util.attempt_imitation(prob_estimator, expert1_trans, env1)
# print(attempt_traj.obs)
# n_steps = []
# for attempt_num in range(200):
#     attempt_traj = util.attempt_imitation(prob_estimator, expert1_trans, env1)
#     n_steps.append(env1.n_steps)
#     if attempt_traj.terminal:
#         break
# env1.reset()
#
# print(attempt_traj.obs)
# task_scores.phase_3_n_steps = sum(n_steps)

# This environment returns reward based on following expert_traj1. This is
# a reward shaping approach. Other possibilities are off-policy RL approaches
# and a combination of the two (like doubly robust).
goal_pos = Position(9, 3)
Region1 = spaces_util.Region(9, 3, 9, 3)
env1_refined = dn.Discrete2DEnv(
    11, 11, [], (0, 0), goal_regions=[Region1], render_mode=None
)
# Compute value function based on these rewards. Assuming we can't
# use dynamic programming, we will need to actually experience the
# environment.
# TODO: action inference?
# V_imit = util.dp_policy_eval(uniform_policy, tp, tr)
V_imit = defaultdict(float)
max_step = util.MaxSteps(40)
goal = util.OneStepAfterGoal()
sample_until = lambda traj: max_step(traj) and goal(traj)
traj_library = types.TopK(10)
for traj in expert_traj1:
    traj_library.add(traj, 0.0)

for k in range(100):
    print(k)
    trajs = traj_library.get_items()
    env1_im = util.ImitationWrapper(
        env1_refined, trajs, reward_factor=0.5, reward_bias=0.1
    )
    env1_im.reset()
    tp = env1_im.transition_probabilities
    tr = env1_im.transition_rewards
    # Now make a policy that reflects the expert and experienced trajectories
    # and uniform random in places away from these trajectories.
    rew_traj_policy = copy.deepcopy(util.uniform_policy)
    # TODO: check about if duplicate transitions over multiple trajectories
    # has an additory effect.
    util.update_policy_from_rew_trajs(
        rew_traj_policy, trajs, rew_factor=0.2, rew_bias=0.5
    )
    # Now generate a trajectory according to this policy, add this trajectory
    # to the trajectory library, and update value function based on this
    # trajectory with temporal difference learning.
    episode_traj_im_rew = rollout.generate_trajectory(
        rew_traj_policy, env1_im, sample_until
    )
    true_rew = np.zeros(len(episode_traj_im_rew))
    true_rew[-2] = float(episode_traj_im_rew.terminal)
    # Create trajectory with actual rewards
    episode_traj = types.TrajectoryWithRew(
        obs=episode_traj_im_rew.obs,
        acts=episode_traj_im_rew.acts,
        infos=None,
        terminal=episode_traj_im_rew.terminal,
        rews=true_rew,
    )
    # episode_traj = types.
    # However, I need to modify the trajectory to reflect the true reward
    rews = episode_traj.rews
    traj_library.add(episode_traj, sum(rews) / len(rews))
    episode_trans = rollout.flatten_trajectory_with_rew(episode_traj_im_rew)
    episode_vals = util.get_episode_vals2(episode_trans)
    V_imit = temporal_difference.offline_td(V_imit, episode_vals)
    V_mat = util.make_value_mat(V_imit)
    print(sum(rews))


# ===============================
#
#
#

## 7.1B Evaluation by using fine-tuning of original model. The original
## model (prob_estimator) has access to all of its previous experience.
## It should now simultaneously continue to learn imitation while also
## factoring in reward, ultimately choosing actions based on reward.

# There is only an advantage to the fine-tuning approach in parameterized
# models, where it takes time to learn maps from states to actions. In
# tabular approaches it is fast.

# I could consider making the environment non-deterministic. This would
# open the door to thinking about how many expert trajectories to
# transfer, and how to do so.


## 8) Imitation learning on the second expert trajectory
# Here I use the same prob_estimator as before and augment it. I may
# need a way to select out the ``task 2'' trajectories, since below when
# sampling from demonstrations I will also be sampling from task 1.
attempt_traj = util.attempt_imitation(prob_estimator, expert2_trans, env2)
print(attempt_traj.obs)
n_steps = []
for attempt_num in range(100):
    attempt_traj = util.attempt_imitation(prob_estimator, expert2_trans, env2)
    n_steps.append(env2.n_steps)
    if attempt_traj.terminal:
        break

print(attempt_traj.obs)
task_scores.phase_5_n_steps = sum(n_steps)


## 9) Fine-tune to second environment reward.
goal_pos_2 = Position(3, 9)
Region2 = spaces_util.Region(3, 9, 3, 9)
env2_refined = dn.Discrete2DEnv(
    11, 11, [], (0, 0), goal_regions=[Region2], render_mode=None
)
expert_traj2 = util.make_expert_traj(env2_refined, n_trajs=10)
expert2_trans_list = [
    rollout.flatten_trajectory_with_rew(traj) for traj in expert_traj2
]
expert2_trans = util.concat_trans(expert2_trans_list)

expert_traj2_policy = follow_trajs.update_policy_from_trajs(
    uniform_policy, expert_traj2, env1, epsilon=0.1
)
## 9.1A Evaluation of the policy
max_step = util.MaxSteps(40)
goal = util.OneStepAfterGoal()
sample_until = lambda traj: max_step(traj) and goal(traj)
Q2 = defaultdict(lambda: defaultdict(float))
tot_rew = 0
for k in range(200):
    traj = rollout.generate_trajectory(expert_traj2_policy, env2_refined, sample_until)
    episode = rollout.flatten_trajectory_sarsa(traj)
    sarsa_episode_vals = [s.values() for s in episode]
    tot_rew += sum(traj.rews)

    Q2 = sarsa.offline_sarsa(Q2, sarsa_episode_vals)


## 9.2A Update policy based on environmental reward
new_policy2 = dg.update_greedy_policy_from_Q(uniform_policy, Q2)
# Optional: continue to do policy iteration

## 9.3A Final evaluation of policy for scoring
traj = rollout.generate_trajectory(new_policy2, env2_refined, sample_until)
task_scores.phase_6_rew_per_step = sum(traj.rews) / env1_refined.n_steps


## 10) Back to testing on first task. I suppose here I could just use prob_estimator,
## though in general this would not snap me back to best performance. Here I just pick
## up the policy I learned for this first task. Without additional constraints it's
## a bit easy.
sampler = policy.DiscretePolicySampler(new_policy)
state, _ = env1_refined.reset()
states = [state]
dones = []
rews = []
terminate = False
n_steps = []
for _ in range(20):  # Prob need a loop over episodes in general.
    act = sampler(state)
    state, reward, done, _, info = env1_refined.step(act)
    states.append(state)
    rews.append(reward)
    dones.append(done)
    if terminate:
        break
    n_steps.append(env1_refined.n_steps)
    if done:  # go one more
        terminate = True

task_scores.phase_7_rew_per_step = sum(rews) / env1_refined.n_steps

breakpoint()

### Ways to make the task harder
### 1. Make the state space continuous.
### 2. Make the environment non-deterministic.
### 3. Make the demonstrator environment/dynamics different
###     from the agent.
### 4. Only partially observed demonstrations
### 5. Perhaps only randomness in initial condition (esp. in continuous case)
### 6. Constraints on model.
###
