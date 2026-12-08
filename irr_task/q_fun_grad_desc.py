"""Script implementation of IRR task with imperfect demonstrations and parameterized value/q functions."""

from collections import defaultdict

import haiku as hk
import ipdb
import jax
import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt

import irr_task.util as util
from decomp_rl import agent
from decomp_rl.environment import discrete_navigation as dn
from decomp_rl.policy import base
from decomp_rl.policy_evaluation import sarsa
from decomp_rl.policy_update import discrete_greedy as dg
from decomp_rl.policy_update import follow_trajs
from decomp_rl.util import policy_sampler, rollout
from decomp_rl.util import spaces as spaces_util

np.set_printoptions(precision=1, linewidth=120)

## (1) setup

Position = spaces_util.Position

breakpoint = ipdb.set_trace

on_goal = util.on_goal

task_scores = util.TaskScores()

blank_env = dn.Discrete2DEnv(11, 11, [], (0, 0), goal_regions=[], render_mode=None)
actions = set(blank_env.action_space)
A_onehot = np.eye(len(actions))
action_map = {}
for k, act in enumerate(actions):
    action_map[act] = A_onehot[k]


def feature_map(state: Position, grid_height, grid_width):
    horiz = jnp.zeros(grid_height)
    vert = jnp.zeros(grid_width)
    horiz = horiz.at[state.y].set(1.0)
    vert = vert.at[state.x].set(1.0)
    state_np = jnp.array(state)
    ret_data = jnp.concatenate([state_np, horiz, vert])
    return ret_data


## (2) Create self-exploration trajectories and transitions

max_steps = util.MaxSteps(40)
env_random = dn.Discrete2DEnv(11, 11, [], (0, 0), goal_regions=[], render_mode=None)
self_explore_trajs = util.make_random_trajs(env_random, max_steps, 20)
self_explore_trans_list = [
    rollout.flatten_trajectory_with_rew(traj) for traj in self_explore_trajs
]
self_explore_trans = util.concat_trans(self_explore_trans_list)

uniform_policy = base.get_uniform_tabular_policy(
    env_random.observation_space, env_random.action_space_map
)


## (3) Create demonstration random trajectories and transitions TODO: delete actions

demon_random_trajs = util.make_random_trajs(env_random, max_steps, 2)
demon_random_trans_list = [
    rollout.flatten_trajectory_with_rew(traj) for traj in demon_random_trajs
]
rand_demon_trans = util.concat_trans(demon_random_trans_list)


## (4) Learn from self-exploration and random demonstration TODO: delete actions
##
## Phases 1 and 2

prob_estimator = util.TabularImitationPolicy(self_explore_trans, env_random)
util.attempt_imitation(prob_estimator, rand_demon_trans, env_random)


## (5) Get expert trajectories with policy iteration. These use a larger goal region
## that will strictly contain the goal region of the later part of the task. This
## ensures that the expert trajectories do not reach the true goal

Region1 = spaces_util.Region(7, 1, 10, 5)
env1 = dn.Discrete2DEnv(11, 11, [], (0, 0), goal_regions=[Region1], render_mode=None)
expert_traj1 = util.make_expert_traj(env1, n_trajs=10, sample_until=on_goal)
expert1_trans_list = [
    rollout.flatten_trajectory_with_rew(traj) for traj in expert_traj1
]
expert1_trans = util.concat_trans(expert1_trans_list)


Region2 = spaces_util.Region(1, 7, 5, 10)
env2 = dn.Discrete2DEnv(11, 11, [], (0, 0), goal_regions=[Region2], render_mode=None)
expert_traj2 = util.make_expert_traj(env2, n_trajs=10)
expert2_trans_list = [
    rollout.flatten_trajectory_with_rew(traj) for traj in expert_traj2
]
expert2_trans = util.concat_trans(expert2_trans_list)

expert_traj2_policy = follow_trajs.update_policy_from_trajs(
    uniform_policy, expert_traj2, env1, epsilon=0.1
)


## (6) Learn world model from expert trajectories, attempting to imitate. Builds on
## previous learning from self-exploration and imitating random demonstrator.
## Here I will form a somewhat clever policy from these previous experiences.
##
## Phase 3
attempt_traj = util.attempt_imitation(prob_estimator, expert1_trans, env1)
print(attempt_traj.obs)
n_steps = []
for attempt_num in range(100):
    attempt_traj = util.attempt_imitation(prob_estimator, expert1_trans, env1)
    n_steps.append(env1.n_steps)
    if attempt_traj.terminal:
        break

print(attempt_traj.obs)
task_scores.phase_3_n_steps = sum(n_steps)


## (7) Fine-tune to environment reward. We will use our parameterized Q-function.
## Perhaps gradient-descent SARSA. To start, we will use our policies derived from imitation
## (expert_traj1_policy). This uses demonstrator data, but layers exploration
## on top of it, in the case where the demonstrator does not reach the goal.

goal_pos = Position(9, 3)
Region1 = spaces_util.Region(9, 3, 9, 3)
env1_refined = dn.Discrete2DEnv(
    11, 11, [], (0, 0), goal_regions=[Region1], render_mode=None
)
expert_traj1_policy = follow_trajs.update_policy_from_trajs(
    uniform_policy, expert_traj1, env1_refined, epsilon=0.1
)

## 7.1A Evaluation of this policy. It's open how many rounds of evaluation
## should be done before a policy update.
max_step = util.MaxSteps(40)
goal = util.OneStepAfterGoal()
sample_until = lambda traj: max_step(traj) and goal(traj)


def v_fn_template(s):
    s = feature_map(s, 11, 11)
    model = agent.v_functions.LinearVApproximator()
    return model(s)


Vfun = agent.base.FunctionModel(v_transformed.apply, params)


def q_fn_template(s, a):
    s = feature_map(s, 11, 11)
    a = action_map[a]
    model = q_functions.LinearQApproximator()
    return model(s, a)


q_transformed = hk.transform(q_fn_template)
# breakpoint()
rng = jax.random.PRNGKey(0)
dummy_s = Position(0, 0)
dummy_a = "stay"
params = q_transformed.init(rng, dummy_s, dummy_a)
Qfun = q_functions.QFunction(q_transformed.apply, params)
w = params["linear_q_approximator/~/linear"]["w"]
p = Position(0, 0)
act = "right"
pv = feature_map(p, 11, 11)
av = action_map[act]
x = np.concatenate([pv, av])
Vs = np.zeros((10, x.shape[0]))
# X = []
for k in range(7):
    p = Position(k, 0)
    act = "right"
    pv = feature_map(p, 11, 11)
    av = action_map[act]
    featk = np.concatenate([pv, av])
    # X.append(x)
    Vs[k] = featk
p = Position(7, 0)
act = "up"
pv = feature_map(p, 11, 11)
av = action_map[act]
feat = np.concatenate([pv, av])
# X.append(x)
Vs[7] = feat
rhs = np.ones(Vs.shape[0])
out = np.linalg.lstsq(Vs, rhs)

breakpoint()

v1 = np.zeros(w.shape[0] + 4)
v1[2] = 1
v1[12] = 1

wopt = jnp.zeros(w.shape[0])
w[0, :2] = 0
breakpoint()

# Q = defaultdict(lambda: defaultdict(float))
tot_rew = 0
for k in range(200):
    traj = rollout.generate_trajectory(expert_traj1_policy, env1_refined, sample_until)
    episode = rollout.flatten_trajectory_sarsa(traj)
    sarsa_episode_vals = [s.values() for s in episode]
    tot_rew += sum(traj.rews)

    Qfun = sarsa.offline_sarsa_gradient_descent(Qfun, sarsa_episode_vals)
    print(k, Qfun.params)


## 7.2A Update policy based on environmental reward
new_policy = dg.update_greedy_policy_from_Qfun(
    uniform_policy, Qfun, blank_env.action_space_map
)

# Optional: continue to do policy iteration

## 7.3A Final evaluation of policy for scoring
traj = rollout.generate_trajectory(new_policy, env1_refined, sample_until)
task_scores.phase_4_rew_per_step = sum(traj.rews) / env1_refined.n_steps

breakpoint()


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
sampler = policy_sampler.DiscretePolicySampler(new_policy)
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
### 2. Make the environment non-deterministic.
### 3. Make the demonstrator environment/dynamics different
###     from the agent.
### 4. Only partially observed demonstrations
### 5. Perhaps only randomness in initial condition (esp. in continuous case)
### 6. Constraints on model.
###
