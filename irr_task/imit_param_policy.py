"""Script implementation of IRR task with imperfect demonstrations and parameterized value function.
Here we build a demonstration value function (purportedly used by motor cortex), instead of directly
building a policy that follows that demonstration if possible and acts randomly if not.

This value function is converting demonstrations to an action sampler (compressing some information along the way).

One could also imagine building a value function over demonstration state pairs (s_t, s_{t+1}).
This would perhaps allow better generalization outside of the training data.
Here I am not doing this yet.
"""

import random
import time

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
from decomp_rl.policy_evaluation import temporal_difference
from decomp_rl.policy_update import discrete_greedy as dg
from decomp_rl.policy_update import follow_trajs
from decomp_rl.util import policy, rollout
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

env1_im = util.ImitationWrapper(env_blank, expert_traj1)
tp = env1_im.transition_probabilities
tr = env1_im.transition_rewards
V_imit_true = util.dp_policy_eval(uniform_policy, tp, tr)

v_transformed = hk.transform(util.v_fn_template)
rng_jax = jax.random.PRNGKey(2)
dummy_s = feat_map(Position(0, 0))
params = v_transformed.init(rng_jax, dummy_s)
Vfun_imit = agent.base.FunctionalModel(v_transformed.apply, params)
# sample_until = lambda traj: max_steps(traj)
rng = random.Random(0)
util.gradient_learn_value_function(
    Vfun_imit, env1_im, uniform_policy, max_steps, 2000, util.get_episode_vals, rng
)
Vtab_m = util.make_value_mat(lambda x: Vfun_imit(feat_map(x)))
Vtrue_m = util.make_value_mat(V_imit_true)
vmin = min(Vtab_m.min(), Vtrue_m.min())
vmax = max(Vtab_m.max(), Vtrue_m.max())
fig, axs = plt.subplots(2, 1)
axs[0].imshow(np.flipud(Vtab_m))
axs[1].imshow(np.flipud(Vtrue_m))
fig.savefig("tmp.pdf")

## (7) Fine-tune to environment reward, using the already learned value function.
## Perhaps gradient-descent TD(lambda). To start, we will use our policies derived from imitation
## (expert_traj1_policy). This uses demonstrator data, but layers exploration
## on top of it, in the case where the demonstrator does not reach the goal.

goal_pos = Position(9, 3)
Region1 = spaces_util.Region(9, 3, 9, 3)
env1_refined = dn.Discrete2DEnv(
    11, 11, [], (0, 0), goal_regions=[Region1], render_mode=None
)
uniform_policy_env1_refined = base.get_uniform_tabular_policy(
    env1_refined.observation_space, env1_refined.action_space_map
)
tp = env1_im.transition_probabilities
tr = env1_im.transition_rewards

# policy to follow demonstration value function most of the time, and
# do random action with probability epsilon.
expert_traj1_policy = dg.update_greedy_policy_full_model(
    uniform_policy_env1_refined, Vfun_imit, tp, tr, epsilon=0.1
)

## 7.1A Evaluation of this policy. It's open how many rounds of evaluation
## should be done before a policy update.
sample_until = lambda traj: util.max_steps(traj) and util.goal(traj)

# > Use copy of value function learned above, instead of instantiating
# a new one. This may learn faster.
Vfun = Vfun_imit
# v_transformed = hk.transform(v_fn_template)
# rng = jax.random.PRNGKey(0)
# dummy_s = feat_map(Position(0, 0))
# params = v_transformed.init(rng, dummy_s)
# Vfun = agent.base.FunctionalModel(v_transformed.apply, params)

sample_until = lambda traj: util.max_steps(traj) and util.goal_past(traj)

V_true = util.dp_policy_eval(expert_traj1_policy, tp, tr)

util.gradient_learn_value_function(
    Vfun, env1_refined, expert_traj1_policy, sample_until, 2000, util.get_episode_vals
)

Vtab_m = util.make_value_mat(lambda x: Vfun(feat_map(x)))
V_true_m = util.make_value_mat(V_true)

fig, axs = plt.subplots(2, 1, sharex=True, constrained_layout=True)
vmin = min(Vtab_m.min(), V_true_m.min())
vmax = max(Vtab_m.max(), V_true_m.max())
im2 = axs[0].imshow(np.flipud(V_true_m), vmin=vmin, vmax=vmax)
im1 = axs[1].imshow(np.flipud(Vtab_m), vmin=vmin, vmax=vmax)
fig.colorbar(im1, ax=axs, orientation="vertical", fraction=0.05, pad=0.04)
fig.savefig("tmp.pdf")

## 7.2A Update policy based on environmental reward
tp = env1_refined.transition_probabilities
tr = env1_refined.transition_rewards
new_policy = dg.update_greedy_policy_full_model(uniform_policy, util.Vfun_feat, tp, tr)

# Optional: continue to do policy iteration

## 7.3A Final evaluation of policy for scoring
traj = rollout.generate_trajectory(new_policy, env1_refined, sample_until)
task_scores.phase_4_rew_per_step = sum(traj.rews) / env1_refined.n_steps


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
uniform_policy_env2_refined = base.get_uniform_tabular_policy(
    env1_refined.observation_space, env2_refined.action_space_map
)
expert_traj2_policy = follow_trajs.update_policy_from_trajs(
    uniform_policy_env2_refined, expert_traj2, env2_refined, epsilon=0.1
)

## 9.1A Evaluation of the policy
sample_until = lambda traj: max_steps(traj) and goal(traj)

feat_map = lambda s: feature_map(s, 11, 11)

v_transformed = hk.transform(v_fn_template)
rng = jax.random.PRNGKey(0)
dummy_s = feat_map(Position(0, 0))
params = v_transformed.init(rng, dummy_s)
Vfun = agent.base.FunctionalModel(v_transformed.apply, params)

gradient_step = temporal_difference.make_td_update_fn(
    apply_fn=Vfun.apply_fn, gamma=0.99, lambd=0.2
)


sample_until = lambda traj: max_steps(traj) and goal_past(traj)
tp = env2_refined.transition_probabilities
tr = env2_refined.transition_rewards
V_true = util.dp_policy_eval(expert_traj2_policy, tp, tr)
# T_true_m = np.flipud(np.array(list(V_true.values())).reshape((11, 11)))
tot_rew = 0
for k in range(2000):
    tic1 = time.time()
    # for k in range(10):
    traj = rollout.generate_trajectory(expert_traj2_policy, env2_refined, sample_until)
    tic2 = time.time()
    episode = rollout.flatten_trajectory_with_rew(traj)
    episode_vals = util.get_episode_vals(episode, feat_map, action_map)
    tic3 = time.time()
    tot_rew += sum(traj.rews)
    params = gradient_step(Vfun.params, episode_vals)
    Vfun.set_params(params)
    tic5 = time.time()
    print(k, tic3 - tic1, tic5 - tic3)

Vfun_feat = lambda x: Vfun(feat_map(x))
Vtab_m = util.make_value_mat(Vfun_feat)
V_true_m = util.make_value_mat(V_true)

fig, axs = plt.subplots(2, 1, sharex=True, constrained_layout=True)
vmin = min(Vtab_m.min(), V_true_m.min())
vmax = max(Vtab_m.max(), V_true_m.max())
im2 = axs[0].imshow(np.flipud(V_true_m), vmin=vmin, vmax=vmax)
im1 = axs[1].imshow(np.flipud(Vtab_m), vmin=vmin, vmax=vmax)
fig.colorbar(im1, ax=axs, orientation="vertical", fraction=0.05, pad=0.04)
fig.savefig("tmp2.pdf")


## 9.2A Update policy based on environmental reward
tp = env2_refined.transition_probabilities
tr = env2_refined.transition_rewards
new_policy2 = dg.update_greedy_policy_full_model(uniform_policy, Vfun_feat, tp, tr)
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
### 2. Make the environment non-deterministic.
### 3. Make the demonstrator environment/dynamics different
###     from the agent.
### 4. Only partially observed demonstrations
### 5. Perhaps only randomness in initial condition (esp. in continuous case)
### 6. Constraints on model.
###
