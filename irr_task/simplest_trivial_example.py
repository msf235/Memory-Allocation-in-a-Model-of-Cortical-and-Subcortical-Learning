"""Simplest implementation of IRR task."""

from collections import defaultdict

import ipdb
import numpy as np

import irr_task.util as util
from decomp_rl.environment import discrete_navigation as dn
from decomp_rl.policy import base
from decomp_rl.policy_evaluation import sarsa
from decomp_rl.policy_update import discrete_greedy as dg
from decomp_rl.util import policy_sampler, rollout
from decomp_rl.util import spaces as spaces_util

np.set_printoptions(precision=1, linewidth=120)

Position = spaces_util.Position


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

prob_estimator = util.TabularImitationPolicy(self_explore_trans, env_random)
util.attempt_imitation(prob_estimator, rand_demon_trans, env_random)


## (5) Get expert trajectories with policy iteration

Region1 = spaces_util.Region(9, 3, 9, 3)
env1 = dn.Discrete2DEnv(11, 11, [], (0, 0), goal_regions=[Region1], render_mode=None)
expert_traj1 = util.make_expert_traj(env1)
expert1_trans_list = [
    rollout.flatten_trajectory_with_rew(traj) for traj in expert_traj1
]
expert1_trans = util.concat_trans(expert1_trans_list)

Region2 = spaces_util.Region(3, 9, 3, 9)
env2 = dn.Discrete2DEnv(11, 11, [], (0, 0), goal_regions=[Region2], render_mode=None)
expert_traj2 = util.make_expert_traj(env2)
expert2_trans_list = [
    rollout.flatten_trajectory_with_rew(traj) for traj in expert_traj2
]
expert2_trans = util.concat_trans(expert2_trans_list)


## (6) Learn from expert trajectories, attempting to imitate. Builds on
## previous learning from self-exploration and imitating random demonstrator.
attempt_traj = util.attempt_imitation(prob_estimator, expert1_trans, env1)
print(attempt_traj.obs)
for attempt_num in range(100):
    attempt_traj = util.attempt_imitation(prob_estimator, expert1_trans, env1)
    if attempt_traj.terminal:
        break

print(attempt_traj.obs)


## (7) Fine-tune to environment reward. We will use a model-free approach.
## Perhaps SARSA. To start, we will need to convert our imitation into a
## policy. In general this could use reward info, but perhaps we will start
## simpler. prob_estimator holds the current policy, based on previous
## experiences. We can evaluate this policy (find Q function starting from 0).
## We could then do policy improvement.

## 7.1A Evaluation of imitation ``policy'' (here only one trajectory) based on
## environmental reward. In general there should be two ways to do this: augment
## the imitator, and spawn a new learner. Here I believe I am spawning a new
## learner (essentially Q) since all I am using is a single imitated episode
## and a blank Q function. Since the task here is so easy, all I need is one
## imitation episode.
Q = defaultdict(lambda: defaultdict(float))
sarsa_trans = rollout.flatten_trajectory_sarsa(attempt_traj)
episode = [tuple(s.values()) for s in sarsa_trans]

for _ in range(20):
    Q = sarsa.offline_sarsa(Q, episode)

## 7.2A Update policy based on environmental reward
policy1 = dg.get_greedy_policy_from_Q(Q)
for state_key, act_dict in uniform_policy.items():
    if state_key not in policy1:
        policy1[state_key] = uniform_policy[state_key]
# Optional: continue to do policy iteration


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
attempt_traj = util.attempt_imitation(prob_estimator, expert2_trans, env2)
print(attempt_traj.obs)
for attempt_num in range(100):
    attempt_traj = util.attempt_imitation(prob_estimator, expert2_trans, env2)
    if attempt_traj.terminal:
        break

print(attempt_traj.obs)


## 9) Fine-tune to second environment reward.
## 9.1A
Q2 = defaultdict(lambda: defaultdict(float))
sarsa_trans = rollout.flatten_trajectory_sarsa(attempt_traj)
episode = [tuple(s.values()) for s in sarsa_trans]

for _ in range(20):
    Q2 = sarsa.offline_sarsa(Q2, episode)

## 9.2A
# state_it = spaces_util.StateIterator(env2.observation_space)
policy2 = dg.get_greedy_policy_from_Q(Q2)
for state_key, act_dict in uniform_policy.items():
    if state_key not in policy2:
        policy2[state_key] = uniform_policy[state_key]
# Optional: continue to do policy iteration


## 10) Back to testing on first task. I suppose here I could just use prob_estimator,
## though in general this would not snap me back to best performance. Here I just pick
## up the policy I learned for this first task. Without additional constraints it's
## a bit easy.
sampler = policy_sampler.DiscretePolicySampler(policy1)
state, _ = env1.reset()
states = [state]
dones = []
rews = []
terminate = False
for _ in range(20):
    act = sampler(state)
    state, reward, done, _, info = env1.step(act)
    states.append(state)
    rews.append(reward)
    dones.append(done)
    if terminate:
        break
    if done:  # go one more
        terminate = True

ipdb.set_trace()

### Ways to make the task harder
### 1. Make demonstration trajectories not hit the reward.
### 2. Make the state space continuous.
### 3. Make the environment non-deterministic.
### 4. Make the demonstrator environment/dynamics different
###     from the agent.
### 5. Only partially observed demonstrations
### 6. Perhaps only randomness in initial condition (esp. in continuous case)
### 7. Constraints on model.
###
