import copy
import hashlib
import random
from collections import defaultdict

import gymnasium as gym
import numpy as np
from matplotlib import pyplot as plt

import irr_task.util as util
from decomp_rl.data import types
from decomp_rl.environment import markov_decision as md
from decomp_rl.policy import base
from decomp_rl.policy_evaluation import dynamic_programming, sarsa
from decomp_rl.policy_update import discrete_greedy as greedy_policy
from decomp_rl.policy_update import softmax
from decomp_rl.util import rollout


def make_rng(seed_base: int, role: str) -> random.Random:
    h = hashlib.blake2b(f"{seed_base}|{role}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(h, "little"))


def goal(traj):
    return not traj.terminal


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def delta0_update(delta0, delta1, c0, p1, p2, alpha, beta):
    pi0 = sigmoid(beta * delta0)
    pi1 = sigmoid(beta * delta1)
    sbar0 = 2 * pi0 - 1
    phi1 = (2 * p2 - 1) * pi1 + (1 - p2)
    # term1 = np.tanh(beta * delta0 / 2) * (phi1 / 2 - c0) + 0.5 * (2 * p1 - 1) * phi1
    t01, t02 = p1 * phi1, (1 - p1) * phi1
    ct0 = 0.5 * (t01 + t02)  # = φ1/2
    d0 = t01 - t02  # = (2p1 - 1) φ1
    ret_val = (1 - alpha * 0.5) * delta0 + alpha * (sbar0 * (ct0 - c0) + 0.5 * d0)
    # ret_val = (1 - alpha * 0.5) * delta0 + alpha * term1
    return ret_val


def delta1_update(delta0, delta1, c1, p1, p2, alpha, beta):
    mu1 = (2 * p1 - 1) * sigmoid(beta * delta0) + 1 - p1
    term1 = np.tanh(beta * delta1 / 2) * (1 / 2 - c1) + 0.5 * (2 * p2 - 1)
    ret_val = (1 - alpha * mu1 / 2) * delta1 + alpha * mu1 * term1
    return ret_val


def deltavec_update(deltavec, cvec, p1, p2, alpha, beta):
    ret0 = delta0_update(deltavec[0], deltavec[1], cvec[0], p1, p2, alpha, beta)
    ret1 = delta1_update(deltavec[0], deltavec[1], cvec[1], p1, p2, alpha, beta)
    return ret0, ret1


def mean_field_reward(deltavec, p1, p2, beta):
    D0 = deltavec[0]
    D1 = deltavec[1]
    pi0 = sigmoid(beta * D0)
    pi1 = sigmoid(beta * D1)
    mu1 = (2 * p1 - 1) * pi0 + (1 - p1)
    phi1 = (2 * p2 - 1) * pi1 + (1 - p2)
    return mu1 * phi1


def cvec_update(cvec, deltavec, p1, p2, alpha, beta):
    c0 = cvec[0]
    c1 = cvec[1]
    D0 = deltavec[0]
    D1 = deltavec[1]
    pi0 = sigmoid(beta * D0)
    pi1 = sigmoid(beta * D1)
    phi1 = (2 * p2 - 1) * pi1 + 1 - p2
    mu0 = 1
    mu1 = (2 * p1 - 1) * pi0 + 1 - p1
    t0bar = mu1 * phi1
    t1bar = phi1
    term1_0 = 0.5 * alpha * (t0bar - c0) - 0.25 * alpha * (2 * pi0 - 1) * D0
    c0_new = c0 + mu0 * term1_0
    term1_1 = 0.5 * alpha * (t1bar - c1) - 0.25 * alpha * (2 * pi1 - 1) * D1
    c1_new = c1 + mu1 * term1_1
    return c0_new, c1_new


K = 1000
S = 20000
m = 2
deltas = np.zeros((K, m))
cs = np.zeros((K, 2))
rewards = np.zeros(K)
alpha = 0.02
beta = 4
p1 = 0.7
p2 = 0.7
rewards[0] = mean_field_reward(deltas[0], p1, p2, beta)

for k in range(K - 1):
    deltas[k + 1] = deltavec_update(deltas[k], cs[k], p1, p2, alpha, beta)
    cs[k + 1] = cvec_update(cs[k], deltas[k], p1, p2, alpha, beta)
    rewards[k + 1] = mean_field_reward(deltas[k + 1], p1, p2, beta)
    # breakpoint()

# plt.plot(rewards)
# plt.show()
# breakpoint()
K = 1000
S = 20000
chunk_size = 200
n_chunks = S // chunk_size

gym.register(
    id="TwoStageMDP",
    entry_point="decomp_rl.environment.markov_decision:TwoStageMDP",
)
rng_env = make_rng(0, "env")
# env = gym.make("TwoStageMDP", reward_goal1=1, reward_goal2=0, p2=p2, rng=rng_env)

rewards_sim = np.zeros((S, K))
# for c in range(n_chunks):
for s in range(S):
    print(s, "/", S)
    Qs_sim = []
    rng_env = make_rng(s, "env")
    rng_policy = make_rng(s, "policy")
    # env = md.TwoStageMDP(reward_goal1=1, reward_goal2=0, p2=p2, rng=rng_env)
    # env = gym.make_vec(
    #     "TwoStageMDP",
    #     num_envs=chunk_size,
    #     reward_goal1=1,
    #     reward_goal2=0,
    #     p2=p2,
    #     rng=rng_env,
    # )
    env = md.TwoStageMDP(reward_goal1=1, reward_goal2=0, p2=p2, rng=rng_env)
    Q = defaultdict(lambda: defaultdict(float))
    Qs_sim.append(Q)
    V = defaultdict(float)
    # Vs.append(copy.copy(V))
    policy = base.get_uniform_tabular_policy(
        env.observation_space, env.action_space_map
    )
    new_traj = rollout.generate_trajectory(policy, env, goal, rng_policy)
    rewards_sim[s, 0] = new_traj.rews[-1]
    trajs = []
    for k in range(K - 1):
        new_traj = rollout.generate_trajectory(policy, env, goal, rng_policy)
        trajs.append(new_traj)
        trans = rollout.flatten_trajectory_sarsa(new_traj)
        episode = util.get_episode_vals3(trans)
        Q = sarsa.offline_sarsa_lambd(Q, episode, lambd=0.2)
        policy = softmax.update_softmax_policy_from_Q(policy, Q, 1 / beta)
        Qs_sim.append(Q)
        rewards_sim[s, k + 1] = new_traj.rews[-1]

# breakpoint()
plt.plot(rewards)
plt.plot(rewards_sim.mean(0))
plt.show()
breakpoint()

K = 100  # Number of learning iterations
K_switch = 50  # Iteration where task changes
# K_switch = 100  # Iteration where task changes
S = 20000  # Number of experiments
# S = 1000  # Number of experiments
epsilon = 0.2  # For epsilon-greedy policy

output_extra = False
# output_extra = True

strats = (
    "dynamic-programming",
    "keep-only-rewarded",
    "keep-only-first-branches",
    "model-free",
)
colors = ["red", "orange", "cyan", "blue"]
labels = ["DP (full model)", "MAXREWARD", "MAXEMPOWER", "model-free"]

r1 = 1.0
r2 = 0.0
p2 = 0.7
#
# r1 = 1.0
# r2 = 0.1
# p2 = 1.0


def recursive_to_dict(d):
    if isinstance(d, dict):
        return {k: recursive_to_dict(v) for k, v in d.items()}
    elif isinstance(d, tuple):
        return tuple(recursive_to_dict(x) for x in d)
    else:
        return d


## Pretraining phase


## Main training phase


def update_rewarded_vec(rewarded_vec, new_traj):
    rew_bool = sum(new_traj.rews) > 0
    goal_state = new_traj.obs[-1]
    if not rew_bool:
        return
    if goal_state == "G1":
        rewarded_vec[0] = True
    if goal_state == "G2":
        rewarded_vec[1] = True
    if goal_state == "G3":
        rewarded_vec[2] = True
    if goal_state == "G4":
        rewarded_vec[3] = True


def run(
    s,
    strategy,
    switch_strategy,
    r1=r1,
    r2=r2,
    p2=p2,
    K=K,
    K_switch=K_switch,
    epsilon=epsilon,
    output_extra=output_extra,
):
    """
    strategy options:
        "model-free"
        "dynamic-programming"
        "learned-dynamic-programming"
        "keep-only-rewarded-model-trans"

    switch_strategy:
        "retain-all"
        "reset-reward-learning"
    """

    trajs = []
    extra = {}
    extra["Qs"] = []
    extra["Vs"] = []
    extra["recorded_trans"] = []
    extra["policy"] = []
    # rng_env = random.Random(s)
    # rng_policy = random.Random(s * 30)
    # rng_env = random.Random()
    # rng_policy = random.Random()
    rng_env = make_rng(s, "env")
    rng_policy = make_rng(s, "policy")
    # env = md.TwoStageMDP(reward_goal1=1.0, rng=rng_env)
    env = md.TwoStageMDP(reward_goal1=r1, reward_goal2=r2, p2=p2, rng=rng_env)
    Q = defaultdict(lambda: defaultdict(float))
    V = defaultdict(float)
    # Vs.append(copy.copy(V))
    policy = base.get_uniform_tabular_policy(
        env.observation_space, env.action_space_map
    )
    traj_library = types.TopK(2, 0)
    world_model = util.TabularImitationPolicy(env)
    trans_top = {}

    rewarded_vec = [False, False, False, False]
    phase_1 = True
    new_traj = None
    for k0 in range(K):
        # print()
        # print(new_traj)
        # print(world_model.export_trans())
        # breakpoint()
        # Internal simulation?

        new_traj = rollout.generate_trajectory(policy, env, goal, rng_policy)
        update_rewarded_vec(rewarded_vec, new_traj)
        if phase_1:
            get_category = lambda x: util.get_category_phase1(x, rewarded_vec)
        else:
            get_category = lambda x: util.get_category_phase2(x, rewarded_vec)
        trajs.append(new_traj)
        traj_library.add(new_traj, sum(new_traj.rews))
        trans = rollout.flatten_trajectory_sarsa(new_traj)
        episode = util.get_episode_vals3(trans)
        if strategy == "model-free":
            Q = sarsa.offline_sarsa_lambd(Q, episode, lambd=0.2)
            policy = greedy_policy.update_greedy_policy_from_Q(policy, Q, epsilon)
        elif strategy == "dynamic-programming":
            V = dynamic_programming.dp_policy_evaluation_sweep(
                policy, V, env.transition_probabilities, env.transition_rewards
            )
            policy = greedy_policy.update_greedy_policy_full_model(
                policy,
                V,
                env.transition_probabilities,
                env.transition_rewards,
                epsilon=epsilon,
            )

        elif strategy == "learned-dynamic-programming":
            world_model.extend(trans)
            probs = util.build_nested_transition_dict(world_model.recorded_trans)
            rewards = util.build_nested_reward_dict(world_model.recorded_trans)
            V = dynamic_programming.dp_policy_evaluation_sweep(
                policy, V, probs, rewards
            )
            policy = greedy_policy.update_greedy_policy_full_model(
                policy,
                V,
                probs,
                rewards,
                epsilon=epsilon,
            )
        # elif strategy == "keep-only-rewarded" and not phase_1:
        elif strategy == "keep-only-rewarded":
            # items = world_model.export_trans()
            # if k0 >= K_switch and sum(new_traj.rews) > 0:
            #     breakpoint()
            for item in episode:
                util.upsert_prioritized_nested(world_model, item[:4], get_category, 4)
                # print("new item: ", item[:4])
                # print(recursive_to_dict(world_model.recorded_trans))
                # print("items: ", world_model.export_trans())
                # print(len(world_model.export_trans()))
            # TODO: I need to start by keeping first branch until reward is experienced.
            # Once reward is experienced, I probably need to
            # if sum(trans.rews) > 0:
            #     world_model.extend(trans)
            # else:
            #     world_model.update_existing(trans)
            # print(recursive_to_dict(world_model.recorded_trans))
            probs = util.build_nested_transition_dict(world_model.recorded_trans)
            # print(probs)
            # breakpoint()
            # TODO: reset rewards structure on switch
            rewards = util.build_nested_reward_dict(world_model.recorded_trans)
            V = dynamic_programming.dp_policy_evaluation_sweep(
                policy, V, probs, rewards
            )
            policy = greedy_policy.update_greedy_policy_full_model(
                policy,
                V,
                probs,
                rewards,
                epsilon=epsilon,
            )
            # if k0 >= K_switch and sum(new_traj.rews) > 0:
            #     breakpoint()
        elif strategy == "keep-only-first-branches":
            Q = sarsa.offline_sarsa_lambd(Q, episode, lambd=0.2)
            V["S1"] = max(Q["S1"]["a1"], Q["S1"]["a2"])
            V["S2"] = max(Q["S2"]["a1"], Q["S2"]["a2"])
            trans_trunc = rollout.flatten_trajectory_sarsa(new_traj[:1])
            world_model.extend(trans_trunc)
            # print(recursive_to_dict(world_model.recorded_trans))
            probs = util.build_nested_transition_dict(world_model.recorded_trans)
            rewards = util.build_nested_reward_dict(world_model.recorded_trans)
            Qn = greedy_policy.compute_dp_Q(policy, probs, rewards, V)
            Qn["S1"] = copy.deepcopy(dict(Q["S1"]))
            Qn["S2"] = copy.deepcopy(dict(Q["S2"]))
            policy = greedy_policy.update_greedy_policy_from_Q(policy, Qn, epsilon)

        extra["Vs"].append(copy.deepcopy(recursive_to_dict(V)))
        extra["Qs"].append(copy.deepcopy(recursive_to_dict(Q)))
        extra["policy"].append(copy.deepcopy(recursive_to_dict(policy)))
        recorded_trans = copy.deepcopy(recursive_to_dict(world_model.recorded_trans))
        extra["recorded_trans"].append(recorded_trans)

    # Experience (phase 2)
    extra = extra if output_extra else None
    return trajs, extra
