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
from decomp_rl.util.policy import DiscretePolicySampler


# Helper to obtain the action_space_map from a vector env
def get_action_space_map_from_vec(vec_env, *, p2, reward_goal1=1, reward_goal2=0):
    asm = getattr(vec_env.envs[0], "action_space_map", None)
    if asm is None and hasattr(vec_env.envs[0], "unwrapped"):
        asm = getattr(vec_env.envs[0].unwrapped, "action_space_map", None)
    if asm is None:
        # Fallback: instantiate a plain base env to read the map
        asm = md.TwoStageMDP(
            reward_goal1=reward_goal1, reward_goal2=reward_goal2, p2=p2
        ).action_space_map
    return asm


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
# --- Parallel simulation with Gymnasium make_vec ---

K = 1000
S = 20000
chunk_size = 200
n_chunks = S // chunk_size

# Register your env (unchanged)
gym.register(
    id="TwoStageMDP",
    entry_point="decomp_rl.environment.markov_decision:TwoStageMDP",
)


def make_seeds(base: int, n: int, role: str) -> list[int]:
    # VectorEnv.reset accepts a single int (expanded to seed..seed+n-1) or a list[int] per subenv. :contentReference[oaicite:1]{index=1}
    return [
        int.from_bytes(
            hashlib.blake2b(f"{base+i}|{role}".encode(), digest_size=8).digest(),
            "little",
        )
        % (2**31 - 1)
        for i in range(n)
    ]


from types import SimpleNamespace  # only if you need it elsewhere

# Simple vectorized rollout: one episode for every sub-env together.
# NOTE: this uses string actions/obs directly, by passing Python lists to .step(...)


def generate_trajectories_vec(policies, vec_env, sample_until, rngs, default_action):
    """
    policies: list of per-env dict-like policies
    rngs:     list of per-env RNGs (same length as policies)
    default_action: a valid string action to pad finished envs each step
    """
    n = vec_env.num_envs
    samplers = [DiscretePolicySampler(policies[i], rngs[i]) for i in range(n)]

    obs_batch, _ = vec_env.reset()
    # Per-env buffers; states[i] will be one element longer than actions/rewards (like your function)
    states = [[obs_batch[i]] for i in range(n)]
    actions = [[] for _ in range(n)]
    rewards = [[] for _ in range(n)]
    terminals = [False] * n
    active = [True] * n

    while any(active):
        # one action per env (string); pad finished envs with a dummy valid action
        act_batch = [
            (samplers[i](states[i][-1]) if active[i] else default_action)
            for i in range(n)
        ]

        next_obs, rew, terminated, truncated, info = vec_env.step(act_batch)

        # accumulate transitions per env, and check stopping criterion via sample_until
        for i in range(n):
            if not active[i]:
                continue

            actions[i].append(act_batch[i])
            rewards[i].append(rew[i])
            states[i].append(next_obs[i])
            done_i = bool(terminated[i] or truncated[i])

            # Build a trajectory *exactly* like your single-env function
            traj_i = types.TrajectoryWithRew(
                obs=states[i],
                acts=actions[i],
                rews=rewards[i],
                infos=None,
                terminal=done_i,
            )

            if not sample_until(traj_i):
                active[i] = False
                terminals[i] = done_i

        obs_batch = next_obs

    # Finalize trajectories
    trajs = [
        types.TrajectoryWithRew(
            obs=states[i],
            acts=actions[i],
            rews=rewards[i],
            infos=None,
            terminal=terminals[i],
        )
        for i in range(n)
    ]
    return trajs


# --- main loop ---
rewards_sim = np.zeros((S, K))

# We iterate S in chunks of `chunk_size`
for chunk_idx in range(n_chunks):
    start_s = chunk_idx * chunk_size
    print(f"chunk {chunk_idx+1}/{n_chunks} (s={start_s}..{start_s+chunk_size-1})")

    # Build a vector env of size `chunk_size`.
    # `gym.make_vec` forwards **kwargs to each sub-env just like `gym.make`. :contentReference[oaicite:2]{index=2}
    # Async (subprocess) vector env
    env = gym.make_vec(
        "TwoStageMDP",
        num_envs=chunk_size,
        vectorization_mode="async",
        # shared_memory=False,
        reward_goal1=1,
        reward_goal2=0,
        p2=p2,
    )

    # After you create the vector env:
    asm = get_action_space_map_from_vec(env, p2=p2)
    # default_action = next(iter(asm.keys()))

    # One RNG, Q, and policy per sub-env
    Qs = [defaultdict(lambda: defaultdict(float)) for _ in range(chunk_size)]
    policies = [
        base.get_uniform_tabular_policy(env.single_observation_space, asm)
        for _ in range(chunk_size)
    ]

    # one RNG per sub-env for policy sampling (matches your single-env usage)
    rng_policies = [make_rng(start_s + i, "policy") for i in range(chunk_size)]

    # pick any valid string action to pad finished envs inside the vector loop
    default_action = next(iter(env.single_action_space))

    # Seed all sub-envs deterministically per chunk (optional)
    seeds = make_seeds(start_s, chunk_size, role="env")
    env.reset(
        seed=seeds
    )  # list[int] seeds allowed for vector env reset :contentReference[oaicite:4]{index=4}

    # Episode 0 (like your first call)
    traj_list = generate_trajectories_vec(
        policies, env, goal, rng_policies, default_action
    )  # new

    for i, traj in enumerate(traj_list):
        rewards_sim[start_s + i, 0] = traj.rews[-1]

    # Remaining episodes
    for k in range(K - 1):
        traj_list = generate_trajectories_vec(
            policies, env, goal, rng_policies, default_action
        )  # new

        # For each sub-env, flatten, do SARSA(λ), update softmax policy, record reward
        for i, traj in enumerate(traj_list):
            trans = rollout.flatten_trajectory_sarsa(traj)
            episode = util.get_episode_vals3(trans)
            Qs[i] = sarsa.offline_sarsa_lambd(Qs[i], episode, lambd=0.2)
            policies[i] = softmax.update_softmax_policy_from_Q(
                policies[i], Qs[i], 1 / beta
            )
            rewards_sim[start_s + i, k + 1] = traj.rews[-1]

    env.close()

# Plot as before
plt.plot(rewards)  # mean-field curve from your analytic update
plt.plot(rewards_sim.mean(0))  # averaged over S simulated runs
plt.show()
