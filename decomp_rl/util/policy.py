import math
import random
from collections import defaultdict


class DiscretePolicySampler:
    def __init__(self, policy, rng=None, seed=None):
        self.policy = policy
        self.rng = rng or random.Random(seed)

    def __call__(self, state):
        probs = self.policy[state]
        return self.rng.choices(list(probs.keys()), weights=probs.values(), k=1)[0]


def compute_dp_Q(
    policy,
    transition_probabilities,
    transition_rewards,
    value_function,
    gamma=1.0,
):
    """
    Computes the Q-values for a given policy using dynamic programming.

    Args:
        policy (dict): Mapping from state to dict of actions and their probabilities.
        transition_probabilities (dict): Mapping from state -> action -> next_state -> probability.
        transition_rewards (dict): Mapping from state -> action -> next_state -> reward.
        value_function (dict or callable): Mapping from state to value, or a function returning value for a state.
        gamma (float): Discount factor for future rewards.

    Returns:
        dict: Mapping from state -> action -> Q-value.
    """
    if isinstance(value_function, dict):

        def val_fn(s):
            return value_function[s]

    else:
        val_fn = value_function
    tp = transition_probabilities
    tr = transition_rewards
    Q_vals = {}
    for state in tp:
        act_dict_p = tp[state]
        act_dict_r = tr[state]
        Q_vals_s = {a: 0.0 for a in policy[state]}
        for act in act_dict_p:
            next_state_dict_p = act_dict_p[act]
            next_state_dict_r = act_dict_r[act]
            res = 0.0
            for next_state in next_state_dict_p:
                prob = next_state_dict_p[next_state]
                reward = next_state_dict_r[next_state]
                val = val_fn(next_state)
                res += prob * (reward + gamma * val)
            Q_vals_s[act] = res
        Q_vals[state] = Q_vals_s
    return Q_vals


def normalize_policy(policy):
    # TODO: linear
    for state, act_dict in policy.items():
        act_dict_sum = sum(act_dict.values())
        if act_dict_sum > 0:
            for act in act_dict:
                act_dict[act] /= act_dict_sum
    return policy


def softmax(values, tau=1.0):
    """
    values: iterable of scalars
    tau:    temperature (>0). Smaller -> greedier; larger -> more uniform.
    returns: list of probabilities summing to 1
    """
    vals = list(values)
    if not vals:
        return []

    max_val = max(vals)
    inv_tau = 1.0 / max(tau, 1e-8)
    exp_vals = [math.exp((v - max_val) * inv_tau) for v in vals]
    total = sum(exp_vals) or 1.0
    return [ev / total for ev in exp_vals]


def normalize_dict_softmax(in_dict, tau=1.0):
    """
    in_dict: dict[action] -> scalar
    returns: dict[action] -> probability
    """
    if not in_dict:
        return {}

    # Keep a single, consistent ordering
    items = list(in_dict.items())  # [(action, value), ...]
    actions, values = zip(*items)
    probs = softmax(values, tau=tau)
    return {a: p for a, p in zip(actions, probs)}


def normalize_policy_softmax(policy):
    for act_dict in policy.values():
        normalize_dict_softmax(act_dict)


def threshold_policy(policy, thresh=1e-8):
    for act_dict in policy.values():
        acts = list(act_dict.keys())
        modified = False
        for act in acts:
            if act_dict[act] <= thresh:
                modified = True
                del act_dict[act]
        if modified:
            normalize_dict_softmax(act_dict)


def mix_with_uniform(dist, epsilon=0.0):
    if not dist or epsilon <= 0.0:
        return dist
    A = len(dist)
    u = 1.0 / A
    mixed = {a: (1 - epsilon) * p + epsilon * u for a, p in dist.items()}
    Z = sum(mixed.values()) or 1.0
    return {a: p / Z for a, p in mixed.items()}
