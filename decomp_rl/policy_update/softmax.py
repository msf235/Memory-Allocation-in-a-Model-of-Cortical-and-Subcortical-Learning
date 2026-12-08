import copy

from decomp_rl.util import policy as policy_util


def update_softmax_policy_full_model(
    policy,
    value_function,
    transition_probabilities,
    transition_rewards,
    gamma=1.0,  # Maybe should remove
    tau=1.0,  # new: temperature for softmax
    renormalize=False,  # set True if you still want to call your normalize_policy
):
    r"""
    Recover a softmax policy from a transition model and a value function.

    Args
    ----
    policy: dict[state] -> dict[action] -> prob
        Used as a template to copy/extend. Assumed to cover all possible (state, action)
        pairs.
    value_function: dict[state] -> value  OR  callable(state)->value
    transition_probabilities: dict[s][a][s'] = P(s' | s, a)
    transition_rewards:       dict[s][a][s'] = R(s, a, s')   (missing entries default to 0)
    gamma: float in [0, 1)
    tau: temperature for the softmax over actions (per state). tau→0 is near-greedy; tau→∞ is uniform.
    renormalize: if True, call policy_util.normalize_policy at the end (usually unnecessary).

    Returns
    -------
    new_policy: dict[state] -> dict[action] -> prob
    """
    policy = copy.deepcopy(policy)

    Q_vals = policy_util.compute_dp_Q(
        policy, transition_probabilities, transition_rewards, value_function, gamma
    )

    for state in transition_probabilities:
        policy[state] = policy_util.normalize_dict_softmax(Q_vals[state], tau)

    policy = policy_util.normalize_policy(policy)

    return policy


def update_softmax_policy_from_Q(
    policy,
    Q,
    tau=1.0,
):
    """
    Build a softmax policy from an existing policy scaffold and a Q function.

    Args
    ----
    policy: dict[state] -> dict[action] -> prob
        Defines which states (and typically which actions per state) exist.
        Assumed to cover all possible (state, action) pairs.
    Q: dict[state] -> dict[action] -> scalar
        Action-value function.
    tau: softmax temperature.
    epsilon: epsilon-mix with uniform distribution over available actions.
    renormalize: call your project-wide normalize_policy at the end (optional).

    Returns
    -------
    new policy: dict[state] -> dict[action] -> prob
    """
    policy = copy.deepcopy(policy) if policy is not None else {}

    for s, act_dict in policy.items():
        q_sa = Q.get(s, {})
        # For each action in the policy scaffold, use Q if present, else 0.0
        q_vals = {a: q_sa.get(a, 0.0) for a in act_dict}

        # Softmax over these values
        policy[s] = policy_util.normalize_dict_softmax(q_vals, tau=tau)

        # Optional ε-mix with uniform
        # pi[s] = policy_util.mix_with_uniform(pi_s, epsilon=epsilon)

    return policy
