import copy

import numpy as np

from decomp_rl.util import policy as policy_util


def dict_argmax(in_dict):  # TODO: random tiebreak
    max_key = None
    max_val = -float("inf")
    for key, val in in_dict.items():
        if val > max_val:
            max_key = key
            max_val = val
    return max_key, max_val


def tie_uniform_with_epsilon(Q_row, epsilon=0.0, mask=None, rtol=1e-5, atol=1e-8):
    """
    π = (1-ε) * Uniform({argmax actions})  +  ε * Uniform({allowed actions})

    Args:
        Q_row: dict[action] -> scalar
        epsilon: float in [0, 1]
        mask: optional iterable of allowed actions; defaults to all keys in Q_row
        rtol, atol: tolerances for tie checking via np.isclose

    Returns:
        dict[action] -> probability (sums to 1 over allowed actions)

    Behavior:
        - If there are k tied maximizers among A allowed actions, then
            for each maximizing action a*:  π(a*) = (1-ε)/k + ε/A
            for each non-max action a:     π(a)  = ε/A
          (For the special case k=2, that’s “0.5 minus a factor of ε” for each maximizer.)
        - ε=0 reduces to pure tie-uniform greedy; ε=1 is uniform over allowed actions.
    """
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError("epsilon must be in [0, 1]")

    actions = (
        list(Q_row.keys()) if mask is None else [a for a in Q_row if a in set(mask)]
    )
    if not actions:
        return {}
        # raise ValueError("No valid actions available to choose from.")

    # Find all maximizers (within tolerance)
    vals = [Q_row[a] for a in actions]
    max_val = max(vals)
    max_actions = [
        a for a in actions if np.isclose(Q_row[a], max_val, rtol=rtol, atol=atol)
    ]
    k = len(max_actions)
    A = len(actions)

    # Build distribution
    unif_allowed = 1.0 / A
    unif_max = 1.0 / k if k > 0 else 0.0  # k should always be >0 here

    pi = {}
    for a in actions:
        greedy_part = unif_max if a in max_actions else 0.0
        pi[a] = (1.0 - epsilon) * greedy_part + epsilon * unif_allowed

    # (tiny) renorm for numerical drift
    Z = sum(pi.values()) or 1.0
    if abs(Z - 1.0) > 1e-12:
        pi = {a: p / Z for a, p in pi.items()}
    return pi


def update_greedy_policy_full_model(
    policy,
    value_function,
    transition_probabilities,
    transition_rewards,
    gamma=1.0,
    epsilon=0.0,
    mask=None,
    rtol=1e-5,
    atol=1e-8,
):
    """This recovers a greedy policy from a transition probability function
    and a transition reward function (note that these are called \\mathcal{P}$ and \\mathcal{R},
    respectively, in Sutton and Bart).

    The transition_probabilities argument defines how, given the current state and action,
    a new state will be produced. This can be nondeterministic in general.
    trainsition_probabilities should have the top index correspond to state, and the
    next level index correspond to action, and should hold maps from
    the next state to the probability of transitioning to that next state. For example:
        transition_probabilities = {state_1: {action_1: {state_1: 0.0, state_2: 0.1, state_3: 0.9}}}.
    Any probabilites not specified are assumed to be zero.

    The transition_rewards is the same as transition_probabilities, just replacing the probabilities
    with rewards. As with the probabilities, any rewards not specified are assumed to be zero.
    TODO: consider the merits of state-action tuples instead of this nested structure.
    """
    policy = copy.deepcopy(policy)

    Q_vals = policy_util.compute_dp_Q(
        policy, transition_probabilities, transition_rewards, value_function, gamma
    )

    for state in transition_probabilities:
        policy[state] = tie_uniform_with_epsilon(
            Q_vals[state], epsilon, mask, rtol, atol
        )

    policy = policy_util.normalize_policy(policy)

    return policy


def update_greedy_policy_from_Q(
    policy,
    Q,
    epsilon=0.0,
    mask=None,
    rtol=1e-5,
    atol=1e-8,
):
    """
    Build a greedy policy from an existing policy scaffold and a Q function.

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
    new_policy: dict[state] -> dict[action] -> prob
    """
    policy = copy.deepcopy(policy) if policy is not None else {}

    for state, act_dict in policy.items():
        q_sa = Q.get(state, {})
        # For each action in the policy scaffold, use Q if present, else 0.0
        q_vals = {a: q_sa.get(a, 0.0) for a in act_dict}

        # Softmax over these values
        # pi_s = policy_util.normalize_dict_softmax(q_vals, tau=tau)
        policy[state] = tie_uniform_with_epsilon(q_vals, epsilon, mask, rtol, atol)

        # Optional ε-mix with uniform
        # pi[s] = policy_util.mix_with_uniform(pi_s, epsilon=epsilon)

    return policy
