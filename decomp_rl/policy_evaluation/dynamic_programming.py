"""Methods for dynamic programming policy evaluation."""

import numpy as np


def dp_policy_evaluation_sweep(
    policy,
    value_function,
    transition_probabilities,
    transition_rewards,
    gamma: float = 0.99,
) -> np.ndarray:
    """
    Perform a single full sweep (every state hit once) policy evaluation.
    The transition_probabilities argument defines how, given the current state and action,
    a new state will be produced. This can be nondeterministic in general.
    trainsition_probabilities should have the top index correspond to state, and the
    next level index correspond to action, and should hold maps from
    the next state to the probability of transitioning to that next state. For example:
        transition_probabilities = {state_1: {action_1: {state_1: 0.0, state_2: 0.1, state_3: 0.9}}}.
    Any probabilites not specified are assumed to be zero.

    The transition_rewards is the same as transition_probabilities, just replacing the probabilities
    with rewards. As with the probabilities, any rewards not specified are assumed to be zero.

    Args:
        value_function: a NumPy array of shape (num_state,)
        policy: a tabular policy object with policy[state] = π(a|s)
        transition_probabilities: TODO
        transition_rewards: TODO
        gamma: discount factor

    Returns:
        updated_value_function: a NumPy array of shape (num_states,)
    """
    V = value_function.copy()
    V_new = value_function.copy()

    for state, pi_s in policy.items():
        v = 0.0
        tp_state = transition_probabilities.get(state, {})
        tr_state = transition_rewards.get(state, {})
        for act, pi in pi_s.items():
            tp_act = tp_state.get(act, {})
            tr_act = tr_state.get(act, {})
            for next_state, prob in tp_act.items():
                reward = tr_act.get(next_state, 0.0)
                v += pi * prob * (reward + gamma * V[next_state])
        V_new[state] = v

    return V_new


def dp_policy_evaluation_tree(
    policy,
    transition_probabilities,
    transition_rewards,
    value_function=None,
    gamma: float = 0.99,
):
    """
    Policy evaluation for tree-structured transition graphs.

    Assumes the transition graph is a tree (no cycles). Values are computed
    in a leaf-to-root order using dynamic programming.

    Args:
        policy: dict[state][action] -> probability
        transition_probabilities: dict[state][action][next_state] -> probability
        transition_rewards: dict[state][action][next_state] -> reward
        value_function: optional dict[state] -> value (used to seed leaves/frontier)
        gamma: discount factor

    Returns:
        dict[state] -> value
    """
    tp = transition_probabilities
    tr = transition_rewards
    V = {} if value_function is None else dict(value_function)

    states = set(tp.keys()) | set(policy.keys())
    for s, act_dict in tp.items():
        for nexts in act_dict.values():
            states.update(nexts.keys())

    memo = {}
    visiting = set()

    def depth_to_leaf(state):
        if state in memo:
            return memo[state]
        if state in visiting:
            raise ValueError("Cycle detected in transition graph.")
        visiting.add(state)
        act_dict = tp.get(state, {})
        children = set()
        for nexts in act_dict.values():
            children.update(nexts.keys())
        if not children:
            memo[state] = 0
        else:
            memo[state] = 1 + max(depth_to_leaf(s2) for s2 in children)
        visiting.remove(state)
        return memo[state]

    ordered_states = sorted(states, key=depth_to_leaf)
    for state in ordered_states:
        tp_state = tp.get(state, {})
        if not tp_state:
            V.setdefault(state, 0.0)
            continue
        v = 0.0
        pi_s = policy.get(state, {})
        for act, pi in pi_s.items():
            tp_act = tp_state.get(act, {})
            tr_act = tr.get(state, {}).get(act, {})
            for next_state, prob in tp_act.items():
                reward = tr_act.get(next_state, 0.0)
                v += pi * prob * (reward + gamma * V.get(next_state, 0.0))
        V[state] = v

    return V


def dp_policy_evaluation_tree_with_fallback_q(
    policy,
    transition_probabilities,
    transition_rewards,
    fallback_q,
    gamma: float = 0.99,
    depths=None,
    *,
    enable_stitching: bool = False,
    conservative_override: bool = False,
    override_margin: float = 0.0,
):
    """
    Tree-ordered policy evaluation that falls back to Q values when model edges are missing.

    For each (s,a):
      - If the model has transition(s), use the model backup.
      - If stitching is enabled and probabilities sum to < 1, fill with fallback_q.
      - If conservative override is enabled, only use the model value when it
        exceeds fallback_q by override_margin.
      - Otherwise, use fallback_q[s][a] (if present), else 0.0.

    Returns:
        V: dict[state] -> value
        Q: dict[state] -> dict[action] -> value
    """
    tp = transition_probabilities
    tr = transition_rewards

    states = set(tp.keys()) | set(policy.keys())
    for s, act_dict in tp.items():
        for nexts in act_dict.values():
            states.update(nexts.keys())

    # visiting = set()
    # memo = {}
    # def depth_to_leaf(state):
    #     if state in memo:
    #         return memo[state]
    #     if state in visiting:
    #         raise ValueError("Cycle detected in transition graph.")
    #     visiting.add(state)
    #     act_dict = tp.get(state, {})
    #     children = set()
    #     for nexts in act_dict.values():
    #         children.update(nexts.keys())
    #     if not children:
    #         memo[state] = 0
    #     else:
    #         memo[state] = 1 + max(depth_to_leaf(s2) for s2 in children)
    #     visiting.remove(state)
    #     return memo[state]
    depths = {} if depths is None else depths

    def depth_fn(key):
        return depths.get(key, 100)

    ordered_states = sorted(states, key=depth_fn, reverse=True)
    V = {}
    Q = {}
    for state in ordered_states:
        tp_state = tp.get(state, {})
        pi_s = policy.get(state, {})
        Q[state] = {}
        v = 0.0
        for act, pi in pi_s.items():
            tp_act = tp_state.get(act, {})
            fallback_val = fallback_q.get(state, {}).get(act, 0.0)
            if tp_act:
                tr_act = tr.get(state, {}).get(act, {})
                q_val = 0.0
                total_prob = 0.0
                for next_state, prob in tp_act.items():
                    reward = tr_act.get(next_state, 0.0)
                    q_val += prob * (reward + gamma * V.get(next_state, 0.0))
                    total_prob += prob
                if enable_stitching and total_prob < 1.0:
                    q_val += (1.0 - total_prob) * fallback_val
                if conservative_override and (q_val - override_margin) <= fallback_val:
                    q_val = fallback_val # TODO: check why this isn't +=
            else:
                q_val = fallback_val
            Q[state][act] = q_val
            v += pi * q_val
        V[state] = v

    return V, Q


# def dp_q_policy_evaluation_sweep(
#     Q_function,
#     policy,
#     transition_probabilities,
#     transition_rewards,
#     gamma: float = 0.99,
# ) -> dict:
#     """
#     Perform a single full sweep policy evaluation for a Q-function.
#
#     Args:
#         Q_function: dict of Q-values, Q_function[state][action] = float
#         policy: dict of policies, policy[state][action] = π(a|s)
#         transition_probabilities: dict[state][action][next_state] = probability
#         transition_rewards: dict[state][action][next_state] = reward
#         gamma: discount factor
#
#     Returns:
#         updated_Q_function: new Q-function dict with same structure
#     """
#     Q_new = Q_function.copy()
#     tp = transition_probabilities
#     tr = transition_rewards
#
#     for state, pi_s in policy.items():
#         v = 0.0
#         for act in pi_s:
#             for next_state in tp[state][act]:
#                 prob = tp[state][act][next_state]
#                 expected_v += pi_s[act] * Q_function[next_state]
#                 reward = tr[state][act][next_state]
#                 # TODO: avoid growing V if defaultdict
#                 v += pi_s[act] * prob * (reward + gamma * V[next_state])
#                 q_val = Q_function[next_state]
#
#         V_new[state] = v  # offline update
#
#     Q_new = {}
#     for state, pi_s in policy.items():
#         # for state in Q_function:
#         # Q_new[state] = {}
#         # for action in Q_function[state]:
#         for act in pi_s:
#             q = 0.0
#             for next_state, prob in transition_probabilities[state][action].items():
#                 reward = transition_rewards[state][action].get(next_state, 0.0)
#
#                 # Compute expected value under policy for next state
#                 expected_v = 0.0
#                 for next_state in tp[state][act]:
#                     prob = tp[state][act][next_state]
#                     reward = tr[state][act][next_state]
#                     # TODO: avoid growing V if defaultdict
#                     v += pi_s[act] * prob * (reward + gamma * V[next_state])
#                     # for next_action, pi_prob in policy[next_state].items():
#                     # q_val = Q_function[next_state].get(next_action, 0.0)
#                     q_val = Q_function[next_state]
#                     expected_v += pi_prob * q_val
#
#                 total += prob * (reward + gamma * expected_v)
#             Q_new[state][action] = total
#
#     return Q_new
