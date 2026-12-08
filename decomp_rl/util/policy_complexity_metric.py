import math
from typing import Any


def mi_exact_mc_uniform(
    policy,
    states: list[Any],
    all_actions: list[Any],
):
    r"""Exact I(S;A) using uniform p(s).

    I(S;A) = E_{p(s)} E_{\pi(a|s)} [ log \pi(a|s) - log p(a) ],
    with p(a) = E_{p(s)}[ \pi(a|s) ].

    Complexity: O(N^2) to evaluate the marginal p(a) exactly over the empirical
    state distribution (N = number of states).

    Args:
      policy: object implementing PolicyLike
      states: [N, ...] tensor of states sampled from p(s) (dataset or rollouts)
      all_actions: list of all possible actions (over all states)
      num_action_samples: K action samples per state
      batch_size: optional batching over states to control memory
      device: optional device override
    Returns:
        float
    """
    S = len(states)
    pi_a = {}
    for act in all_actions:
        res = 0
        for state in states:
            res += policy[state][act]
        pi_a[act] = res / S
    res = 0
    for state in states:
        for act, prob in policy[state].items():
            res += prob * math.log(prob / pi_a[act])
    return res / S


def mi_exact_mc(policy, all_actions: list[Any], state_probs: dict[Any, float]):
    r"""Exact I(S;A).

    I(S;A) = E_{p(s)} E_{\pi(a|s)} [ log \pi(a|s) - log p(a) ],
    with p(a) = E_{p(s)}[ \pi(a|s) ].

    Complexity: O(N^2) to evaluate the marginal p(a) exactly over the empirical
    state distribution (N = number of states).

    Args:
      policy: object implementing PolicyLike
      states: [N, ...] tensor of states sampled from p(s) (dataset or rollouts)
      all_actions: list of all possible actions (over all states)
      num_action_samples: K action samples per state
      batch_size: optional batching over states to control memory
      device: optional device override
    Returns:
        float
    """
    # S = len(states)
    states = policy.keys()
    pi_a = {}
    for act in all_actions:
        res = 0
        for state in states:
            if act in policy[state]:
                res += state_probs[state] * policy[state][act]
        if act == "up":
            breakpoint()
        pi_a[act] = res
    res = 0
    for state in states:
        res_state = 0
        for act, prob in policy[state].items():
            if pi_a[act] > 0.0:  # TODO: threshold
                res_state += prob * math.log(prob / pi_a[act])
        res_state *= state_probs[state]
        res += res_state
    return res


if __name__ == "__main__":
    from collections import defaultdict

    policy = defaultdict(lambda: defaultdict(float))
    states = ["up", "down"]
    actions = ["go_up", "go_down"]
    policy["up"].update({"go_up": 0.1, "go_down": 0.9})
    policy["down"].update({"go_up": 0.9, "go_down": 0.1})

    res = mi_exact_mc_uniform(policy, states, actions)
    # res_exact = 0.1 * math.log(0.1/0.5) + 0.9 * math.log(0.9/0.5)

    print(res)
    policy["up"].update({"go_up": 0.5, "go_down": 0.5})
    policy["down"].update({"go_up": 0.5, "go_down": 0.5})

    res2 = mi_exact_mc_uniform(policy, states, actions)
    print(res2)

    breakpoint()
