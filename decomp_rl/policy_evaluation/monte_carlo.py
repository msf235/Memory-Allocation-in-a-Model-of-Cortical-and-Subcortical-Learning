"""Methods for monte carlo policy evaluation."""

import numpy as np


def mc_policy_evaluation_sweep(
    value_function,
    policy,
    env,
) -> np.ndarray:
    """
    Perform a single full sweep (every state's value updated once) policy evaluation.

    Args:
        value_function: a NumPy array of shape (num_state,)
        policy: a tabular policy object with policy[state] = π(a|s)
        env: a tabular Gym-like environment with env.observation_space, env.P

    Returns:
        updated_value_function: a NumPy array of shape (num_states,)
    """
