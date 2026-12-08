import irr_task.util as util
from decomp_rl import policy_evaluation as pol_eval
from decomp_rl.policy_update import discrete_greedy as greedy_policy

TRADITIONAL_STRATS = {
    "model-free",
    "dynamic-programming",
    "learned-dynamic-programming",
}


def model_free(
    *,
    episode,
    policy,
    Q,
    epsilon,
    alpha,
):
    episode_back = list(episode)[::-1]
    Q, V = pol_eval.sarsa.offline_sarsa_lambd(
        Q,
        episode_back,
        lambd=0.0,
        gamma=1.0,
        alpha=alpha,
    )
    policy = greedy_policy.update_greedy_policy_from_Q(policy, Q, epsilon)
    return Q, V, policy


def dynamic_programming(
    *,
    policy,
    V,
    trans_probs,
    trans_rews,
    epsilon,
):
    V = pol_eval.dynamic_programming.dp_policy_evaluation_tree(
        policy,
        trans_probs,
        trans_rews,
        value_function=V,
    )
    policy = greedy_policy.update_greedy_policy_full_model(
        policy,
        V,
        trans_probs,
        trans_rews,
        epsilon=epsilon,
    )
    return V, policy


def learned_dynamic_programming(
    *,
    policy,
    V,
    world_model_,
    epsilon,
    prob_builder,
):
    probs = prob_builder(
        world_model_.recorded_trans,
    )
    rewards = util.build_nested_reward_dict(world_model_.recorded_trans)
    return dynamic_programming(
        policy=policy,
        V=V,
        trans_probs=probs,
        trans_rews=rewards,
        epsilon=epsilon,
    )
    # V = dynamic_programming.dp_policy_evaluation_tree(
    #     policy, probs, rewards, value_function=V
    # )
    # policy = greedy_policy.update_greedy_policy_full_model(
    #     policy,
    #     V,
    #     probs,
    #     rewards,
    #     epsilon=epsilon,
    # )
    # return V, policy, probs
