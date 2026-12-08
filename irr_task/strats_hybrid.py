import copy

import irr_task.util as util
from decomp_rl.policy_evaluation import dynamic_programming, sarsa
from decomp_rl.policy_update import discrete_greedy as greedy_policy


def blend_q(prev, new, step_size):
    if step_size >= 1.0:
        return new
    if step_size <= 0.0:
        return prev if prev is not None else {}
    if prev is None:
        prev = {}
    blended = {}
    states = set(prev.keys()) | set(new.keys())
    for state in states:
        blended[state] = {}
        prev_actions = prev.get(state, {})
        new_actions = new.get(state, {})
        actions = set(prev_actions.keys()) | set(new_actions.keys())
        for action in actions:
            prev_val = prev_actions.get(action, 0.0)
            new_val = new_actions.get(action, 0.0)
            blended[state][action] = (1.0 - step_size) * prev_val + step_size * new_val
    return blended


def scores_hybrid(
    edges,  # Should be ordered
    world_model,
    V,
    Q,
    Vn,
    Qn,
    rng,
    Q_score_type,
    rewarded,
    true_leaf_counts,
    rewarded_edges_seen,
    currently_tracked,
    prob_builder,
):
    probs = prob_builder(world_model.recorded_trans)

    scores = []
    for e in edges:
        s, a, ns = e

        Qdiffs = []
        Qdiff_thrs = []
        Vdiffs = []
        Vdiff_thrs = []
        Q_V_diffs = []
        for s2 in Q:
            Vdiff = Vn.get(ns, 0.0) - V.get(ns, 0.0)
            Vdiffs.append(Vdiff)
            Vdiff_thr = max(Vdiff, 0.0)
            Vdiff_thrs.append(Vdiff_thr)
            for a2 in Q[s2]:
                Qdiff = Q.get(s2, {}).get(a2, 0.0) - Qn.get(s2, {}).get(a2, 0.0)
                Qdiffs.append(Qdiff)
                Qdiff_thr = max(Qdiff, 0.0)
                Qdiff_thrs.append(Qdiff_thr)
                Q_V_diff = Qdiff_thr + Vdiff_thr
                Q_V_diffs.append(Q_V_diff)
        if len(Qdiffs) > 0:
            Qdiff_score = max(Q_V_diffs)
        else:
            Qdiff_score = 0.0

        leaf_score = true_leaf_counts[s]

        if rewarded:
            rewarded_score = 1 * (e in rewarded_edges_seen)
        else:
            rewarded_score = 0.0

        if Q_score_type == "mbqvalue":
            Q_score = Qn.get(s, {}).get(a, 0.0)
        elif Q_score_type == "qvalue":
            # Q_score = Q[s][a]
            Q_score = Q.get(s, {}).get(a, 0.0)
        elif Q_score_type == "model_v":
            if s in probs and a in probs[s] and ns in probs[s][a] and ns in V:
                Q_score = probs[s][a][ns] * V[ns]
            else:
                Q_score = 0.0
        else:
            Q_score = 0.0
        tracked_score = 1 * (e in currently_tracked)
        rand_score = rng.random()
        d = {
            "Q_score": Q_score,
            "Qdiff_score": Qdiff_score,
            "rewarded_score": rewarded_score,
            "leaf_score": leaf_score,
            "tracked_score": tracked_score,
            "rand_score": rand_score,
        }
        scores.append(d)
    return scores


def scores_from_order(
    edges,
    order,
    world_model,
    V,
    Q,
    Vn,
    Qn,
    rng,
    Q_score_type,
    rewarded,
    true_leaf_counts,
    rewarded_edges_seen,
    currently_tracked,
    prob_builder,
):
    scores_dict = scores_hybrid(
        edges,
        world_model,
        V,
        Q,
        Vn,
        Qn,
        rng,
        Q_score_type,
        rewarded,
        true_leaf_counts,
        rewarded_edges_seen,
        currently_tracked,
        prob_builder,
    )
    scores = []
    for sd in scores_dict:
        scores_sd = [sd[score_type] for score_type in order]
        scores.append(scores_sd)
    return scores


def score_fn_maxreward(
    edges,
    *,
    world_model,
    V,
    Q,
    Vn,
    Qn,
    rng,
    Q_score_type,
    rewarded,
    true_leaf_counts,
    rewarded_edges_seen,
    currently_tracked,
    prob_builder,
    Qdiff_type,
    kwargs=None,
):
    if kwargs is not None:
        if 'Q' in kwargs:
            Q = kwargs['Q']
        if 'V' in kwargs:
            V = kwargs['V']
    if Qdiff_type == 1:
        order = [
            "rewarded_score",
            "leaf_score",
            "Qdiff_score",
            "Q_score",
            "tracked_score",
            "rand_score",
        ]
    else:
        order = [
            "rewarded_score",
            "leaf_score",
            "Q_score",
            "tracked_score",
            "rand_score",
        ]
    ret_vals = scores_from_order(
        edges,
        order,
        world_model,
        V,
        Q,
        Vn,
        Qn,
        rng,
        Q_score_type,
        rewarded,
        true_leaf_counts,
        rewarded_edges_seen,
        currently_tracked,
        prob_builder,
    )
    return ret_vals


def score_fn_maxempower(
    edges,
    *,
    world_model,
    V,
    Q,
    Vn,
    Qn,
    rng,
    Q_score_type,
    rewarded,
    true_leaf_counts,
    rewarded_edges_seen,
    currently_tracked,
    prob_builder,
    Qdiff_type,
    kwargs=None,
):
    if kwargs is not None:
        if 'Q' in kwargs:
            Q = kwargs['Q']
        if 'V' in kwargs:
            V = kwargs['V']
    if Qdiff_type == 1:
        order = [
            "leaf_score",
            "rewarded_score",
            "Qdiff_score",
            "Q_score",
            "tracked_score",
            "rand_score",
        ]
    else:
        order = [
            "leaf_score",
            "rewarded_score",
            "Q_score",
            "tracked_score",
            "rand_score",
        ]
    ret_vals = scores_from_order(
        edges,
        order,
        world_model,
        V,
        Q,
        Vn,
        Qn,
        rng,
        Q_score_type,
        rewarded,
        true_leaf_counts,
        rewarded_edges_seen,
        currently_tracked,
        prob_builder,
    )
    return ret_vals


def score_fn_fixed_trans(
    edges,
    *,
    world_model,
    V,
    Q,
    Vn,
    Qn,
    rng,
    Q_score_type,
    rewarded,
    true_leaf_counts,
    rewarded_edges_seen,
    currently_tracked,
    prob_builder,
    Qdiff_type,
    kwargs=None,
):
    if kwargs is not None:
        if 'Q' in kwargs:
            Q = kwargs['Q']
        if 'V' in kwargs:
            V = kwargs['V']
    order = [
        "Qdiff_score",
        "leaf_score",
        "tracked_score",
        "rand_score",
    ]
    return scores_from_order(
        edges,
        order,
        world_model,
        V,
        Q,
        Vn,
        Qn,
        rng,
        Q_score_type,
        rewarded,
        true_leaf_counts,
        rewarded_edges_seen,
        currently_tracked,
        prob_builder,
    )


def score_based(
    *,
    score_fn,
    episode=None,
    policy=None,
    Q=None,
    Qn=None,
    world_model=None,
    trans_probs=None,
    true_depths=None,
    mem_capacity=None,
    epsilon=None,
    alpha=None,
    hybrid_stitching=None,
    hybrid_conservative_override=None,
    hybrid_override_margin=None,
    mb_q_step_size=None,
    prob_builder=None,
    true_probs=False,
):
    score_by_edge = {}
    extra_probs = None
    extra_rewards = None
    probs = None

    episode_back = list(episode)[::-1]
    Q, V = sarsa.offline_sarsa_lambd(
        Q,
        episode_back,
        lambd=0.0,
        gamma=1.0,
        alpha=alpha,
    )
    score_fn_kwargs = {'Q': Q, 'V': V}

    for s1, a, r, s2, *_rest in episode:
        util.upsert_score_priority(
            world_model,
            (s1, a, r, s2),
            K=mem_capacity,
            score_fn=score_fn,
            score_fn_kwargs=score_fn_kwargs,
        )

    if true_probs:
        probs = {}
        rt = world_model.recorded_trans
        for S1 in rt.keys():
            probs[S1] = {}
            for a in rt[S1].keys():
                probs[S1][a] = {}
                for S2 in rt[S1][a].keys():
                    probs[S1][a][S2] = trans_probs[S1][a][S2]
    else:
        probs = prob_builder(
            world_model.recorded_trans,
        )

    rewards = util.build_nested_reward_dict(world_model.recorded_trans)
    Vn, Qn_new = dynamic_programming.dp_policy_evaluation_tree_with_fallback_q(
        policy,
        probs,
        rewards,
        Q,
        gamma=1.0,
        depths=true_depths,
        enable_stitching=hybrid_stitching,
        conservative_override=hybrid_conservative_override,
        override_margin=hybrid_override_margin,
    )
    Qn = util.cleanup_empty(blend_q(Qn, Qn_new, mb_q_step_size))
    Q = util.cleanup_empty(Q)
    policy = greedy_policy.update_greedy_policy_from_Q(policy, Qn, epsilon)
    extra_probs = util.cleanup_empty(copy.deepcopy(probs))
    extra_rewards = util.cleanup_empty(copy.deepcopy(rewards))

    return {
        "Q": Q,
        "Qn": Qn,
        "V": V,
        "Vn": Vn,
        "policy": policy,
        "score_by_edge": score_by_edge,
        "probs": extra_probs,
        "rewards": extra_rewards,
    }


# def maxreward(**kwargs):
#     return score_based(score_fn=score_fn_maxreward, **kwargs)
#
#
# def maxempower(**kwargs):
#     return score_based(score_fn=score_fn_maxempower, **kwargs)
#
#
# def fixed_trans(**kwargs):
#     return score_based(score_fn=score_fn_fixed_trans, **kwargs)
