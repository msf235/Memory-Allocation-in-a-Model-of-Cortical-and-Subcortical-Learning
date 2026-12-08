import copy
import os
from collections import defaultdict

import numpy as np
# ruff: enable[F401]
from chunk_memo import ChunkMemo

import irr_task.util as util
from decomp_rl.data import types
from decomp_rl.policy import base
from decomp_rl.util import rollout
from decomp_rl.util import util as d_util
from irr_task import strats_hybrid as strat2
from irr_task import strats_traditional as strat1

# ruff: disable[F401]




def remove_empty_dicts(inp_dict):
    ret_dict = copy.deepcopy(inp_dict)
    for key, item in inp_dict.items():
        if isinstance(item, dict) and len(item) == 0:
            del ret_dict[key]
    return ret_dict


parallel = True

cache_root = os.path.join("cache", "three_stage_markov_decision")

K = 200  # Number of learning iterations
K_switch = 100  # Iteration where task changes
S = 20000  # Number of experiments
epsilon = 0.2  # For epsilon-greedy policy

output_extra = False
# output_extra = True
score_mode = "discovered-leaf"  # options: discovered-leaf, true-leaf, root-distance

strats = (
    # "dynamic-programming",
    # "maxreward",
    # "maxreward_true_probs",
    "maxempower",
    "model-free",
    # "maxreward_old",
    # "maxempower_old",
)
colors = ["red", "orange", "cyan", "blue", "green", "purple"]
labels = strats
# labels = ["DP (full model)", "MAXREWARD", "MAXEMPOWER", "model-free"]

#
r1 = 1.0
r2 = 0.1
p1 = 0.7
p2 = 0.7
p3 = 1.0
ps = [p1, p2, p3]

mem_capacity = 4  # memory capacity for prioritized transition storage
tree_depth = 3


def goal(traj):
    return not traj.terminal


upsert_prioritized_nested_three_stage = util.upsert_prioritized_nested_priority


def process_fixed_trans(a: str):
    processed = []
    trans_list = a.split(";")
    for trans in trans_list:
        first_state = trans.split(".")[0]
        second_state = trans.split("->")[1]
        action = trans.split(".")[1].split("->")[0]
        processed.append((first_state, action, second_state))
    return processed


def run(
    seed=0,
    strat="model-free",
    switch_strategy="reset-reward-learning",
    r1=r1,
    r2=r2,
    ps=ps,
    tree_depth=tree_depth,
    K=K,
    K_switch=K_switch,
    mem_capacity=mem_capacity,
    epsilon=epsilon,
    output_extra=output_extra,
    score_mode=score_mode,
    first_hit=0,
    hybrid_conservative_override=False,
    hybrid_override_margin=0.0,
    hybrid_stitching=False,
    mb_q_step_size=1.0,
    Qdiff_type=0,
    pseudo_success_weight=0.0,
    pseudo_fail_weight=0.0,
    alpha=0.1,
):
    def get_trajectory(policy, env, goal, rng_policy, phase_1, k, seed):
        new_traj = rollout.generate_trajectory(policy, env, goal, rng_policy)
        new_traj = util.apply_first_hit_overrides(
            new_traj,
            k0=k,
            phase_1=phase_1,
            tree_depth=tree_depth,
            first_hit=first_hit,
        )
        return new_traj

    return run_with_general_episodes(
        seed=seed,
        strat=strat,
        switch_strategy=switch_strategy,
        r1=r1,
        r2=r2,
        ps=ps,
        tree_depth=tree_depth,
        K=K,
        K_switch=K_switch,
        mem_capacity=mem_capacity,
        epsilon=epsilon,
        output_extra=output_extra,
        score_mode=score_mode,
        first_hit=first_hit,
        hybrid_conservative_override=hybrid_conservative_override,
        hybrid_override_margin=hybrid_override_margin,
        hybrid_stitching=hybrid_stitching,
        mb_q_step_size=mb_q_step_size,
        Qdiff_type=Qdiff_type,
        pseudo_success_weight=pseudo_success_weight,
        pseudo_fail_weight=pseudo_fail_weight,
        alpha=alpha,
        traj_gen_fn=get_trajectory,
    )


def run_with_general_episodes(
    seed=0,
    strat="model-free",
    switch_strategy="reset-reward-learning",
    r1=r1,
    r2=r2,
    ps=ps,
    tree_depth=tree_depth,
    K=K,
    K_switch=K_switch,
    mem_capacity=mem_capacity,
    epsilon=epsilon,
    output_extra=output_extra,
    score_mode=score_mode,
    first_hit=0,
    hybrid_conservative_override=False,
    hybrid_override_margin=0.0,
    hybrid_stitching=False,
    mb_q_step_size=1.0,
    Qdiff_type=0,
    pseudo_success_weight=0.0,
    pseudo_fail_weight=0.0,
    alpha=0.1,
    traj_gen_fn=None,
):
    """
    strat options:
        "model-free"
        "dynamic-programming"
        "learned-dynamic-programming"
        "maxreward_old-model-trans"

    switch_strategy:
        "retain-all"
        "reset-reward-learning"
    """
    def prob_builder(trans):
        return util.build_nested_transition_dict(
            trans,
            pseudo_success_weight=pseudo_success_weight,
            pseudo_fail_weight=pseudo_fail_weight,
        )


    ps = copy.deepcopy(ps[:tree_depth])
    trajs = []
    extra = d_util.DefaultDictClean(list)
    rng_env = util.make_rng(seed, "env")
    rng_policy = util.make_rng(seed, "policy")
    rng_track = util.make_rng(seed, "track")

    strat_stripped = strat
    Qdiff_type = 0
    use_vvalue_for_rewarded = False
    Q_score_type = ""
    if "_use_vvalue_for_rewarded" in strat:
        use_vvalue_for_rewarded = True
        strat_stripped = strat_stripped.replace("_use_vvalue_for_rewarded", "")
    if "_q_score_type_" in strat_stripped:
        strat_split = strat_stripped.split("_q_score_type_")
        Q_score_type = strat_split[-1]
        Q_score_type = Q_score_type.split("_")[0]
        Q_score_str = "_q_score_type_" + Q_score_type
        strat_stripped = strat_stripped.replace(Q_score_str, "")
    if "Qdiff" in strat_stripped:
        strat_stripped = strat_stripped.replace("_Qdiff", "")
        Qdiff_type = 1

    currently_tracked = None
    if strat_stripped.startswith("fixed_model_trans"):
        # "S0.a1->S2;S2.a1->G1"
        fixed_trans_str = strat_stripped[18:]
        if "_" in fixed_trans_str:
            fixed_trans_str = fixed_trans_str.split("_")[0]
        currently_tracked = process_fixed_trans(fixed_trans_str)

    env = util.make_env_phase1(r1, r2, ps, rng_env, tree_depth)
    root = env.reset()[0]
    rng_env = util.make_rng(seed, "env")
    env = util.make_env_phase1(r1, r2, ps, rng_env, tree_depth)
    true_leaf_counts = util.compute_true_leaf_counts(env.transition_probabilities, root)
    true_depths = util.compute_depths(env.transition_probabilities, root)

    if not 0.0 <= mb_q_step_size <= 1.0:
        raise ValueError("mb_q_step_size must be between 0 and 1")

    Q = d_util.DefaultDictClean(lambda: d_util.DefaultDictClean(float))
    Qn = d_util.DefaultDictClean(lambda: d_util.DefaultDictClean(float))
    Vn = d_util.DefaultDictClean(float)
    V = d_util.DefaultDictClean(float)
    sarsa_counts = defaultdict(int)

    # Vs.append(copy.copy(V))
    policy = base.get_uniform_tabular_policy(
        env.observation_space, env.action_space_map
    )
    traj_library = types.TopK(2, 0)
    world_model = util.TabularImitationPolicy(env)
    trans_top = {}

    rewarded_vec = [False] * (2**tree_depth)
    rewarded_edges_seen = set()
    phase_1 = True
    disc_ind = util.TreeDiscoveryIndex(root)
    rewarded_leaf_set = util.RewardedLeafSet()
    if score_mode == "true-leaf":
        score_fn = lambda ns, counts=true_leaf_counts: counts.get(str(ns), 1)
    elif score_mode == "root-distance":
        score_fn = lambda ns, depths=true_depths: depths.get(str(ns), 0)
    else:
        score_fn = None

    probs = prob_builder(
        world_model.recorded_trans,
    )

    for k0 in range(K):

        # alpha = 0.1

        # Experience

        if k0 == K_switch:
            # alpha = 1 / (k0 - K_switch + 2)
            # alpha = 0.1
            env = util.make_env_phase2(r1, r2, ps, rng_env, tree_depth)
            if switch_strategy == "reset-reward-learning":
                Q = d_util.DefaultDictClean(lambda: util.DefaultDictClean(float))
                Qn = d_util.DefaultDictClean(lambda: util.DefaultDictClean(float))
                Vn = d_util.DefaultDictClean(float)
                rewarded_vec = [False] * 8
                rewarded_edges_seen.clear()
                for val1 in world_model.recorded_trans.values():
                    for val2 in val1.values():
                        for val3 in val2.values():
                            val3[1] = 0.0

                #     val[1] = 0.0
                # TODO: make a smarter policy update to deal with zero reward cases?
                policy = base.get_uniform_tabular_policy(
                    env.observation_space, env.action_space_map
                )
                rewarded_leaf_set.reset()
            phase_1 = False
            # world_model = util.TabularImitationPolicy(env)
            # d = data[strats[0]]

        extra["Vs"].append(copy.deepcopy(d_util.recursive_to_dict(Vn)))
        extra["Qs"].append(copy.deepcopy(d_util.recursive_to_dict(Q)))
        extra["Qns"].append(copy.deepcopy(d_util.recursive_to_dict(Qn)))
        extra["rewarded_edges_seen"].append(copy.deepcopy(rewarded_edges_seen))
        extra["score_fn"].append({})
        extra["policy"].append(
            util.cleanup_empty(copy.deepcopy(d_util.recursive_to_dict(policy)))
        )
        trans = util.cleanup_empty(
            copy.deepcopy(d_util.recursive_to_dict(world_model.recorded_trans))
        )
        extra["trans"].append(trans)

        Vr = copy.deepcopy(V)
        Vnr = copy.deepcopy(Vn)
        for g, val in env.spec.terminal_rewards.items():
            Vr[g] = val
            Vnr[g] = val
        new_traj = traj_gen_fn(
            policy=policy,
            env=env,
            goal=goal,
            rng_policy=rng_policy,
            phase_1=phase_1,
            k=k0,
            seed=seed,
        )
        score_by_edge = {}
        util.update_rewarded_vec(rewarded_vec, new_traj)
        trajs.append(new_traj)
        traj_library.add(new_traj, sum(new_traj.rews))
        trans = rollout.flatten_trajectory_sarsa(new_traj)
        episode = util.get_episode_vals3(trans)
        rewarded_edges = set()
        episode_reversed = episode[::-1]
        if use_vvalue_for_rewarded:
            _, Vc, _ = strat1.model_free(
                episode=episode,
                policy=policy,
                Q=Q,
                epsilon=epsilon,
                alpha=alpha,
            )
            for k1, (s, a, r, s2, *_rest) in enumerate(episode_reversed):
                if Vc.get(s2, 0.0)+r>0:
                    rewarded_edges = {(s, a, s2) for (s, a, _r, s2, *_rest) in episode_reversed[k1:]}
                    rewarded_edges_seen.update(rewarded_edges)
                    # print("k0", k0)
                    # print("rewarded", rewarded_edges)
                    # print("rewarded_seen", rewarded_edges_seen)
                    break
            # if any(V.get(s2, 0.0) + r > 0 for (s, a, r, s2, *_rest) in episode):
            #     rewarded_edges = {(s, a, s2) for (s, a, _r, s2, *_rest) in episode}
            #     rewarded_edges_seen.update(rewarded_edges)
        else:
            if any(r > 0 for (_s, _a, r, _s2, *_rest) in episode):
                rewarded_edges = {(s, a, s2) for (s, a, _r, s2, *_rest) in episode}
                rewarded_edges_seen.update(rewarded_edges)
        currently_tracked = [
            (str(s1), str(a), str(ns))
            for (s1, a, r, ns, count, count2) in world_model.export_trans()
        ]
        score_by_edge = {}
        if strat_stripped == "model-free":
            Q, V, policy = strat1.model_free(
                episode=episode,
                policy=policy,
                Q=Q,
                epsilon=epsilon,
                alpha=alpha,
            )
        elif strat_stripped == "dynamic-programming":
            Vn, policy = strat1.dynamic_programming(
                policy=policy,
                V=Vn,
                trans_probs=env.transition_probabilities,
                trans_rews=env.transition_rewards,
                epsilon=epsilon,
            )
        elif strat_stripped == "learned-dynamic-programming":
            world_model.extend(trans)
            Vn, policy = strat1.learned_dynamic_programming(
                policy=policy,
                V=Vn,
                world_model_=world_model,
                epsilon=epsilon,
                prob_builder=prob_builder,
            )

        elif strat_stripped.startswith("maxreward"):
            true_probs = strat_stripped[9:] == "_true_probs"

            def score_fn_maxreward(edges, kwargs):
                return strat2.score_fn_maxreward(
                    edges,
                    world_model=world_model,
                    V=V,
                    Q=Q,
                    Vn=Vn,
                    Qn=Qn,
                    rng=rng_track,
                    Q_score_type=Q_score_type,
                    rewarded=True,
                    true_leaf_counts=true_leaf_counts,
                    rewarded_edges_seen=rewarded_edges_seen,
                    currently_tracked=currently_tracked,
                    prob_builder=prob_builder,
                    Qdiff_type=Qdiff_type,
                    kwargs=kwargs,
                )

            out = strat2.score_based(
                score_fn=score_fn_maxreward,
                episode=episode,
                policy=policy,
                Q=Q,
                Qn=Qn,
                world_model=world_model,
                trans_probs=env.transition_probabilities,
                true_depths=true_depths,
                mem_capacity=mem_capacity,
                epsilon=epsilon,
                alpha=alpha,
                hybrid_stitching=hybrid_stitching,
                hybrid_conservative_override=hybrid_conservative_override,
                hybrid_override_margin=hybrid_override_margin,
                mb_q_step_size=mb_q_step_size,
                prob_builder=prob_builder,
                true_probs=true_probs,
            )
            Q = out["Q"]
            Qn = out["Qn"]
            Vn = out["Vn"]
            V = out["V"]
            policy = out["policy"]
            score_by_edge = out["score_by_edge"]
        elif strat_stripped == "maxempower":

            def score_fn_maxempower(edge, kwargs):
                return strat2.score_fn_maxempower(
                    edge,
                    world_model=world_model,
                    V=V,
                    Q=Q,
                    Vn=Vn,
                    Qn=Qn,
                    rng=rng_track,
                    Q_score_type=Q_score_type,
                    rewarded=True,
                    true_leaf_counts=true_leaf_counts,
                    rewarded_edges_seen=rewarded_edges_seen,
                    currently_tracked=currently_tracked,
                    prob_builder=prob_builder,
                    Qdiff_type=Qdiff_type,
                    kwargs=kwargs,
                )

            out = strat2.score_based(
                score_fn=score_fn_maxempower,
                episode=episode,
                policy=policy,
                Q=Q,
                Qn=Qn,
                world_model=world_model,
                trans_probs=env.transition_probabilities,
                true_depths=true_depths,
                mem_capacity=mem_capacity,
                epsilon=epsilon,
                alpha=alpha,
                hybrid_stitching=hybrid_stitching,
                hybrid_conservative_override=hybrid_conservative_override,
                hybrid_override_margin=hybrid_override_margin,
                mb_q_step_size=mb_q_step_size,
                prob_builder=prob_builder,
                true_probs=False,
            )
            Q = out["Q"]
            Qn = out["Qn"]
            Vn = out["Vn"]
            V = out["V"]
            policy = out["policy"]
            score_by_edge = out["score_by_edge"]
        elif strat_stripped.startswith("fixed_model_trans"):

            def score_fn_fixed_trans(edge):
                return strat2.score_fn_fixed_trans(
                    edge,
                    world_model=world_model,
                    V=V,
                    Q=Q,
                    Vn=Vn,
                    Qn=Qn,
                    rng=rng_track,
                    Q_score_type=Q_score_type,
                    rewarded=True,
                    true_leaf_counts=true_leaf_counts,
                    rewarded_edges_seen=rewarded_edges_seen,
                    currently_tracked=currently_tracked,
                    prob_builder=prob_builder,
                    Qdiff_type=Qdiff_type,
                )

            out = strat2.score_based(
                score_fn=score_fn_fixed_trans,
                episode=episode,
                policy=policy,
                Q=Q,
                Qn=Qn,
                world_model=world_model,
                true_depths=true_depths,
                epsilon=epsilon,
                alpha=alpha,
                hybrid_stitching=hybrid_stitching,
                hybrid_conservative_override=hybrid_conservative_override,
                hybrid_override_margin=hybrid_override_margin,
                mb_q_step_size=mb_q_step_size,
                prob_builder=prob_builder,
                mem_capacity=1,
            )
            Q = out["Q"]
            Qn = out["Qn"]
            Vn = out["Vn"]
            V = out["V"]
            policy = out["policy"]

        # if k0 < K-1:
        #     extra["Vs"].append(copy.deepcopy(d_util.recursive_to_dict(Vn)))
        #     extra["Qs"].append(copy.deepcopy(d_util.recursive_to_dict(Q)))
        #     extra["Qns"].append(copy.deepcopy(d_util.recursive_to_dict(Qn)))
        #     extra["rewarded_edges_seen"].append(copy.deepcopy(rewarded_edges_seen))
        #     extra["score_fn"].append(copy.deepcopy(score_by_edge))
        #     extra["policy"].append(
        #         util.cleanup_empty(copy.deepcopy(d_util.recursive_to_dict(policy)))
        #     )
        #     trans = util.cleanup_empty(
        #         copy.deepcopy(d_util.recursive_to_dict(world_model.recorded_trans))
        #     )
        #     extra["trans"].append(trans)

    # Experience (phase 2)
    extra = extra if output_extra else None
    return trajs, extra


def plot_rew(data, strat, ax, label="", color="black", stack=False):
    # rew_all = data[strat]["rews"][:, :, 1].mean(0)
    x2 = range(K_switch) if stack else range(K_switch, K)
    phase2_style = "--" if stack else None
    rew_mean = data[strat]["rews"][:, :, -1].mean(0)
    rew_std = data[strat]["rews"][:, :, -1].std(0)
    (line1,) = ax.plot(range(K_switch), rew_mean[:K_switch], label=label, color=color)
    (line2,) = ax.plot(x2, rew_mean[K_switch:], color=color, linestyle=phase2_style)
    return line1, line2


def gather_for_params(params, run_fn=run):
    trajs, extra_out = run_fn(**params)
    obs_len = params["tree_depth"] + 1
    step_len = params["tree_depth"]
    data = {
        "obs": np.array([traj.obs for traj in trajs]).reshape((params["K"], obs_len)),
        "acts": np.array([traj.acts for traj in trajs]).reshape(
            (params["K"], step_len)
        ),
        "rews": np.array([traj.rews for traj in trajs]).reshape(
            (params["K"], step_len)
        ),
    }
    if extra_out is not None:
        data["policy"] = np.array(extra_out["policy"]).reshape(params["K"])
        data["trans"] = np.array(extra_out["trans"]).reshape(params["K"])
        data["Qs"] = np.array(extra_out["Qs"]).reshape((params["K"]))
        data["Qns"] = np.array(extra_out["Qns"]).reshape((params["K"]))
        data["Vs"] = np.array(extra_out["Vs"]).reshape((params["K"]))
        data["rewarded_edges_seen"] = np.array(
            extra_out["rewarded_edges_seen"]
        ).reshape((params["K"]))
        data["score_fn"] = np.array(extra_out["score_fn"]).reshape((params["K"]))
    return data


def _serial_map_fn(func, items, **_kwargs):
    return [func(item) for item in items]


def run_split(memo_wrapped_exec_fn, params, axis_values):
    out = util.split_strat_mem_params(params, axis_values)
    mem_params, mem_sens_vals, non_mem_params, non_mem_sens_vals = out
    if len(mem_sens_vals.get("strat", [])) == 0:
        outputs1 = []
        out_params1 = []
    else:
        outputs_and_params, _ = memo_wrapped_exec_fn(mem_params, **mem_sens_vals)
        outputs1, out_params1 = zip(*outputs_and_params)
    if len(non_mem_sens_vals.get("strat", [])) == 0:
        outputs2 = []
        out_params2 = []
    else:
        outputs_and_params, _ = memo_wrapped_exec_fn(non_mem_params, **non_mem_sens_vals)
        outputs2, out_params2 = zip(*outputs_and_params)
    outputs = list(outputs1) + list(outputs2)
    out_params = list(out_params1) + list(out_params2)
    return outputs, out_params

def make_memoized_fn(
    exec_fn,
    axis_values,
    chunk_spec,
    max_workers,
    cache_root,
):
    axis_values_full = copy.deepcopy(axis_values)
    if "mem_capacity" in axis_values_full and 0 not in axis_values_full["mem_capacity"]:
        axis_values_full["mem_capacity"].append(0)
    memo = ChunkMemo(
        root=cache_root,
        axis_values=axis_values_full,
        chunk_spec=chunk_spec,
    )
    map_fn = _serial_map_fn if max_workers == 1 else None
    exec_fn_wrapped = memo.cache(map_fn=map_fn, max_workers=max_workers, streaming=False)(exec_fn)
    return exec_fn_wrapped

def run_parallel(
    *,
    exec_fn,
    axis_values,
    chunk_spec,
    params,
    max_workers,
    cache_root,
):

    exec_fn_wrapped = make_memoized_fn(exec_fn, axis_values, chunk_spec, max_workers, cache_root)
    outputs, out_params = run_split(exec_fn_wrapped, params, axis_values)
    return outputs, out_params, exec_fn_wrapped
