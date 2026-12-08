import copy
import hashlib
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
import argparse
from typing import Iterable

import model_output_manager_hash as mom
import numpy as np
import scienceplots
from matplotlib import pyplot as plt

import irr_task.util as util
from decomp_rl.data import types
from decomp_rl.environment import markov_decision as md
from decomp_rl.policy import base
from decomp_rl.policy_evaluation import dynamic_programming, sarsa
from decomp_rl.policy_update import discrete_greedy as greedy_policy
from decomp_rl.util import policy as policy_util
from decomp_rl.util import rollout

plt.style.use("science")
plt.rcParams.update(
    {
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "0.8",  # light gray border
        "legend.framealpha": 0.8,  # semi-transparent background
        "font.size": 12,
        "axes.labelsize": 18,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
)


def prob_builder(*args, **kwargs):
    # return util.build_nested_transition_dict_biased_capped(*args, **kwargs)[0]
    return util.build_nested_transition_dict(*args, **kwargs)
    # probs = util.build_nested_transition_dict(world_model.recorded_trans)
    # rewards = util.build_nested_reward_dict(world_model.recorded_trans)


# shutil.rmtree(
#     "output", ignore_errors=True
# )  # Clear away any output that was there before

path = "output"
memory = mom.Memory(path)
# memory.clear()

# K = 400  # Number of learning iterations
# K_switch = 200  # Iteration where task changes
K = 100  # Number of learning iterations
K_switch = 50  # Iteration where task changes
# S = 20000  # Number of experiments
S = 1000  # Number of experiments
# S = 500  # Number of experiments
# S = 10  # Number of experiments
epsilon = 0.2  # For epsilon-greedy policy

# output_extra = False
output_extra = True

strats = (
    "dynamic-programming",
    "maxreward",
    "maxreward_old",
    "maxempower",
    "maxempower_old",
    "model-free",
)
colors = ["red", "orange", "cyan", "blue", "green", "purple"]
labels = strats
# labels = ["DP (full model)", "MAXREWARD", "MAXEMPOWER", "model-free"]

# r1 = 1.0
# r2 = 0.0
# p2 = 0.7
#
r1 = 1.0
r2 = 0.1
p2 = 1.0

mem_capacity = 4  # memory capacity for prioritized transition storage


def recursive_to_dict(d):
    if isinstance(d, dict):
        return {k: recursive_to_dict(v) for k, v in d.items()}
    elif isinstance(d, tuple):
        return tuple(recursive_to_dict(x) for x in d)
    else:
        return d


def goal(traj):
    return not traj.terminal


## Pretraining phase


## Main training phase


def make_rng(seed_base: int, role: str) -> random.Random:
    h = hashlib.blake2b(f"{seed_base}|{role}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(h, "little"))


def upsert_prioritized_nested_two_stage(
    world_model,
    item,
    K,
    disc_ind,
    rng,
    currently_tracked=frozenset(),
    rewarded_edges=frozenset(),
):
    nested = world_model.recorded_trans

    def _total_size():
        return len(world_model.export_trans())

    def _cleanup_empty(nd, s, a):
        acts = nd.get(s)
        if not acts:
            return
        tdict = acts.get(a)
        if tdict is None:
            return
        if not tdict:
            acts.pop(a, None)
        if not acts:
            nd.pop(s, None)

    if K <= 0:
        nested.clear()
        return

    s, a, r, ns = item

    if ns in nested.get(s, {}).get(a, {}):
        world_model.update_existing_single(item)
        return

    world_model.extend_single(item)

    while _total_size() > K:
        leaf_count = disc_ind.compute_leaf_counts()

        def emp_score(x):
            return leaf_count.get(x, 1)

        def key(edge):
            ss, aa, nss = edge
            is_rewarded = 1 if (ss, aa, nss) in rewarded_edges else 0
            is_tr = 1 if (ss, aa, nss) in currently_tracked else 0
            return (is_rewarded, emp_score(nss), is_tr, rng.random())

        all_edges = []
        for ss, acts in nested.items():
            for aa, tdict in acts.items():
                for nss in tdict:
                    all_edges.append((ss, aa, nss))

        if not all_edges:
            break

        victim = min(all_edges, key=key)
        ss, aa, nss = victim
        tdict = nested.get(ss, {}).get(aa, {})
        if nss in tdict:
            tdict.pop(nss, None)
            _cleanup_empty(nested, ss, aa)
        else:
            break


upsert_prioritized_nested_two_stage = util.upsert_prioritized_nested_priority


def update_rewarded_vec(rewarded_vec, new_traj):
    rew_bool = sum(new_traj.rews) > 0
    goal_state = new_traj.obs[-1]
    if not rew_bool:
        return
    if goal_state == "G1":
        rewarded_vec[0] = True
    if goal_state == "G2":
        rewarded_vec[1] = True
    if goal_state == "G3":
        rewarded_vec[2] = True
    if goal_state == "G4":
        rewarded_vec[3] = True


def run(
    s,
    strategy,
    switch_strategy,
    r1=r1,
    r2=r2,
    p2=p2,
    K=K,
    K_switch=K_switch,
    mem_capacity=mem_capacity,
    epsilon=epsilon,
    output_extra=output_extra,
):
    """
    strategy options:
        "model-free"
        "dynamic-programming"
        "learned-dynamic-programming"
        "maxreward_old-model-trans"

    switch_strategy:
        "retain-all"
        "reset-reward-learning"
    """

    trajs = []
    extra = {}
    extra["Qs"] = []
    extra["Vs"] = []
    extra["trans"] = []
    extra["policy"] = []
    extra["probs"] = []
    extra["rewards"] = []
    # rng_env = random.Random(s)
    # rng_policy = random.Random(s * 30)
    # rng_env = random.Random()
    # rng_policy = random.Random()
    rng_env = make_rng(s, "env")
    rng_policy = make_rng(s, "policy")
    rng_track = make_rng(s, "track")
    # env = md.TwoStageMDP(reward_goal1=1.0, rng=rng_env)
    env = md.TwoStageMDP(reward_goal1=r1, reward_goal2=r2, p2=p2, rng=rng_env)
    root = env.reset()[0]
    rng_env = make_rng(s, "env")
    env = md.TwoStageMDP(reward_goal1=r1, reward_goal2=r2, p2=p2, rng=rng_env)
    Q = defaultdict(lambda: defaultdict(float))
    V = defaultdict(float)
    # Vs.append(copy.copy(V))
    policy = base.get_uniform_tabular_policy(
        env.observation_space, env.action_space_map
    )
    traj_library = types.TopK(2, 0)
    world_model = util.TabularImitationPolicy(env)
    trans_top = {}

    rewarded_vec = [False, False, False, False]
    rewarded_edges_seen = set()
    phase_1 = True
    new_traj = None
    disc_ind = util.TreeDiscoveryIndex(root)
    rewarded_leaf_set = util.RewardedLeafSet()
    for k0 in range(K):
        # print()
        # print(new_traj)
        # print(world_model.export_trans())
        # Internal simulation?

        # Experience

        if k0 == K_switch:
            env = md.TwoStageMDP(reward_goal3=r1, reward_goal4=r2, p2=p2, rng=rng_env)
            # world_model = util.TabularImitationPolicy(env)
            # get_category = util.get_category_phase2
            if switch_strategy == "reset-reward-learning":
                Q = defaultdict(lambda: defaultdict(float))
                V = defaultdict(float)
                rewarded_vec = [False, False, False, False]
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
        new_traj = rollout.generate_trajectory(policy, env, goal, rng_policy)
        update_rewarded_vec(rewarded_vec, new_traj)
        if phase_1:
            get_category = lambda x: util.get_category_phase1(x, rewarded_vec)
        else:
            get_category = lambda x: util.get_category_phase2(x, rewarded_vec)
        trajs.append(new_traj)
        traj_library.add(new_traj, sum(new_traj.rews))
        trans = rollout.flatten_trajectory_sarsa(new_traj)
        episode = util.get_episode_vals3(trans)
        if strategy == "model-free":
            Q = sarsa.offline_sarsa_lambd(Q, episode, lambd=0.2)
            policy = greedy_policy.update_greedy_policy_from_Q(policy, Q, epsilon)
        elif strategy == "dynamic-programming":
            V = dynamic_programming.dp_policy_evaluation_sweep(
                policy, V, env.transition_probabilities, env.transition_rewards
            )
            policy = greedy_policy.update_greedy_policy_full_model(
                policy,
                V,
                env.transition_probabilities,
                env.transition_rewards,
                epsilon=epsilon,
            )

        elif strategy == "learned-dynamic-programming":
            world_model.extend(trans)
            probs = util.build_nested_transition_dict(world_model.recorded_trans)
            rewards = util.build_nested_reward_dict(world_model.recorded_trans)
            V = dynamic_programming.dp_policy_evaluation_sweep(
                policy, V, probs, rewards
            )
            policy = greedy_policy.update_greedy_policy_full_model(
                policy,
                V,
                probs,
                rewards,
                epsilon=epsilon,
            )
        elif strategy == "maxreward":
            rewarded_edges = set()
            if any(r > 0 for (_s, _a, r, _s2, *_rest) in episode):
                rewarded_edges = {(s, a, s2) for (s, a, _r, s2, *_rest) in episode}
                rewarded_edges_seen.update(rewarded_edges)
            for (s1, a, r, s2, *_rest) in episode:
                disc_ind.observe_edge(s1, a, s2)

            rewarded_leaf_set.observe_episode(episode)  # only r>0 edges add s2

            get_category = util.make_get_category_general(
                disc_ind, rewarded_leaf_set, root="S0"
            )

            currently_tracked = {
                (str(s1), str(a), str(ns))
                for (s1, a, r, ns, count, count2) in world_model.export_trans()
            }

            for (s1, a, r, s2, *_rest) in episode:
                upsert_prioritized_nested_two_stage(
                    world_model,
                    (str(s1), str(a), float(r), str(s2)),
                    K=mem_capacity,
                    disc_ind=disc_ind,
                    rng=rng_track,
                    currently_tracked=currently_tracked,
                    rewarded_edges=rewarded_edges_seen,
                )
            probs = prob_builder(world_model.recorded_trans)
            rewards = util.build_nested_reward_dict(world_model.recorded_trans)
            V = dynamic_programming.dp_policy_evaluation_sweep(
                policy, V, probs, rewards
            )
            policy = greedy_policy.update_greedy_policy_full_model(
                policy,
                V,
                probs,
                rewards,
                epsilon=epsilon,
            )
            extra["probs"].append(copy.deepcopy(probs))
            extra["rewards"].append(copy.deepcopy(recursive_to_dict(rewards)))
        elif strategy == "maxreward_old":
            for item in episode:
                util.upsert_prioritized_nested(world_model, item[:4], get_category, 4)
            probs = util.build_nested_transition_dict(world_model.recorded_trans)
            rewards = util.build_nested_reward_dict(world_model.recorded_trans)
            V = dynamic_programming.dp_policy_evaluation_sweep(
                policy, V, probs, rewards
            )
            policy = greedy_policy.update_greedy_policy_full_model(
                policy,
                V,
                probs,
                rewards,
                epsilon=epsilon,
            )
            extra["probs"].append(copy.deepcopy(probs))
            extra["rewards"].append(copy.deepcopy(recursive_to_dict(rewards)))
        elif strategy == "maxempower":
            Q = sarsa.offline_sarsa_lambd(Q, episode, lambd=0.2)
            V["S1"] = max(Q["S1"]["a1"], Q["S1"]["a2"])
            V["S2"] = max(Q["S2"]["a1"], Q["S2"]["a2"])
            trans = rollout.flatten_trajectory_sarsa(new_traj)
            # trans_trunc = rollout.flatten_trajectory_sarsa(new_traj[:1])
            trans_trunc = trans[:1]
            for tran in trans:
                disc_ind.observe_edge(tran["obs"], tran["acts"], tran["next_obs"])
            currently_tracked = {
                (s1, a, ns)
                for (s1, a, r, ns, count, count2) in world_model.export_trans()
            }
            tracked_edges = set(
                util.select_transitions_to_track(
                    disc_ind, mem_capacity, rng_track, currently_tracked
                )
            )
            # print("episode: ", episode)
            # print("discovery children: ", disc_ind.children)
            # print("tracked_edges: ", tracked_edges)

            for item in episode:
                s1, a, r, s2 = item[:4]
                # keep edges in tracked_edges, evict others when over capacity
                util.upsert_prioritized_nested_new(
                    world_model,
                    (s1, a, r, s2),
                    get_category=lambda x: (
                        0 if (x[0], x[1], x[3]) in tracked_edges else 3
                    ),
                    K=mem_capacity,
                    disc_ind=disc_ind,
                    rng=rng_track,
                )
            probs = prob_builder(world_model.recorded_trans)
            rewards = util.build_nested_reward_dict(world_model.recorded_trans)
            Qn = policy_util.compute_dp_Q(policy, probs, rewards, V)
            Qn["S1"] = copy.deepcopy(dict(Q["S1"]))
            Qn["S2"] = copy.deepcopy(dict(Q["S2"]))
            policy = greedy_policy.update_greedy_policy_from_Q(policy, Qn, epsilon)
            extra["probs"].append(copy.deepcopy(probs))
            extra["rewards"].append(copy.deepcopy(recursive_to_dict(rewards)))
        elif strategy == "maxempower_old":
            Q = sarsa.offline_sarsa_lambd(Q, episode, lambd=0.2)
            V["S1"] = max(Q["S1"]["a1"], Q["S1"]["a2"])
            V["S2"] = max(Q["S2"]["a1"], Q["S2"]["a2"])
            trans_trunc = rollout.flatten_trajectory_sarsa(new_traj[:1])
            world_model.extend(trans_trunc)
            # print(recursive_to_dict(world_model.recorded_trans))
            probs = util.build_nested_transition_dict(world_model.recorded_trans)
            rewards = util.build_nested_reward_dict(world_model.recorded_trans)
            Qn = policy_util.compute_dp_Q(policy, probs, rewards, V)
            Qn["S1"] = copy.deepcopy(dict(Q["S1"]))
            Qn["S2"] = copy.deepcopy(dict(Q["S2"]))
            policy = greedy_policy.update_greedy_policy_from_Q(policy, Qn, epsilon)
            extra["probs"].append(copy.deepcopy(probs))
            extra["rewards"].append(copy.deepcopy(recursive_to_dict(rewards)))

        extra["Vs"].append(copy.deepcopy(recursive_to_dict(V)))
        extra["Qs"].append(copy.deepcopy(recursive_to_dict(Q)))
        extra["policy"].append(copy.deepcopy(recursive_to_dict(policy)))
        trans = copy.deepcopy(recursive_to_dict(world_model.recorded_trans))
        extra["trans"].append(trans)

    # Experience (phase 2)
    extra = extra if output_extra else None
    return trajs, extra


@memory.cache
def gather_data_two_stage(
    S,
    strategy,
    reset_strategy,
    r1=r1,
    r2=r2,
    p2=p2,
    K=K,
    K_switch=K_switch,
    mem_capacity=mem_capacity,
    epsilon=epsilon,
    output_extra=output_extra,
):

    trajs = []
    Vs = []
    Qs = []
    policies = []
    trans = []
    for s in range(S):
        out = run(
            s,
            strategy,
            reset_strategy,
            r1,
            r2,
            p2,
            K,
            K_switch,
            mem_capacity,
            epsilon,
            output_extra,
        )
        trajs.extend(out[0])
        if out[1] is not None:
            Vs.extend(out[1]["Vs"])
            Qs.extend(out[1]["Qs"])
            policies.extend(out[1]["policy"])
            trans.extend(out[1]["trans"])

    data = {}
    data["obs"] = np.array([traj.obs for traj in trajs]).reshape((S, K, 3))
    data["acts"] = np.array([traj.acts for traj in trajs]).reshape((S, K, 2))
    data["rews"] = np.array([traj.rews for traj in trajs]).reshape((S, K, 2))
    if out[1] is not None:
        data["policy"] = np.array(policies).reshape(S, K)
        data["trans"] = np.array(trans).reshape(S, K)
        data["Qs"] = np.array(Qs).reshape((S, K))
    return data


# data = {}
# for strat in strats:
#     data[strat] = gather_data(S, strat, "reset-reward-learning")
#     # data[strat] = gather_data(1, strat, "reset-reward-learning")
#
# d = data[strats[0]]


def print_rew(strat):
    rew_phase1 = data[strat]["rews"][:, :K_switch, 1]
    rew_phase1_avg = rew_phase1.mean().item()
    rew_phase2 = data[strat]["rews"][:, K_switch:, 1]
    rew_phase2_avg = rew_phase2.mean().item()
    print(rew_phase1_avg, rew_phase2_avg)


def plot_rew(strat, ax, label="", color="black", stack=False):
    # rew_all = data[strat]["rews"][:, :, 1].mean(0)
    x2 = range(K_switch) if stack else range(K_switch, K)
    phase2_style = "--" if stack else None
    rew_mean = data[strat]["rews"][:, :, 1].mean(0)
    rew_std = data[strat]["rews"][:, :, 1].std(0)
    (line1,) = ax.plot(range(K_switch), rew_mean[:K_switch], label=label, color=color)
    (line2,) = ax.plot(x2, rew_mean[K_switch:], color=color, linestyle=phase2_style)
    return line1, line2


def _gather_for_strat(args):
    strat, params = args
    return strat, gather_data_two_stage(
        params["S"],
        strat,
        params["reset_strategy"],
        params["r1"],
        params["r2"],
        params["p2"],
        params["K"],
        params["K_switch"],
        params["mem_capacity"],
        params["epsilon"],
        params["output_extra"],
    )


def _parse_strats(value: str, default: Iterable[str]) -> list[str]:
    if value is None:
        return list(default)
    value = value.strip()
    if not value:
        return list(default)
    return [v.strip() for v in value.split(",") if v.strip()]


def main():
    global data, d, K, K_switch
    parser = argparse.ArgumentParser()
    parser.add_argument("--S", type=int, default=S)
    parser.add_argument("--K", type=int, default=K)
    parser.add_argument("--K-switch", type=int, default=K_switch)
    parser.add_argument("--r1", type=float, default=r1)
    parser.add_argument("--r2", type=float, default=r2)
    parser.add_argument("--p2", type=float, default=p2)
    parser.add_argument("--mem-capacity", type=int, default=mem_capacity)
    parser.add_argument("--epsilon", type=float, default=epsilon)
    parser.add_argument("--output-extra", action="store_true", default=output_extra)
    parser.add_argument("--no-output-extra", action="store_false", dest="output_extra")
    parser.add_argument(
        "--reset-strategy", type=str, default="reset-reward-learning"
    )
    parser.add_argument("--strats", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    K = args.K
    K_switch = args.K_switch

    run_strats = _parse_strats(args.strats, strats)
    params = {
        "S": args.S,
        "K": args.K,
        "K_switch": args.K_switch,
        "r1": args.r1,
        "r2": args.r2,
        "p2": args.p2,
        "mem_capacity": args.mem_capacity,
        "epsilon": args.epsilon,
        "output_extra": args.output_extra,
        "reset_strategy": args.reset_strategy,
    }

    data = {}
    max_workers = args.workers or min(len(run_strats), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        work_items = [(strat, params) for strat in run_strats]
        for strat, result in executor.map(_gather_for_strat, work_items):
            data[strat] = result
    d = data[run_strats[0]]

    fig, ax = plt.subplots(figsize=(4, 2.25))
    lines = []
    for k, strat in enumerate(run_strats):
        line, _ = plot_rew(strat, ax, color=colors[k], stack=False)
        lines.append(line)
    ax.set_ylabel("average reward")
    ax.set_xlabel("Episodes")
    fig.tight_layout()
    fig.savefig("figure.pdf", bbox_inches="tight")
    fig.savefig("figure.svg", bbox_inches="tight")
    fig.savefig("figure.png", bbox_inches="tight")
    fig_legend = plt.figure()
    fig_legend.legend(
        handles=lines,
        labels=labels,
        loc="center",
        frameon=True,
    )
    fig_legend.tight_layout()
    fig_legend.savefig("legend.pdf", bbox_inches="tight")
    fig_legend.savefig("legend.png", bbox_inches="tight")
    fig_legend.savefig("legend.svg", bbox_inches="tight")

    breakpoint()
    sys.exit()


if __name__ == "__main__":
    main()
