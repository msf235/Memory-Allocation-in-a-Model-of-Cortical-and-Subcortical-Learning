import copy
import hashlib
import itertools
import random
from collections import deque
from dataclasses import dataclass
from heapq import nlargest
from typing import Any, Callable, List, Optional, Tuple

import gymnasium as gym
import numpy as np

from decomp_rl.data import types
from decomp_rl.environment import discrete_navigation as dn
from decomp_rl.environment import markov_decision as md
from decomp_rl.policy import base
from decomp_rl.policy_evaluation import dynamic_programming as dp
from decomp_rl.policy_evaluation import temporal_difference
from decomp_rl.policy_update import discrete_greedy as dg
from decomp_rl.util import policy as policy_util
from decomp_rl.util import rollout
from decomp_rl.util import spaces as spaces_util
from decomp_rl.util import util

Region = spaces_util.Region
Position = spaces_util.Position


def format_value(value):
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def param_dict_to_str(pdict):
    str_list = []
    for key, val in pdict.items():
        str_list.append(str(key) + "_" + format_value(val))
    return "".join(str_list)


def iter_dict_combinations(d):
    keys = list(d)
    for vals in itertools.product(*(d[k] for k in keys)):
        yield dict(zip(keys, vals))


def list_of_dicts_to_dict_of_lists(dict_list, to_numpy=False):
    out = {k: [d[k] for d in dict_list] for k in dict_list[0]}
    if to_numpy:
        out = {k: np.array(v) for k, v in out.items()}
    return out


def make_rng(seed_base: int, role: str) -> random.Random:
    h = hashlib.blake2b(f"{seed_base}|{role}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(h, "little"))


def compute_true_leaf_counts(transition_probabilities, root):
    tp = transition_probabilities
    memo = {}

    def dfs(state):
        if state in memo:
            return memo[state]
        act_dict = tp.get(state, {})
        if not act_dict:
            memo[state] = 1
            return memo[state]
        children = set()
        for nexts in act_dict.values():
            children.update(nexts.keys())
        if not children:
            memo[state] = 1
        else:
            memo[state] = sum(dfs(s2) for s2 in children)
        return memo[state]

    dfs(root)
    return memo


def compute_depths(transition_probabilities, root):
    tp = transition_probabilities
    depths = {root: 0}
    queue = [root]
    while queue:
        state = queue.pop(0)
        act_dict = tp.get(state, {})
        children = set()
        for nexts in act_dict.values():
            children.update(nexts.keys())
        for child in children:
            if child not in depths:
                depths[child] = depths[state] + 1
                queue.append(child)
    return depths


def merge_q_with_model(policy, model_q, fallback_q, model_probs):
    merged = {}
    for state, act_probs in policy.items():
        merged[state] = {}
        model_state = model_probs.get(state, {})
        for act in act_probs:
            if model_state.get(act):
                merged[state][act] = model_q.get(state, {}).get(act, 0.0)
            else:
                merged[state][act] = fallback_q[state][act]
    return merged


def update_rewarded_vec(rewarded_vec, new_traj):
    rew_bool = sum(new_traj.rews) > 0
    goal_state = new_traj.obs[-1]
    if not rew_bool:
        return
    if goal_state.startswith("G"):
        idx = int(goal_state[1:]) - 1
        if 0 <= idx < len(rewarded_vec):
            rewarded_vec[idx] = True


# def get_category_phase1(tran, rewarded_vec):
#     if tran[3] == "G1" and rewarded_vec[0]:
#         return 0
#     if tran[3] == "G2" and rewarded_vec[1]:  # Optional
#         return 0
#     if (rewarded_vec[0] or rewarded_vec[1]) and tran[3] == "S3":
#         return 1
#     if tran[0] == "S0":
#         return 2
#     return 3
#
#
# def get_category_phase2(tran, rewarded_vec):
#     if tran[3] == "G7" and rewarded_vec[6]:
#         return 0
#     if tran[3] == "G8" and rewarded_vec[7]:  # Optional
#         return 0
#     if (rewarded_vec[6] or rewarded_vec[7]) and tran[3] == "S6":
#         return 1
#     if tran[0] == "S0":
#         return 2
#     return 3


class ImitationWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        demonstration_trajectories=None,
        reward_factor=1.0,
        reward_bias=0.0,
        env_reward_factor=0,
    ):
        """Wrapper for environment which returns rewards for following
        demonstration_trajectories. The base environment reward can
        also be incorporated by using env_reward_factor. The final reward
        adds the demonstration following reward (traj_reward*reward_factor + reward_bias)
        to env_reward*env_reward_factor, where traj_reward is the average reward-per-step
        for the trajectory and env_reward is the reward returned by env.
        """
        if demonstration_trajectories is None:
            self.demonstration_trajectories = []
        else:
            self.demonstration_trajectories = demonstration_trajectories
        super().__init__(env)
        self.rewards = [
            sum(traj.rews) / len(traj.rews) for traj in demonstration_trajectories
        ]
        self.reward_factor = reward_factor
        self.reward_bias = reward_bias
        self.env_reward_factor = env_reward_factor
        # Rebuild transition rewards based on imitation reward
        self.P, self.transition_probabilities, self.transition_rewards = (
            self.env._build_transition_data(self.reward_fn)
        )

    def reward_fn(self, pos, action, next_pos):
        """action not used."""
        env_rew = self.env_reward_factor * self.env.reward_fn(pos, action, next_pos)
        for traj_id, traj in enumerate(self.demonstration_trajectories):
            n_traj = len(traj)
            traj_rew = self.rewards[traj_id]
            for k in range(n_traj - 1):
                if pos == traj.obs[k] and next_pos == traj.obs[k + 1]:
                    return traj_rew * self.reward_factor + self.reward_bias + env_rew
        return env_rew
        # for region in self.goal_regions:
        #     if spaces_util.in_region(tuple(pos), region):
        #         return 0.0  # If already reached goal, no reward
        #     elif spaces_util.in_region(tuple(next_pos), region):
        #         return 1.0  # If first time reach goal, reward
        # # Check for penalties
        # for region in self.penalty_regions:
        #     if spaces_util.in_region(tuple(next_pos), region):
        #         return -1.0

    def step(self, action: dn.Direction):
        pos = self.env.agent_pos
        out = super().step(action)
        new_pos = out[0]
        reward = self.reward_fn(pos, action, new_pos)
        return out[0], reward, out[2], out[3], out[4]

    def add_demonstration_trajectories(self, demonstration_trajectories):
        self.demonstration_trajectories += demonstration_trajectories
        self.rewards += [
            sum(traj.rews) / len(traj.rews) for traj in demonstration_trajectories
        ]


class MyCustomWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        # Modify reward using obs or action if needed
        reward = self.modify_reward(obs, action, reward)
        return obs, reward, terminated, truncated, info

    def modify_reward(self, obs, action, reward):
        # Custom reward logic here
        return reward


class ZeroReward(gym.RewardWrapper):
    def __init__(self, env):
        super().__init__(env)

        def zero_fn(*args, **kwargs):
            return 0.0

        self.action_space_map = env.action_space_map
        self.P, self.transition_probabilities, self.transition_rewards = (
            self.env._build_transition_data(zero_fn)
        )

    def reward(self, reward):
        return 0.0


class KStepsAfterGoal:
    """Instantiates a function that returns true k steps _after_ the goal has been
    reached. Adding these ``extra'' steps is helpful for forming SARSATrajectory.
    """

    def __init__(self, K: int):
        self.cntr = 0
        self.K = K

    def __call__(self, trajectory) -> bool:
        if trajectory.terminal:
            self.cntr += 1
        if self.cntr > self.K:
            self.cntr = 0  # reset
            return False
        return True

    def reset(self):
        self.cntr = 0


class OneStepAfterGoal(KStepsAfterGoal):
    """Instantiates a function that returns true on the step _after_ the goal has been
    reached. Adding this ``extra'' step is helpful for forming SARSATrajectory.
    """

    def __init__(self):
        super().__init__(1)


# class OneStepAfterGoal:
#     """Instantiates a function that returns true on the step _after_ the goal has been
#     reached. Adding this ``extra'' step is helpful for forming SARSATrajectory.
#     """
#
#     def __init__(self):
#         self.done = False
#
#     def __call__(self, trajectory) -> bool:
#         if self.done and trajectory.terminal:
#             return False
#         self.done = trajectory.terminal
#         return True


def on_goal(trajectory) -> bool:
    if trajectory.terminal:
        return False
    return True


class MaxSteps:
    def __init__(self, n_steps):
        self.n_steps = n_steps

    def __call__(self, trajectory):
        if len(trajectory) >= self.n_steps:
            return False
        return True


goal_check = OneStepAfterGoal()


@dataclass
class TaskScores:
    """Keep track of IRR task criteria scores."""

    phase_3_n_steps: Optional[int] = None
    phase_4_rew_per_step: Optional[float] = None
    phase_5_n_steps: Optional[int] = None
    phase_6_rew_per_step: Optional[float] = None
    phase_7_rew_per_step: Optional[float] = None


def select_transitions_to_track(discovery, K: int, rng, currently_tracked=frozenset()):
    """
    currently_tracked: set of (s,a,s2) edges that are already stored/tracked.
    rng must provide rng.random().
    """
    leaf_count = discovery.compute_leaf_counts()
    depth = discovery.compute_depths()

    candidates = []
    for s, outs in discovery.edges_by_state.items():
        ds = depth.get(s, 10**9)
        for a, s2 in outs:
            score = leaf_count.get(s2, 1)
            tracked_flag = 1 if (s, a, s2) in currently_tracked else 0
            rkey = rng.random()
            # sort descending overall; so use -ds for "smaller depth wins"
            candidates.append((score, -ds, tracked_flag, rkey, (s, a, s2)))

    candidates.sort(reverse=True)
    return [t for (_sc, _nds, _tf, _rk, t) in candidates[:K]]


class RewardedLeafSet:
    def __init__(self):
        self.leaves = set()  # states (s') that have produced reward upon entry

    def observe_episode(self, episode):
        for s, a, r, s2, *_rest in episode:
            if r > 0.0:
                self.leaves.add(str(s2))

    def reset(self):
        self.leaves.clear()


class TreeDiscoveryIndex:
    """
    Discovers a tree-like (acyclic) state graph online, but allows multiple
    (s,a)->s' edges into the same s' (i.e., merging is allowed).
    """

    def __init__(self, root="S0"):
        self.root = str(root)
        self.children = util.DefaultDictClean(set)  # s -> {s2,...}
        self.parents_by_state = util.DefaultDictClean(set)  # s2 -> {s,...}
        self.edges_by_state = util.DefaultDictClean(
            set
        )  # s -> {(a,s2),...}  (if you already have this, keep it)

    def observe_edge(self, s, a, s2):
        s, a, s2 = str(s), str(a), str(s2)
        self.edges_by_state[s].add((a, s2))
        self.children[s].add(s2)
        self.parents_by_state[s2].add(s)

    def compute_depths(self):
        # BFS from root using discovered edges
        from collections import deque

        depth = {self.root: 0}
        q = deque([self.root])
        while q:
            s = q.popleft()
            for a, s2 in self.edges_by_state.get(s, ()):
                if s2 not in depth:
                    depth[s2] = depth[s] + 1
                    q.append(s2)
        return depth

    def compute_leaf_counts(self):
        """
        Discovered leaf count: a state is a leaf if it has no discovered children.
        Assumes the discovered graph is acyclic; if not, recursion guard is needed.
        """
        memo = {}

        def dfs(s):
            if s in memo:
                return memo[s]
            kids = list(self.children.get(s, ()))
            if len(kids) == 0:
                memo[s] = 1
            else:
                memo[s] = sum(dfs(k) for k in kids)
            return memo[s]

        # Compute for all nodes reachable from root (optional; safe)
        dfs(self.root)
        return memo


def compute_reward_reachable_states(
    disc_ind: TreeDiscoveryIndex, rewarded_leaves: set[str]
) -> set[str]:
    reachable = set()
    q = deque()

    for leaf in rewarded_leaves:
        if leaf in reachable:
            continue
        reachable.add(leaf)
        q.append(leaf)

    while q:
        s2 = q.popleft()
        for parent in disc_ind.parents_by_state.get(s2, ()):
            if parent not in reachable:
                reachable.add(parent)
                q.append(parent)

    return reachable


def make_get_category_general(disc_ind, rewarded_leaf_set: RewardedLeafSet, root="S0"):
    depth = disc_ind.compute_depths()
    leaf_count = disc_ind.compute_leaf_counts()

    reward_reachable = compute_reward_reachable_states(
        disc_ind, rewarded_leaf_set.leaves
    )

    def cat(edge):  # edge is (s, a, rr, s2)
        s, a, rr, s2 = edge
        s, s2 = str(s), str(s2)

        # cat 0: directly into rewarded leaf
        if s2 in rewarded_leaf_set.leaves:
            return 0

        # cat 1: into a state that can reach reward (discovered)
        if s2 in reward_reachable:
            return 1

        # cat 2: root/near-root bias OR high empowerment
        if depth.get(s, 10**9) <= 0:  # root only; or use <=1, etc.
            return 2

        return 3

    return cat


def make_random_trajs(env, sample_until, num_trajs=10):
    """Generate random trajectories in the environment.
    sample_until should be a function that takes in a trajectory and
    returns False if the episode should be terminated.
    """
    policy = base.get_uniform_tabular_policy(
        env.observation_space, env.action_space_map
    )
    return [
        rollout.generate_trajectory(policy, env, sample_until) for _ in range(num_trajs)
    ]


def apply_first_hit_overrides(
    new_traj,
    *,
    k0: int,
    phase_1: bool,
    tree_depth: int,
    first_hit: int,
):
    if first_hit == 0:
        return new_traj
    if first_hit == 1:  # TODO: remove hard-wiring
        if phase_1:
            if tree_depth == 1:
                traj_info_S1 = dict(
                    obs=["S0", "G1"],
                    rews=[1.0],
                    terminal=True,
                    infos=None,
                )
                traj_info_S2 = dict(
                    obs=["S0", "G2"],
                    rews=[0.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(acts=["a1"], **traj_info_S1)
                if k0 == 1:
                    new_traj = types.TrajectoryWithRew(acts=["a2"], **traj_info_S1)
                if k0 == 2:
                    new_traj = types.TrajectoryWithRew(acts=["a2"], **traj_info_S2)
            if tree_depth == 2:
                traj_info_S1 = dict(
                    obs=["S0", "S1", "G1"],
                    rews=[0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                traj_info_S2 = dict(
                    obs=["S0", "S2", "G3"],
                    rews=[0.0, 0.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a1", "a1"], **traj_info_S1
                    )
                if k0 == 1:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a2", "a1"], **traj_info_S1
                    )
                if k0 == 2:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a2", "a1"], **traj_info_S2
                    )
            if tree_depth == 3:
                traj_info_S1 = dict(
                    obs=["S0", "S1", "S3", "G1"],
                    rews=[0.0, 0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                traj_info_S2 = dict(
                    obs=["S0", "S2", "S6", "G7"],
                    rews=[0.0, 0.0, 0.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a1", "a1", "a1"], **traj_info_S1
                    )
                elif k0 == 1:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a2", "a1", "a1"], **traj_info_S1
                    )
                elif k0 == 2:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a1", "a2", "a1"], **traj_info_S2
                    )
                elif k0 == 3:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a2", "a2", "a1"], **traj_info_S2
                    )
        else:
            if tree_depth == 1:
                traj_info_S1 = dict(
                    obs=["S0", "G2"],
                    rews=[1.0],
                    terminal=True,
                    infos=None,
                )
                traj_info_S2 = dict(
                    obs=["S0", "G1"],
                    rews=[0.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(acts=["a2"], **traj_info_S1)
                if k0 == 1:
                    new_traj = types.TrajectoryWithRew(acts=["a1"], **traj_info_S1)
                if k0 == 2:
                    new_traj = types.TrajectoryWithRew(acts=["a1"], **traj_info_S2)
            if tree_depth == 2:
                traj_info_S1 = dict(
                    obs=["S0", "S1", "G1"],
                    rews=[0.0, 0.0],
                    terminal=True,
                    infos=None,
                )
                traj_info_S2 = dict(
                    obs=["S0", "S2", "G3"],
                    rews=[0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a2", "a1"], **traj_info_S2
                    )
                if k0 == 1:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a1", "a1"], **traj_info_S2
                    )
                if k0 == 2:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a1", "a1"], **traj_info_S1
                    )
            if tree_depth == 3:
                traj_info_S1 = dict(
                    obs=["S0", "S1", "S3", "G1"],
                    rews=[0.0, 0.0, 0.0],
                    terminal=True,
                    infos=None,
                )
                traj_info_S2 = dict(
                    obs=["S0", "S2", "S6", "G7"],
                    rews=[0.0, 0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a2", "a2", "a1"], **traj_info_S2
                    )
                elif k0 == 1:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a1", "a2", "a1"], **traj_info_S2
                    )
                elif k0 == 2:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a2", "a1", "a1"], **traj_info_S1
                    )
                elif k0 == 3:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a1", "a1", "a1"], **traj_info_S1
                    )
    if first_hit == 2:  # TODO: remove hard-wiring
        if phase_1:
            if tree_depth == 1:
                traj_info = dict(
                    obs=["S0", "G1"],
                    rews=[1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(acts=["a1"], **traj_info)
                if k0 == 1:
                    new_traj = types.TrajectoryWithRew(acts=["a1"], **traj_info)
            if tree_depth == 2:
                traj_info = dict(
                    obs=["S0", "S1", "G1"],
                    rews=[0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(acts=["a1", "a1"], **traj_info)
                if k0 == 1:
                    new_traj = types.TrajectoryWithRew(acts=["a2", "a2"], **traj_info)
                # if k0 == 2:
                #     new_traj = types.TrajectoryWithRew(acts=["a1", "a2"], **traj_info)
            if tree_depth == 3:
                traj_info = dict(
                    obs=["S0", "S1", "S3", "G1"],
                    rews=[0.0, 0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a1", "a1", "a1"], **traj_info
                    )
                elif k0 == 1:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a2", "a2", "a1"], **traj_info
                    )
                # elif k0 == 2:
                #     new_traj = types.TrajectoryWithRew(
                #         acts=["a1", "a2", "a1"], **traj_info
                #     )
                # elif k0 == 3:
                #     new_traj = types.TrajectoryWithRew(
                #         acts=["a2", "a2", "a1"], **traj_info
                #     )
        else:
            if tree_depth == 1:
                traj_info = dict(
                    obs=["S0", "G2"],
                    rews=[1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(acts=["a2"], **traj_info)
                if k0 == 1:
                    new_traj = types.TrajectoryWithRew(acts=["a1"], **traj_info)
            if tree_depth == 2:
                traj_info = dict(
                    obs=["S0", "S2", "G3"],
                    rews=[0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(acts=["a2", "a2"], **traj_info)
                if k0 == 1:
                    new_traj = types.TrajectoryWithRew(acts=["a1", "a1"], **traj_info)
            if tree_depth == 3:
                traj_info = dict(
                    obs=["S0", "S2", "S6", "G7"],
                    rews=[0.0, 0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 == 0:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a2", "a2", "a1"], **traj_info
                    )
                elif k0 == 1:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a1", "a1", "a1"], **traj_info
                    )
                # elif k0 == 2:
                #     new_traj = types.TrajectoryWithRew(
                #         acts=["a2", "a1", "a1"], **traj_info
                #     )
                # elif k0 == 3:
                #     new_traj = types.TrajectoryWithRew(
                #         acts=["a1", "a1", "a1"], **traj_info
                #     )
    if first_hit == 2:  # TODO: remove hard-wiring
        if phase_1:
            if tree_depth == 1:
                traj_info = dict(
                    obs=["S0", "G1"],
                    rews=[1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 <= 1:
                    new_traj = types.TrajectoryWithRew(acts=["a1"], **traj_info)
            if tree_depth == 2:
                traj_info = dict(
                    obs=["S0", "S1", "G1"],
                    rews=[0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 <= 1:
                    new_traj = types.TrajectoryWithRew(acts=["a1", "a1"], **traj_info)
                # if k0 == 2:
                #     new_traj = types.TrajectoryWithRew(acts=["a1", "a2"], **traj_info)
            if tree_depth == 3:
                traj_info = dict(
                    obs=["S0", "S1", "S3", "G1"],
                    rews=[0.0, 0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 <= 1:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a1", "a1", "a1"], **traj_info
                    )
                # elif k0 == 2:
                #     new_traj = types.TrajectoryWithRew(
                #         acts=["a1", "a2", "a1"], **traj_info
                #     )
                # elif k0 == 3:
                #     new_traj = types.TrajectoryWithRew(
                #         acts=["a2", "a2", "a1"], **traj_info
                #     )
        else:
            if tree_depth == 1:
                traj_info = dict(
                    obs=["S0", "G2"],
                    rews=[1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 <= 1:
                    new_traj = types.TrajectoryWithRew(acts=["a2"], **traj_info)
            if tree_depth == 2:
                traj_info = dict(
                    obs=["S0", "S2", "G3"],
                    rews=[0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 <= 1:
                    new_traj = types.TrajectoryWithRew(acts=["a2", "a1"], **traj_info)
            if tree_depth == 3:
                traj_info = dict(
                    obs=["S0", "S2", "S6", "G7"],
                    rews=[0.0, 0.0, 1.0],
                    terminal=True,
                    infos=None,
                )
                if k0 <= 1:
                    new_traj = types.TrajectoryWithRew(
                        acts=["a2", "a2", "a1"], **traj_info
                    )
                # elif k0 == 2:
                #     new_traj = types.TrajectoryWithRew(
                #         acts=["a2", "a1", "a1"], **traj_info
                #     )
                # elif k0 == 3:
                #     new_traj = types.TrajectoryWithRew(
                #         acts=["a1", "a1", "a1"], **traj_info
                #     )
    return new_traj


def dp_policy_eval(policy, tp, tr, n_sweeps=20):
    """Very simple -- no intermediate policy improvement, just random policy evaluation
    to estimate value function."""
    V = util.DefaultDictClean(int)
    for _ in range(n_sweeps):
        V = dp.dp_policy_evaluation_sweep(V, policy, tp, tr)
    return V


def make_value_mat(Vfun, width=11, height=11):
    if isinstance(Vfun, dict):

        def call_fun(state):
            return Vfun[state]

    else:

        def call_fun(state):
            return Vfun(state).item()

    Vtab_m = np.zeros((height, width))
    for x in range(width):
        for y in range(height):
            state = Position(x, y)
            Vtab_m[y, x] = call_fun(state)
    return Vtab_m


def get_episode_vals(episode, feat_map=None, action_map=None):
    if feat_map is None:
        feat_map = lambda x: x
    if action_map is None:
        action_map = lambda x: x

    s_list = []
    a_list = []
    s_next_list = []
    r_list = []

    for item in episode:
        s = feat_map(item["obs"])
        s_next = feat_map(item["next_obs"])
        # a = action_map[item["acts"]]
        r = item["rews"]

        s_list.append(s)
        # a_list.append(a)
        s_next_list.append(s_next)
        r_list.append(r)

    return {
        "s": jnp.stack(s_list),
        # "a": jnp.array(a_list),
        "s_next": jnp.stack(s_next_list),
        "r": jnp.array(r_list),
    }


def get_episode_vals2(episode, feat_map=None):
    if feat_map is None:
        feat_map = lambda x: x
    vals = []
    for item in episode:
        item_vals = []
        for key, val in item.items():
            # print(key, val)
            if key in ["obs", "next_obs"]:
                item_vals.append(feat_map(val))
            elif key == "acts":
                # item_vals.append(action_map[val])
                pass
            elif key not in ["infos", "dones"]:
                item_vals.append(val)
        vals.append(item_vals)
    return vals


def get_episode_vals3(trans: types.SARSATransitions):
    return list(
        zip(
            trans.obs,
            trans.acts,
            trans.rews,
            trans.next_obs,
            trans.next_acts,
            trans.dones,
        )
    )


def make_expert_policy(env):
    """Very simple -- no intermediate policy improvement, just random policy evaluation
    to estimate value function, and then update policy according to this value function
    at the end."""
    policy = base.get_uniform_tabular_policy(
        env.observation_space, env.action_space_map
    )
    tp = env.transition_probabilities
    tr = env.transition_rewards
    V = dp_policy_eval(policy, tp, tr)

    expert_policy = dg.get_greedy_policy(V, tp, tr)
    # Vr = np.flipud(np.array(list(V.values())).reshape((11, 11)))
    # plt.imshow(Vr)
    # plt.show()
    return expert_policy


def make_expert_traj(env, n_trajs=1, sample_until=goal_check):
    policy = make_expert_policy(env)
    return [
        rollout.generate_trajectory(policy, env, sample_until) for _ in range(n_trajs)
    ]


class TabularImitationPolicy:
    def __init__(self, env):
        self.env = env
        # {state_1: {action: ({state_2: [count, reward]}, [count2])}}
        self.recorded_trans = util.DefaultDictClean(
            lambda: util.DefaultDictClean(
                lambda: util.DefaultDictClean(lambda: [0, None, 0])
            )
        )

    # def __call__(self, state_tuple) -> dict:
    #     """state_tuple should include s_t and s_{t+1} of the demonstrator, (s_t, s_{t+1})"""
    #     st, stp1 = state_tuple
    #     permitted_acts = self.env._get_valid_actions(st)
    #     act_counts = {act: 0 for act in permitted_acts}
    #     total = 0
    #     for act in permitted_acts:
    #         state2_dict = self.recorded_trans[st][act]
    #         count, _, count2 = state2_dict.get(stp1, [0, None, 0])
    #         act_counts[act] = count
    #         total += count
    #     if total > 0:
    #         return {
    #             act: act_counts[act] / total
    #             for act in permitted_acts
    #             if act_counts[act] > 0
    #         }

    def extend(self, trans):
        for tran in trans:
            st = tran["obs"]
            stp1 = tran["next_obs"]
            act = tran["acts"]
            reward = tran["rews"]
            state2_dict = self.recorded_trans[st][act]
            # Update (st, act) count
            # count2[0] += 1
            # Update (st, act, stp1) count and reward
            # state2_dict[stp1][0] += 1
            # Increment all next state's records of attempted action
            state2_dict[stp1][0] += 1
            state2_dict[stp1][1] = reward
            for next_state, vals in state2_dict.items():
                vals[2] += 1
        cleanup_empty_inplace(self.recorded_trans)

    def extend_single(self, item):
        st = item[0]
        act = item[1]
        stp1 = item[3]
        reward = item[2]
        state2_dict = self.recorded_trans[st][act]
        state2_dict[stp1][0] += 1
        state2_dict[stp1][1] = reward
        for next_state, vals in state2_dict.items():
            vals[2] += 1
        cleanup_empty_inplace(self.recorded_trans)

    def update_existing(self, trans):
        for tran in trans:
            st = tran["obs"]
            stp1 = tran["next_obs"]
            act = tran["acts"]
            reward = tran["rews"]
            if st in self.recorded_trans:
                if act in self.recorded_trans[st]:
                    state2_dict = self.recorded_trans[st][act]
                    if stp1 in state2_dict:
                        state2_dict[stp1][0] += 1
                        state2_dict[stp1][1] = reward
                    for next_state, vals in state2_dict.items():
                        vals[2] += 1
        cleanup_empty_inplace(self.recorded_trans)

    def update_existing_single(self, item):
        st = item[0]
        act = item[1]
        stp1 = item[3]
        reward = item[2]
        if st in self.recorded_trans:
            if act in self.recorded_trans[st]:
                state2_dict = self.recorded_trans[st][act]
                if stp1 in state2_dict:
                    state2_dict[stp1][0] += 1
                    state2_dict[stp1][1] = reward
                for next_state, vals in state2_dict.items():
                    vals[2] += 1
        cleanup_empty_inplace(self.recorded_trans)

    def export_trans(self):
        """
        Converts a nested dict of the form:
          {
            state: {
              action: ( { next_state: [count, reward, count2], ... }),
              ...
            },
            ...
          }
        into a flat list of (state, action, reward, next_state, count, count2).

        Notes:
        - The [count, reward, count2] list may be [int, float, int] (in that order).
        """
        out = []
        for state, actions in self.recorded_trans.items():
            for action, trans_dict in actions.items():
                if not isinstance(trans_dict, dict):
                    raise ValueError(
                        f"Element must be a dict for {state}->{action}, got: {type(trans_dict)}"
                    )
                for next_state, data in trans_dict.items():
                    count = int(data[0])
                    reward = float(data[1])
                    count2 = int(data[2])
                    out.append((state, action, reward, next_state, count, count2))
        return out


# def _get_category_not_rewarded(tran):
#     if tran[0] == "S0":
#         return 2
#     return 3
#
#
# def _get_category_phase2_rewarded(tran):
#     if tran[3] == "G3":
#         return 0
#     elif tran[3] == "G4":  # Optional
#         return 2
#     elif tran[3] == "S2":
#         return 1
#     elif tran[0] == "S0":
#         return 2
#     return 3


# def get_category_phase2(tran, prev_rewarded):
#     if prev_rewarded:
#         return _get_category_phase2_rewarded(tran)
#     return _get_category_not_rewarded(tran)


# def _get_category_phase1_rewarded(tran):
#     if tran[3] == "G1":
#         return 0
#     elif tran[3] == "G2":  # Optional
#         return 2
#     elif tran[3] == "S1":
#         return 1
#     elif tran[0] == "S0":
#         return 2
#     return 3


# def get_category_phase1(tran, prev_rewarded):
#     if prev_rewarded:
#         return _get_category_phase1_rewarded(tran)
#     return _get_category_not_rewarded(tran)


#
# def _cleanup_empty(nd, s, a):
#     acts = nd.get(s)
#     if not acts:
#         return
#     tdict = acts.get(a)
#     if tdict is None:
#         return
#     if not tdict:
#         acts.pop(a, None)
#     if not acts:
#         nd.pop(s, None)


def cleanup_empty_inplace(obj):
    if not hasattr(obj, "items"):
        return
    keys_to_remove = []
    for k, v in obj.items():
        if hasattr(v, "items"):
            cleanup_empty_inplace(v)
            if isinstance(v, dict) and not v:
                keys_to_remove.append(k)
    for k in keys_to_remove:
        del obj[k]


def cleanup_empty(d):
    def _prune(obj):
        if not hasattr(obj, "items"):
            return obj
        cleaned = {}
        for k, v in obj.items():
            v_clean = _prune(v)
            if isinstance(v_clean, dict) and not v_clean:
                continue
            cleaned[k] = v_clean
        return cleaned

    return _prune(copy.deepcopy(d))


# def cleanup_empty(inp_dict):
#     inp_dict_cp = copy.deepcopy(inp_dict)
#     for key in inp_dict_cp.keys():
#         act_dict_cp = inp_dict_cp[key]
#         if len(act_dict_cp) == 0:
#             del inp_dict[key]
#         else:
#             for act in act_dict_cp.keys():
#                 s2_dict = act_dict_cp[act]
#                 if len(s2_dict) == 0:
#                     del inp_dict[key][act]


#     for s, a, r, s_next, a_next, done in episode:
def make_episodes(obs, acts, rews):
    # dtype = obs.dtype
    # size = (obs.shape[0]-1, 5)
    # episodes = np.empty(size, dtype=dtype)
    is_np = isinstance(obs, np.ndarray)
    episodes = []
    for k in range(len(obs)):
        ob = obs[k]
        act = acts[k]
        rew = rews[k]
        episode = []
        for k2 in range(len(act)):
            done = k2 == len(act) - 1
            if done:
                act_f = None
            else:
                if is_np:
                    act_f = act[k2 + 1].item()
                else:
                    act_f = act[k2 + 1]
            if is_np:
                episode.append(
                    [
                        ob[k2].item(),
                        act[k2].item(),
                        rew[k2].item(),
                        ob[k2 + 1].item(),
                        act_f,
                        done,
                    ]
                )
            else:
                episode.append([ob[k2], act[k2], rew[k2], ob[k2 + 1], act_f, done])
        # episodes[k] = episode
        episodes.append(episode)
    return episodes


# def make_trajs(obs, acts):
#     dtype = obs.dtype
#     size = (obs.shape[0], obs.shape[1] + acts.shape[1])
#     trajs = np.empty(size, dtype=dtype)
#     for k in range(len(obs)):
#         ob = obs[k]
#         act = acts[k]
#         traj = []
#         for k2 in range(len(act)):
#             traj.extend([ob[k2], act[k2]])
#         traj.append(ob[-1])
#         trajs[k] = traj
#         # trajs.append(traj)
#     return trajs


MEM_SENSITIVE_STRATS = {
    "maxempower",
    "maxreward",
}
NON_MEM_STRATS = {"dynamic-programming", "model-free", "learned-dynamic-programming"}

def is_mem_sensitive(strat):
    for mem_strat in MEM_SENSITIVE_STRATS:
        if strat in mem_strat or mem_strat in strat:
            return True
    return False


def split_strat_mem_params(params, axis_vals):
    # TODO: what about empty list case for strat?
    mem_sens_axis_vals = copy.deepcopy(axis_vals)
    non_mem_sens_axis_vals = copy.deepcopy(axis_vals)
    mem_sens_params = copy.deepcopy(params)
    non_mem_sens_params = copy.deepcopy(params)
    if "mem_capacity" in non_mem_sens_axis_vals:
        non_mem_sens_axis_vals["mem_capacity"] = [0]
    # non_mem_sens_params["Qdiff_type"] = None
    if "strat" in axis_vals:
        strats = axis_vals["strat"]
        mem_sens_axis_vals["strat"] = [x for x in strats if is_mem_sensitive(x)]
        non_mem_sens_axis_vals["strat"] = [x for x in strats if x in NON_MEM_STRATS]
        # non_mem_sens_vals["score_mode"] = [None]
        # non_mem_sens_vals["mb_q_step_size"] = [None]
        # non_mem_sens_vals["hybrid_conservative_override"] = [None]
        # non_mem_sens_vals["hybrid_stitching"] = [None]
        # non_mem_sens_vals["hybrid_override_margin"] = [None]
    else:
        raise AttributeError
    return (
        mem_sens_params,
        mem_sens_axis_vals,
        non_mem_sens_params,
        non_mem_sens_axis_vals,
    )


# This implementation puts mem_capacity in params if it is a singleton. This is ideal, but requires modifying chunk-cache
# def split_strat_mem_params(params, axis_vals):
#     # TODO: what about empty list case for strat?
#     mem_sens_axis_vals = copy.deepcopy(axis_vals)
#     non_mem_sens_axis_vals = copy.deepcopy(axis_vals)
#     mem_sens_params = copy.deepcopy(params)
#     non_mem_sens_params = copy.deepcopy(params)
#     if "mem_capacity" in non_mem_sens_axis_vals:
#         del non_mem_sens_axis_vals["mem_capacity"]
#     if "Qdiff_type" in non_mem_sens_axis_vals:
#         del non_mem_sens_axis_vals["Qdiff_type"]
#     non_mem_sens_params["mem_capacity"] = None
#     non_mem_sens_params["Qdiff_type"] = None
#     if "strat" in axis_vals:
#         strats = axis_vals["strat"]
#         mem_sens_axis_vals["strat"] = [x for x in strats if x in MEM_SENSITIVE_STRATS]
#         non_mem_sens_axis_vals["strat"] = [x for x in strats if x in NON_MEM_STRATS]
#         # non_mem_sens_vals["score_mode"] = [None]
#         # non_mem_sens_vals["mb_q_step_size"] = [None]
#         # non_mem_sens_vals["hybrid_conservative_override"] = [None]
#         # non_mem_sens_vals["hybrid_stitching"] = [None]
#         # non_mem_sens_vals["hybrid_override_margin"] = [None]
#     else:
#         raise AttributeError
#     return (
#         mem_sens_params,
#         mem_sens_axis_vals,
#         non_mem_sens_params,
#         non_mem_sens_axis_vals,
#     )


def flatten_dict(inp_dict):
    """inp_dict should have form like ~ {'s': {'a': 'ns'}}"""
    all_edges = []
    for ss, acts in inp_dict.items():
        for aa, tdict in acts.items():
            for nss in tdict:
                all_edges.append((ss, aa, nss))
    return all_edges

def nested_dict_to_flat_dict(nested_dict, str_cast=True):
    flat_dict = {}
    for key1, inner_dict in nested_dict.items():
        for key2, value in inner_dict.items():
            if str_cast:
                flat_dict[str((key1, key2)).replace("'", "")] = value
            else:
                flat_dict[(key1, key2)] = value
    return flat_dict


def upsert_score_priority(
    world_model,
    item,
    K,
    score_fn=None,
    score_fn_kwargs=None,
):
    if score_fn is None:
        raise ValueError("score_fn must be provided")
    if score_fn_kwargs is None:
        score_fn_kwargs = {}
    nested = world_model.recorded_trans

    def _total_size():
        return len(world_model.export_trans())

    if K <= 0:
        nested.clear()
        return

    s, a, r, ns = item

    if ns in nested.get(s, {}).get(a, {}):
        world_model.update_existing_single(item)
        return

    world_model.extend_single(item)

    all_edges = flatten_dict(nested)

    while _total_size() > K:
        scores = score_fn(all_edges, score_fn_kwargs)
        # scores = {edge: score_fn(edge) for edge in all_edges}
        edges_sorted = [e for _, e in sorted(zip(scores, all_edges), reverse=True)]
        scores_sorted = [s for s, _ in sorted(zip(scores, all_edges), reverse=True)]
        # print("edges_sorted", edges_sorted)
        # print("scores_sorted", scores_sorted)
        # breakpoint()

        victim = edges_sorted[-1]
        # if victim == ("S0", "a2", "S1"):
        #     breakpoint()
        #     scores = score_fn(all_edges)
        # def score_fn(edge):
        #     return scores[edge]

        # victim = min(all_edges, key=score_fn)
        ss, aa, nss = victim
        tdict = nested.get(ss, {}).get(aa, {})
        tdict.pop(nss, None)
        if nss in tdict:  # TODO: remove?
            tdict.pop(nss, None)
            _cleanup_empty(nested, ss, aa)
        else:
            break

    # scores = {edge: score_fn(edge) for edge in all_edges}
    # victims = [edge for edge in all_edges if score_fn(edge) == -1]
    # for victim in victims:
    #     ss, aa, nss = victim
    #     tdict = nested.get(ss, {}).get(aa, {})
    #     tdict.pop(nss, None)
    #     if nss in tdict:  # TODO: remove?
    #         tdict.pop(nss, None)
    #         _cleanup_empty(nested, ss, aa)
    cleanup_empty_inplace(nested)


def upsert_prioritized_nested_priority(
    world_model,
    item,
    K,
    rng,
    currently_tracked=frozenset(),
    rewarded_edges=frozenset(),
    score_fn=None,
    priority_order=("rewarded", "score", "tracked"),
):
    """
    Prioritized insertion with eviction based on custom priorities.

    Priority order (higher is kept):
      1) present in rewarded_edges
      2) score_fn(next_state)
      3) already in currently_tracked
      4) random
    """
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

        def key(edge):
            ss, aa, nss = edge
            rnd_val = rng.random()
            values = {
                "rewarded": 1 if (ss, aa, nss) in rewarded_edges else 0,
                "score": score_fn(nss),
                "tracked": 1 if (ss, aa, nss) in currently_tracked else 0,
                "random": rnd_val,
            }
            key_vals = [values[name] for name in priority_order if name in values]
            if "random" not in priority_order:
                key_vals.append(rnd_val)
            return tuple(key_vals)

        all_edges = []
        for ss, acts in nested.items():
            for aa, tdict in acts.items():
                for nss in tdict:
                    all_edges.append((ss, aa, nss))

        if not all_edges:
            break

        scores = {edge: key(edge) for edge in all_edges}

        def score_fn(edge):
            return scores[edge]

        victim = min(all_edges, key=score_fn)
        # breakpoint()
        ss, aa, nss = victim
        tdict = nested.get(ss, {}).get(aa, {})
        if nss in tdict:
            tdict.pop(nss, None)
            _cleanup_empty(nested, ss, aa)
        else:
            break


def upsert_prioritized_nested(
    world_model,
    item: Tuple[str, str, float, str],  # (state, action, reward, next_state)
    get_category,
    K: int,
) -> None:
    """
    Maintains a nested transition dict with total capacity K (over *all* transitions).
    Priority: smaller number = higher priority (0 highest, 3 lowest).

    Steps:
      1) If (state, action, next_state) exists, call world_model.update_existing_single(item) and return.
      2) Else, insert via world_model.extend_single(item).
      3) If total transitions > K, evict from the lowest priority present (3 → 2 → 1 → 0),
         removing the first encountered (oldest) within that priority.

    Structure assumed:
      world_model.recorded_trans:
        { state: { action: ( { next_state: [count, reward] }, discard_list ) } }
    """
    nested = world_model.recorded_trans

    def _total_size() -> int:
        return len(world_model.export_trans())

    def _get_existing_entry(nd, s: str, a: str, ns: str) -> List[Any] | None:
        actions = nd.get(s)
        if not actions:
            return None
        payload = actions.get(a)
        if not payload:
            return None
        tdict = payload
        return tdict.get(ns)

    def _cleanup_empty(nd, s: str, a: str) -> None:
        """Remove empty action/state containers to keep structure tidy."""
        acts = nd.get(s)
        if not acts:
            return
        payload = acts.get(a)
        if not payload:
            return
        tdict = payload
        if not tdict:
            acts.pop(a, None)
        if not acts:  # no actions left for state
            nd.pop(s, None)

    # Capacity guard
    if K <= 0:
        nested.clear()
        return

    state, action, reward, next_state = item

    # 1) Update if transition exists
    existing = _get_existing_entry(nested, state, action, next_state)
    if existing is not None:
        world_model.update_existing_single(item)
        return

    # 2) Insert via user-provided method
    world_model.extend_single(item)

    # 3) Evict while over capacity (robust if inserts add >1 edge)
    while _total_size() > K:
        # Build candidates by priority 0..3
        by_cat = {0: [], 1: [], 2: [], 3: []}

        for s, acts in nested.items():
            for a, tdict in acts.items():
                for ns, lr in tdict.items():
                    # Expect lr == [count, reward, count2]
                    # if not (isinstance(lr, list) and len(lr) >= 2):
                    #     continue
                    r = float(lr[1])
                    cat = get_category((s, a, r, ns))
                    # Clamp to 0..3; anything outside becomes lowest priority
                    if not isinstance(cat, int) or not (0 <= cat <= 3):
                        cat = 3
                    by_cat[cat].append((s, a, ns))

        evicted = False
        # Evict from lowest priority present: 3 → 2 → 1 → 0
        for evict_cat in (3, 2, 1, 0):
            lst = by_cat.get(evict_cat, [])
            if lst:
                s, a, ns = lst[0]  # oldest in that priority
                actions = nested.get(s, {})
                if a in actions:
                    tdict = actions[a]
                    if ns in tdict:
                        tdict.pop(ns, None)
                        _cleanup_empty(nested, s, a)
                        evicted = True
                        break

        if not evicted:
            # Fallback: remove any one edge to avoid infinite loop
            removed = False
            for s, acts in list(nested.items()):
                for a, tdict in list(acts.items()):
                    if tdict:
                        ns = next(iter(tdict.keys()))
                        tdict.pop(ns, None)
                        _cleanup_empty(nested, s, a)
                        removed = True
                        break
                if removed:
                    break
            if not removed:
                break


def upsert_prioritized(
    world_model,
    item: Any,
    get_category: Callable[[Any], int],
    K: int,
):
    """
    Maintains `lst` (max length K) with items categorized by get_category(item) in {0,1,2}.
    Priority: 0 > 1 > 2 (0 is most important).

    Behavior:
      1) If `item` is already in `lst`, call its `update(item)` method and return.
      2) Otherwise, compute category and append the item.
      3) If len(lst) > K, remove one item belonging to the least-priority category
         present (prefer removing the *oldest* item in that category).

    Note: Assumes equality (`==`) determines “already in list.”
          Expects existing_item.update(new_item) to exist (you said you’ll define it).
    """
    # 1) If present, update & return
    for existing in lst:
        if existing == item:
            # You said you'll define the update method; we call it with the new item.
            # Adjust if your signature differs (e.g., `existing.update()`).
            # if hasattr(existing, "update"):
            #     existing.update(item)
            world_model.update_existing(item)
            return

    # Edge case: non-positive capacity → keep list empty
    if K <= 0:
        lst.clear()
        return

    # 2) Get category (validate) and 3) Add the item
    cat = get_category(item)
    if cat not in (0, 1, 2):
        raise ValueError(f"get_category(item) must be 0, 1, or 2. Got: {cat}")
    # Optionally store category on the item if your type supports it
    # (commented out to keep generic)
    # setattr(item, "_category", cat)
    lst.append(item)

    # 4) If too long, remove one item from the least-priority category present
    if len(lst) > K:
        # Determine which category to evict (2 first, then 1, then 0)
        # We’ll remove the *oldest* (lowest index) within that category.
        # Build a mapping: category -> first index in list
        first_index_by_cat = {0: None, 1: None, 2: None}
        for idx, it in enumerate(lst):
            c = get_category(it)
            if c not in (0, 1, 2):
                raise ValueError(
                    f"get_category returned invalid category for list item: {c}"
                )
            if first_index_by_cat[c] is None:
                first_index_by_cat[c] = idx

        # Choose lowest-priority category that exists
        for evict_cat in (2, 1, 0):
            idx = first_index_by_cat[evict_cat]
            if idx is not None:
                # Remove that item
                lst.pop(idx)
                break


# class TabularImitationPolicy:
#     def __init__(self, env):
#         # Need to format into {(st, stp1): at}
#         self.env = env
#         # self.recorded_trans = set()
#         self.recorded_trans = DefaultDictClean(
#             lambda: [0, None]
#         )  # {(st, stp1, act): [count, reward]}
#
#     def __call__(self, state_tuple) -> dict[Any, float]:
#         """state_tuple should include s_t and s_{t+1} of the demonstrator, (s_t, s_{t+1})"""
#         st, stp1 = state_tuple
#         permitted_acts = self.env._get_valid_actions(st)
#         act_counts = {act: 0 for act in permitted_acts}
#         # rewards = {act: None for act in permitted_acts}
#         total = 0
#         for act in permitted_acts:
#             count, reward = self.recorded_trans.get((st, stp1, act), [0, None])
#             act_counts[act] = count
#             # rewards[act] = reward
#             total += count
#         if total > 0:
#             return {
#                 act: act_counts[act] / total
#                 for act in permitted_acts
#                 if act_counts[act] > 0
#             }
#
#     def extend(self, trans: types.Transitions):
#         for tran in trans:
#             key = (tran["obs"], tran["next_obs"], tran["acts"])
#             reward = tran["rews"]
#             # if self.recorded_trans[key][1] is None:
#             self.recorded_trans[key][1] = reward
#             self.recorded_trans[key][0] += 1
#
#     def update_existing(self, trans: types.Transitions):
#         for tran in trans:
#             key = (tran["obs"], tran["next_obs"], tran["acts"])
#             reward = tran["rews"]
#             # if self.recorded_trans[key][1] is None:
#             if key in self.recorded_trans:
#                 self.recorded_trans[key][1] = reward
#                 self.recorded_trans[key][0] += 1


def upsert_and_keep_topk(items, item, score, k=3):
    """
    items: dict[str, tuple[float,int]] mapping item -> (average_score, count)
    item:  str (the item key)
    score: float (new score to incorporate)
    k:     int (how many top items to keep)

    returns: dict in the same format, trimmed to top-k by average_score
    """
    if k <= 0:
        return {}
    items = copy.deepcopy(items)

    n, avg = items.get(item, (0, 0.0))
    new_n = n + 1
    new_avg = (avg * n + score) / new_n
    items[item] = (new_n, new_avg)

    # keep only top-k by average score
    topk = nlargest(k, items.items(), key=lambda kv: kv[1][0])
    return dict(topk)


def upsert_trans_and_keep_topk(items, state, action, next_state, reward, k=3):
    """
    items: dict[str, tuple[float,int]] mapping item -> (average_score, count)
    item:  str (the item key)
    score: float (new score to incorporate)
    k:     int (how many top items to keep)

    returns: dict in the same format, trimmed to top-k by average_score
    """
    if k <= 0:
        return {}
    items = copy.deepcopy(items)
    item_key = (state, action)
    if item_key not in items:
        items[item_key] = (1, (next_state, 1, reward))
        return items

    n_attempt, next_states = items[item_key]
    n_succ, ravg = next_states.get(next_state, (0, 0.0))

    new_n_succ = n_succ + 1
    new_avg = (ravg * n_succ + reward) / new_n_succ
    next_states[next_state] = (new_n_succ, new_avg)
    items[item_key] = (n_attempt + 1, next_states)

    # keep only top-k by average score
    # topk = nlargest(k, items.items(), key=lambda kv: kv[1][0])
    # return dict(topk)
    return items


def build_nested_transition_dict2(recorded_trans, transition_probabilities):
    """
    Builds a nested dictionary:
    nested[state][action][next_state] = probability
    from recorded_trans, which is a nested dict:
    {state: {action: ({next_state: [count, reward]}, [count2])}}
    Ensures probabilities sum to 1 for each (state, action).
    """
    nested = {}
    for state, actions in transition_probabilities.items():
        nested[state] = {}
        for action, next_states in actions.items():
            # Gather counts for all possible next_states
            next_state_counts = {}
            total = 0
            if state in recorded_trans and action in recorded_trans[state]:
                next_state_dict, _ = recorded_trans[state][action]
                for ns in next_states:
                    count = next_state_dict.get(ns, [0, None])[0]
                    next_state_counts[ns] = count
                    total += count
            else:
                for ns in next_states:
                    next_state_counts[ns] = 0
            # Normalize so probabilities sum to 1 (if total > 0)
            nested[state][action] = {}
            if total > 0:
                for ns in next_states:
                    nested[state][action][ns] = next_state_counts[ns] / total
            else:
                for ns in next_states:
                    nested[state][action][ns] = 0.0
    return nested


def build_nested_transition_dict(
    recorded_trans,
    *,
    pseudo_success_weight: float = 0.0,
    pseudo_fail_weight: float = 0.0,
):
    """
    Builds a nested dictionary:
    nested[state][action][next_state] = probability
    from recorded_trans, which is a nested dict:
    {state: {action: ({next_state: [count, reward]}, [count2])}}

    """
    if pseudo_success_weight < 0:
        raise ValueError("pseudo_success_weight must be non-negative")
    if pseudo_fail_weight < 0:
        raise ValueError("pseudo_fail_weight must be non-negative")

    nested = {}
    for state, actions in recorded_trans.items():
        nested[state] = {}
        for action, next_state_dict in actions.items():
            p_state_action = {}
            nested[state][action] = p_state_action

            sum_prob = 0
            for next_state, (count, _, count2) in next_state_dict.items():
                denom = pseudo_success_weight + pseudo_fail_weight + count2
                numer = pseudo_success_weight + count
                if denom > 0:
                    p_next_state = numer / denom
                else:
                    p_next_state = 0
                p_state_action[next_state] = p_next_state
                sum_prob += p_next_state
            # for next_state, _ in next_state_dict.items():
            #     p_state_action[next_state] /= sum_prob
    return nested


def make_tree_spec(tree_depth, ps, terminal_rewards):
    """
    Build a binary tree MDP of arbitrary depth.

    Args:
        tree_depth: Positive int. Number of decision layers before terminal states.
        ps: Sequence of length `tree_depth`. ps[d] is the probability used at depth d+1.
        terminal_rewards: Passed through to md.TreeMDPSpec.

    Returns:
        md.TreeMDPSpec
    """
    if not isinstance(tree_depth, int) or tree_depth < 1:
        raise ValueError("tree_depth must be a positive integer")

    if ps is None or len(ps) != tree_depth:
        raise ValueError(f"ps must contain exactly {tree_depth} probabilities")

    for i, p in enumerate(ps, start=1):
        if p is None:
            raise ValueError(f"p{i} is required for depth-{tree_depth} trees")
        if not (0 <= p <= 1):
            raise ValueError(f"p{i} must be in [0, 1], got {p}")

    transitions = {}

    # Internal levels are 0 .. tree_depth-1
    # At level l there are 2**l states.
    # State numbering follows breadth-first order:
    # level 0: S0
    # level 1: S1, S2
    # level 2: S3, S4, S5, S6
    for level in range(tree_depth):
        p = ps[level]
        first_state_idx = 2**level - 1
        num_states = 2**level

        for offset in range(num_states):
            state_idx = first_state_idx + offset
            state_name = f"S{state_idx}"

            # Last decision layer points to terminal goals.
            if level == tree_depth - 1:
                first_goal_idx = 2 * offset + 1
                left_child = f"G{first_goal_idx}"
                right_child = f"G{first_goal_idx + 1}"
            else:
                left_idx = 2 * state_idx + 1
                right_idx = 2 * state_idx + 2
                left_child = f"S{left_idx}"
                right_child = f"S{right_idx}"

            transitions[state_name] = {
                "a1": [(left_child, p), (right_child, 1 - p)],
                "a2": [(right_child, p), (left_child, 1 - p)],
            }

    return md.TreeMDPSpec(
        root="S0",
        transitions=transitions,
        terminal_rewards=terminal_rewards,
    )


# def make_tree_spec(tree_depth, p1, p2, p3, terminal_rewards):
#     if tree_depth == 1:
#         if p1 is None:
#             raise ValueError("p1 is required for depth-1 trees")
#         transitions = {
#             "S0": {
#                 "a1": [("G1", p1), ("G2", 1 - p1)],
#                 "a2": [("G2", p1), ("G1", 1 - p1)],
#             }
#         }
#     elif tree_depth == 2:
#         if p1 is None or p2 is None:
#             raise ValueError("p1 and p2 are required for depth-2 trees")
#         transitions = {
#             "S0": {
#                 "a1": [("S1", p1), ("S2", 1 - p1)],
#                 "a2": [("S2", p1), ("S1", 1 - p1)],
#             },
#             "S1": {
#                 "a1": [("G1", p2), ("G2", 1 - p2)],
#                 "a2": [("G2", p2), ("G1", 1 - p2)],
#             },
#             "S2": {
#                 "a1": [("G3", p2), ("G4", 1 - p2)],
#                 "a2": [("G4", p2), ("G3", 1 - p2)],
#             },
#         }
#     elif tree_depth == 3:
#         if p1 is None or p2 is None or p3 is None:
#             raise ValueError("p1, p2, and p3 are required for depth-3 trees")
#         transitions = {
#             "S0": {
#                 "a1": [("S1", p1), ("S2", 1 - p1)],
#                 "a2": [("S2", p1), ("S1", 1 - p1)],
#             },
#             "S1": {
#                 "a1": [("S3", p2), ("S4", 1 - p2)],
#                 "a2": [("S4", p2), ("S3", 1 - p2)],
#             },
#             "S2": {
#                 "a1": [("S5", p2), ("S6", 1 - p2)],
#                 "a2": [("S6", p2), ("S5", 1 - p2)],
#             },
#             "S3": {
#                 "a1": [("G1", p3), ("G2", 1 - p3)],
#                 "a2": [("G2", p3), ("G1", 1 - p3)],
#             },
#             "S4": {
#                 "a1": [("G3", p3), ("G4", 1 - p3)],
#                 "a2": [("G4", p3), ("G3", 1 - p3)],
#             },
#             "S5": {
#                 "a1": [("G5", p3), ("G6", 1 - p3)],
#                 "a2": [("G6", p3), ("G5", 1 - p3)],
#             },
#             "S6": {
#                 "a1": [("G7", p3), ("G8", 1 - p3)],
#                 "a2": [("G8", p3), ("G7", 1 - p3)],
#             },
#         }
#     else:
#         raise ValueError(f"Unsupported tree depth: {tree_depth}")
#     return md.TreeMDPSpec(
#         root="S0",
#         transitions=transitions,
#         terminal_rewards=terminal_rewards,
#     )


def make_env_phase1(r1, r2, ps, rng, tree_depth):
    rewards = {"G1": r1, "G2": r2}
    spec = make_tree_spec(tree_depth, ps, rewards)
    return md.TreeMDP(spec=spec, max_steps=tree_depth, rng=rng)


def make_env_phase2(r1, r2, ps, rng, tree_depth):
    """
    Create the phase-2 environment for an arbitrary-depth binary tree.

    Args:
        r1, r2: Rewards assigned to the final two leaves on the deepest level.
        ps: Sequence of length `tree_depth`, where ps[d] is the branching
            probability used at depth d+1.
        rng: RNG passed to md.TreeMDP.
        tree_depth: Positive int.

    Returns:
        md.TreeMDP
    """
    if not isinstance(tree_depth, int) or tree_depth < 1:
        raise ValueError("tree_depth must be a positive integer")

    if ps is None or len(ps) != tree_depth:
        raise ValueError(f"ps must contain exactly {tree_depth} probabilities")

    last_left = 2**tree_depth - 1
    last_right = 2**tree_depth

    rewards = {
        f"G{last_right}": r1,
        f"G{last_left}": r2,
    }

    spec = make_tree_spec(tree_depth, ps, rewards)
    return md.TreeMDP(spec=spec, max_steps=tree_depth, rng=rng)


# def make_env_phase2(r1, r2, p1, p2, p3, rng, tree_depth):
#     if tree_depth == 1:
#         rewards = {"G1": r2, "G2": r1}
#     elif tree_depth == 2:
#         rewards = {"G3": r1, "G4": r2}
#     else:
#         rewards = {"G7": r1, "G8": r2}
#     spec = make_tree_spec(tree_depth, [p1, p2, p3], rewards)
#     return md.TreeMDP(spec=spec, max_steps=tree_depth, rng=rng)


# def build_nested_transition_dict(recorded_trans):
#     """
#     Builds a nested dictionary:
#     nested[state][action][next_state] = probability
#     from recorded_trans, which is a nested dict:
#     {state: {action: ({next_state: [count, reward]}, [count2])}}
#     Uses probability = count / count2 for each (state, action, next_state).
#     """
#     nested = {}
#     for state, actions in recorded_trans.items():
#         nested[state] = {}
#         for action, next_state_dict in actions.items():
#             nested[state][action] = {}
#             for next_state, (count, reward, count2) in next_state_dict.items():
#                 if count2 > 0:
#                     nested[state][action][next_state] = count / count2
#                 else:
#                     nested[state][action][next_state] = 0
#     return nested


# def build_nested_transition_dict(recorded_trans):
#     """
#     Builds a nested dictionary:
#     nested[state][action][next_state] = probability
#     from recorded_trans, which should be a DefaultDictClean(int) mapping (state, next_state, action) -> count.
#     """
#     nested = {}
#     # First, accumulate counts for each (state, action, next_state)
#     for (state, next_state, action), value in recorded_trans.items():
#         count = value[0]  # value is [count, reward]
#         if state not in nested:
#             nested[state] = {}
#         if action not in nested[state]:
#             nested[state][action] = {}
#         nested[state][action][next_state] = (
#             nested[state][action].get(next_state, 0) + count
#         )
#     # Now, normalize to probabilities over next_state for each (state, action)
#     for state in nested:
#         for action in nested[state]:
#             total = sum(nested[state][action].values())
#             for next_state in nested[state][action]:
#                 nested[state][action][next_state] /= total
#     return nested


def build_nested_reward_dict(recorded_trans):
    """
    Builds a nested dictionary:
    nested[state][action][next_state] = reward
    from recorded_trans, which is a nested dict:
    {state: {action: ({next_state: [count, reward]}, [count2])}}
    """
    nested = {}
    for state, actions in recorded_trans.items():
        nested[state] = {}
        for action, next_state_dict in actions.items():
            nested[state][action] = {}
            for next_state, (_, reward, _) in next_state_dict.items():
                nested[state][action][next_state] = reward
    return nested


# def build_nested_reward_dict(recorded_trans):
#     """
#     Builds a nested dictionary:
#     nested[state][action][next_state] = reward
#     from recorded_trans, which maps (state, next_state, action) -> [count, reward].
#     """
#     nested = {}
#     for (state, next_state, action), value in recorded_trans.items():
#         reward = value[1]  # value is [count, reward]
#         if state not in nested:
#             nested[state] = {}
#         if action not in nested[state]:
#             nested[state][action] = {}
#         nested[state][action][next_state] = reward
#     return nested


def top_K_trans(recorded_trans, k):
    if len(recorded_trans) <= k:
        return recorded_trans
    counts = []
    trans_keys = list(recorded_trans.keys())
    for value in recorded_trans.values():
        counts.append(value[0])
    idx = np.argsort(counts)[::-1][:k]
    ret_dict = {}
    for id in idx:
        key = trans_keys[id]
        ret_dict[key] = recorded_trans[key]
    return ret_dict


# def top_K_trans(recorded_trans, k):
#     if len(recorded_trans) <= k:
#         return recorded_trans
#     rewards = []
#     nonzero_rewards = 0
#     counts = []
#     trans_keys = list(recorded_trans.keys())
#     for value in recorded_trans.values():
#         rewards.append(value[1])  # value is [count, reward]
#         counts.append(value[0])
#         if value[1] > 0:
#             nonzero_rewards += 1
#     k_rew = min(nonzero_rewards, k)
#     extra = max(k - nonzero_rewards, 0)
#     idx = np.argsort(rewards)[::-1][:k_rew]
#     idx2 = np.argsort(counts)[::-1][:extra]
#     ret_dict = {}
#     for id in idx:
#         key = trans_keys[id]
#         ret_dict[key] = recorded_trans[key]
#     for id in idx2:
#         key = trans_keys[id]
#         ret_dict[key] = recorded_trans[key]
#     return ret_dict
#

# class TabularImitationRewardWeightedPolicy:
# TODO: delete
#     def __init__(self, recorded_trajs, env):
#         self.env = env
#         self.recorded_trajs = recorded_trajs
#
#     def __call__(self, state_tuple) -> dict[Any, float]:
#         """state_tuple should include s_t and s_{t+1} of the demonstrator, (s_t, s_{t+1})"""
#         st, stp1 = state_tuple
#         # permitted_acts = self.env._get_valid_actions(sat)
#         permitted_acts = self.env._get_valid_actions(st)
#         # act_probs = {}
#         weights = DefaultDictClean(float)
#         for act in permitted_acts:
#             # breakpoint()
#             for traj in self.recorded_trajs:
#                 rew = sum(traj.rews) / len(traj)
#                 transs = rollout.flatten_trajectory_with_rew(traj)
#                 # for k, trans in enumerate(transs):
#                 # print(k, trans)
#                 # print(k, transs[k])
#                 for trans in transs:
#                     print(trans)
#                     trans_triple = (trans["obs"], trans["next_obs"], trans["acts"])
#                     if trans_triple == (st, stp1, act):
#                         weights[act] = max(rew, weights[act])
#             # policy[st][act] = weights  # unnormalized
#             # act_probs[act] = weights
#         breakpoint()
#         if len(weights) > 0:
#             policy_util.normalize_dict_softmax(weights)
#         breakpoint()
#         # policy_util.normalize_policy_softmax(policy)
#
#         return weights
#
#     def extend(self, trans: types.Transitions):
#         for tran in trans:
#             self.recorded_trans.append((tran["obs"], tran["next_obs"], tran["acts"]))
#
#
# class RewardWeightedTrajSampler:
#     """Stores trajectories and rewards as a tuple pair. Some trajectories have actions, and some
#     do not. Hence outputs are a dictionary with an entry for the ones with actions and one without.
#     """
#
#     def __init__(self):
#         self.action_trajs = []
#         self.action_reward_list = []
#         self.no_action_trajs = []
#         self.no_action_reward_list = []
#
#     def add_action_trajs(self, traj_list, reward_list):
#         self.action_trajs += traj_list
#         self.action_reward_list += reward_list
#
#     def add_no_action_trajs(self, traj_list, reward_list):
#         self.no_action_trajs += traj_list
#         self.no_action_reward_list += reward_list
#
#     def sample(self, n_samples):
#         rewards = self.action_reward_list + self.no_action_reward_list
#         trajs = self.action_trajs + self.no_action_trajs
#         probs = policy_util.softmax(rewards)
#         # random.
#         # self.rng.choices(list(probs.keys()), weights=probs.values(), k=1)[0]
#         idx = list(range(len(rewards)))
#         traj_id = random.choices(idx, weights=probs, k=1)[0]
#         if traj_id < len(self.action_trajs):
#             traj_type = "action"
#         else:
#             traj_type = "no_action"
#
#         return trajs[traj_id], traj_type


class RewardWeightedTrajSampler:
    """Stores trajectories and rewards as a tuple pair. Some trajectories have actions, and some
    do not. Hence outputs are a dictionary with an entry for the ones with actions and one without.
    """

    def __init__(self):
        self.trajs = []
        self.reward_list = []

    def add_trajs(self, traj_list, reward_list):
        assert len(traj_list) == len(reward_list)
        self.trajs += traj_list
        self.reward_list += reward_list

    def sample(self, n_samples):
        probs = policy_util.softmax(self.reward_list)
        idx = list(range(len(self.reward_list)))
        trajs_sampled = random.choices(self.trajs, weights=probs, k=n_samples)
        return trajs_sampled


def update_policy_from_rew_trajs(
    policy,
    trajs,
    rew_factor=1.0,
    rew_bias=0.0,
    threshold=1e-8,
):
    """Update a policy based on trajectories with rewards (and possibly
    also environmental rewards).
    To get a policy that only follows trajectories (regardless of reward),
    you can pass in an empty dictionary for policy, set rew_factor=0, and
    set rew_bias=1.
    To get a policy that mixes random search with rewarded trajectories,
    you can pass in a uniform random policy and keep rew_factor and rew_bias
    to their defaults.
    """
    avg_rews = np.array([np.mean(traj.rews) for traj in trajs])
    # avg_rews_norm = avg_rews / np.sum(avg_rews)
    traj_idx = list(range(len(trajs)))
    state_traj_map = {}
    for k, traj in enumerate(trajs):
        for state in traj.obs:
            if state not in state_traj_map:
                state_traj_map[state] = {k}
            else:
                state_traj_map[state].add(k)
    for state, traj_idx in state_traj_map.items():
        if state not in policy:
            policy[state] = {}
        for traj_id in traj_idx:
            rew = avg_rews[traj_id]
            traj = trajs[traj_id]

            rn = range(len(traj.obs) - 1)
            state_loc_ids = [k for k in rn if state == traj.obs[k]]

            for id in state_loc_ids:
                act = traj.acts[id]
                new_val = rew_factor * rew + rew_bias
                policy[state][act] += new_val
            #     if act not in policy[state]:
            #         policy[state][act] = 0
            # for k, act in enumerate(traj.acts):
            #     if state_locs[k]:
            #         if act not in policy[state]:
            #             policy[state][act] = 0
            #         new_val = rew_factor * rew + rew_bias
            #         breakpoint()
            #         policy[state][act] = new_val

    policy_util.normalize_policy_softmax(policy)
    if threshold > 0:
        policy_util.threshold_policy(policy, threshold)


def concat_trans(trans_list):
    trans0 = copy.deepcopy(trans_list[0])
    for trans in trans_list[1:]:
        trans0.extend(trans)
    return trans0


def attempt_imitation(prob_estimator, demon_trans, env):
    """
    Mutates prob_estimator!
    Attempt to imitate demonstrator and learn from the experience."""

    policy = {}  # Based on demonstration and self-exploration
    states = []
    for trans in demon_trans:
        state = (trans["obs"], trans["next_obs"])
        # acts = trans["acts"]
        out = prob_estimator(state)
        policy[state] = out
        states.append(state)

    sampler = policy_util.DiscretePolicySampler(policy)

    # Run through to get sampled actions (TODO: should stop early?)
    acts = []
    for state in states:
        acts.append(sampler(state))

    # Now perform these actions and learn from them
    s0 = env.reset()[0]
    agent_states = [s0]

    rewards = []
    dones = []
    for act in acts:
        next_state, reward, done, _, info = env.step(act)
        agent_states.append(next_state)
        rewards.append(reward)
        dones.append(done)
    terminal = np.sum(np.array(dones)) > 0
    trajectory = types.TrajectoryWithRew(
        obs=agent_states, acts=acts, rews=rewards, infos=None, terminal=terminal
    )
    trans = rollout.flatten_trajectory(trajectory)
    # Add the experience to our library of experiences
    prob_estimator.extend(trans)

    return trajectory


def gradient_learn_value_function(
    Vfun, env, traj_policy, sample_until, n_steps, get_episode_vals, policy_rng=None
):
    gradient_step = temporal_difference.make_td_update_fn(
        apply_fn=Vfun.apply_fn, gamma=0.99, lambd=0.2
    )
    tot_rew = 0
    for k in range(n_steps):
        traj = rollout.generate_trajectory(traj_policy, env, sample_until, policy_rng)
        episode = rollout.flatten_trajectory_with_rew(traj)
        episode_vals = get_episode_vals(traj, feat_map, action_map)
        # episode = rollout.flatten_trajectory_with_rew(traj)
        # episode_vals = get_episode_vals(episode, feat_map, action_map)
        tot_rew += sum(traj.rews)
        params = gradient_step(Vfun.params, episode_vals)
        Vfun.set_params(params)
        print(k)


def stationary_distribution(P: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """
    Compute stationary distribution of a Markov chain from its transition matrix P.
    Example
    P = np.array([[0.7, 0.3],
                  [0.3, 0.7]])
    d = stationary_distribution(P)

    Args:
      P: [n, n] stochastic matrix (rows sum to 1)
      tol: tolerance for treating eigenvalues as "1"

    Returns:
      d: [n] stationary distribution (sums to 1)
    """
    # Eigen-decomposition of transpose, because we want left eigenvector
    vals, vecs = np.linalg.eig(P.T)

    # Find index of eigenvalue closest to 1
    idx = np.argmin(np.abs(vals - 1.0))

    # Extract corresponding eigenvector
    v = np.real(vecs[:, idx])

    # Normalize to get probabilities
    v = v / np.sum(v)
    v = np.real_if_close(v)

    # Ensure non-negativity (numerical noise can flip tiny values)
    v = np.clip(v, 0, None)
    v = v / v.sum()
    return v


def compute_stationary(transition_probs, policy):
    states = transition_probs.keys()
    S = len(states)
    state_mat = np.zeros((S, S))
    for k, state1 in enumerate(states):
        for k, state2 in enumerate(states):
            acts = policy[state1].keys()
            res = 0
            for act in acts:
                if state2 in transition_probs[state1][act]:
                    res += policy[state1][act] * transition_probs[state1][act][state2]
            state_mat[k, k] = res
    state_d_vec = stationary_distribution(state_mat)
    state_dist = {}
    for k, state in enumerate(states):
        state_dist[state] = state_d_vec[k]
    return state_dist


# TODO: check about if duplicate transitions over multiple trajectories
# has an additory effect.
def update_policy_traj(in_policy, trajs):
    return update_policy_from_rew_trajs(
        in_policy,
        trajs,
        rew_factor=1000.0,
        rew_bias=100.0,
        # update_factor=.5,
        threshold=1e-5,
    )


def num_nonzero_in_q(Q):
    num_nonzero = 0
    for state, act_dict in Q.items():
        for act, val in act_dict.items():
            num_nonzero += val != 0.0
    return num_nonzero


# ## (1) setup
#
# max_steps = MaxSteps(40)
# goal = OneStepAfterGoal()
# goal_past = KStepsAfterGoal(10)
#
# env_blank = dn.Discrete2DEnv(11, 11, [], (0, 0), goal_regions=[], render_mode=None)
# tp = env_blank.transition_probabilities
# tr = env_blank.transition_rewards
# uniform_policy = base.get_uniform_tabular_policy(
#     env_blank.observation_space, env_blank.action_space_map
# )
# actions = set(env_blank.action_space)
# A_onehot = np.eye(len(actions))
# action_map = {}
# for k, act in enumerate(actions):
#     action_map[act] = A_onehot[k]
#
#
# def v_fn_template(s):
#     # s = feature_map(s, 11, 11)
#     model = agent.v_functions.LinearVApproximator()
#     return model(s)
#
#
# # def feature_map(state: Position, grid_height, grid_width):
# #     horiz = jnp.zeros(grid_height)
# #     vert = jnp.zeros(grid_width)
# #     horiz = horiz.at[state.y].set(1.0)
# #     vert = vert.at[state.x].set(1.0)
# #     state_np = jnp.array(state)
# #     one_hot = jnp.zeros((grid_width, grid_height))
# #     one_hot = one_hot.at[state.y, state.x].set(1.0)
# #     one_hot_unrolled = one_hot.flatten()
# #     # ret_data = jnp.concatenate([state_np, horiz, vert])
# #     ret_data = one_hot_unrolled
# #     return ret_data
#
#
# def feature_map(state: Position, grid_height, grid_width):
#     one_hot = jnp.zeros((grid_width, grid_height))
#     one_hot = one_hot.at[state.y, state.x].set(1.0)
#     one_hot_unrolled = one_hot.flatten()
#     return one_hot_unrolled
#
#
# feat_map = lambda s: feature_map(s, 11, 11)

# ## (2) Create self-exploration trajectories and transitions
#
# env_blank.reset()
# self_explore_trajs = make_random_trajs(env_blank, max_steps, 20)
# self_explore_trans_list = [
#     rollout.flatten_trajectory_with_rew(traj) for traj in self_explore_trajs
# ]
# self_explore_trans = concat_trans(self_explore_trans_list)
#
#
# ## (3) Create demonstration random trajectories and transitions TODO: delete actions
#
# demon_random_trajs = make_random_trajs(env_blank, max_steps, 2)
# demon_random_trans_list = [
#     rollout.flatten_trajectory_with_rew(traj) for traj in demon_random_trajs
# ]
# # rand_demon_trans = concat_trans(demon_random_trans_list)
#
#
# ## (4) Learn from self-exploration and random demonstration
# ##
# ## Phases 1 and 2
#
# prob_estimator = TabularImitationPolicy(self_explore_trans, env_blank)
# s1 = Position(0, 0)
# s2 = Position(0, 1)
# prob_estimator((s1, s2))
#
# # TODO: simple way to sample demon_random_trans_list since no reward weighting yet
# for trans in demon_random_trans_list:
#     # env_random.reset()
#     attempt_imitation(prob_estimator, trans, env_blank)
#
# env_blank.reset()
#
# ## (5) Get expert trajectories with policy iteration. These use a larger goal region
# ## that will strictly contain the goal region of the later part of the task. This
# ## ensures that the expert trajectories do not reach the true goal
#
# Region1 = spaces_util.Region(7, 1, 10, 5)
# env1 = dn.Discrete2DEnv(11, 11, [], (0, 0), goal_regions=[Region1], render_mode=None)
# env1_zero = ZeroReward(env1)
# # V1_expert = util.random_model_based_policy_eval(env1)
# # V1_expertm = np.flipud(np.array(list(V1_expert.values())).reshape((11, 11)))
# # fig, ax = plt.subplots()
# # ax.imshow(V1_expertm)
# # plt.show()
# expert_policy1 = make_expert_policy(env1)
# goal0 = KStepsAfterGoal(0)
# expert_traj1 = [
#     rollout.generate_trajectory(expert_policy1, env1_zero, goal0) for _ in range(5)
# ]
# # expert_traj1 = make_expert_traj(env1, n_trajs=10, sample_until=on_goal)
# expert1_trans_list = [
#     rollout.flatten_trajectory_with_rew(traj) for traj in expert_traj1
# ]
# expert1_trans = concat_trans(expert1_trans_list)
#
#
# Region2 = spaces_util.Region(1, 7, 5, 10)
# env2 = dn.Discrete2DEnv(11, 11, [], (0, 0), goal_regions=[Region2], render_mode=None)
# env2_zero = ZeroReward(env2)
# expert_policy2 = make_expert_policy(env2)
# expert_traj2 = [
#     rollout.generate_trajectory(expert_policy2, env2_zero, goal0) for _ in range(5)
# ]
# expert2_trans_list = [
#     rollout.flatten_trajectory_with_rew(traj) for traj in expert_traj2
# ]
# expert2_trans = concat_trans(expert2_trans_list)
#
# # expert_traj2_policy = follow_trajs.update_policy_from_trajs(
# #     uniform_policy, expert_traj2, env1, epsilon=0.1
# # )
