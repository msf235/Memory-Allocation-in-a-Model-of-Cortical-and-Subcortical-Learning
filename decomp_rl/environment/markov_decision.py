import copy

# import numpy as np
import math
import random
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Iterator, Literal, Optional, Sequence

import gymnasium as gym
from gymnasium import spaces

from decomp_rl.util import spaces as spaces_util

# Two-stage Markov Decision Task
# States: S0 (start), S1, S2 (intermediate)
# Actions: a1, a2 at S0 and at S1/S2
# Probabilistic transitions

State = Literal["S0", "S1", "S2", "G1", "G2", "G3", "G4"]
Action = Literal["a1", "a2"]


class ActionSpaceMap(Mapping):
    """
    A mapping-like object that lazily constructs a Discrete action space
    for a given state based on its valid directions.

    Usage:
        asm = ActionSpaceMap(get_valid_directions_fn)
        asm[state] -> list where n = number of valid directions at state
    """

    def __init__(
        self,
        valid_actions_fn,
    ):
        """
        Args:
            valid_actions_fn: Function that takes a state and returns list of valid direction names.
        """
        self._valid_dirs = valid_actions_fn

    def __getitem__(self, state):
        return self._valid_dirs(state)

    def __iter__(self) -> Iterator:
        raise TypeError(
            "ActionSpaceMap is not iterable. Use explicitly for known states."
        )

    def __len__(self) -> int:
        raise TypeError("ActionSpaceMap does not have a predefined length.")

    def __call__(self, state) -> list[str]:
        return self.__getitem__(state)


@dataclass(frozen=True)
class TreeMDPSpec:
    root: str
    transitions: Mapping[str, Mapping[str, Sequence[tuple[str, float]]]]
    terminal_rewards: Mapping[str, float]


class TreeMDPIndex:
    def __init__(self, spec: TreeMDPSpec, prob_tol: float = 1e-9):
        self.root = str(spec.root)
        self.transitions: dict[str, dict[str, list[tuple[str, float]]]] = {}
        self.children = defaultdict(set)
        self.parents_by_state = defaultdict(set)
        self.edges_by_state = defaultdict(set)
        self.action_set: set[str] = set()
        all_states = set()

        for state, actions in spec.transitions.items():
            state = str(state)
            all_states.add(state)
            self.transitions[state] = {}
            if actions is None:
                actions = {}
            for act, outcomes in actions.items():
                act = str(act)
                self.action_set.add(act)
                if not outcomes:
                    raise ValueError(
                        f"Action '{act}' from state '{state}' has no outcomes."
                    )
                prob_sum = 0.0
                self.transitions[state][act] = []
                for next_state, prob in outcomes:
                    next_state = str(next_state)
                    if prob < 0.0 or math.isnan(prob):
                        raise ValueError(
                            f"Invalid probability {prob} for {state}->{next_state}."
                        )
                    prob_sum += prob
                    all_states.add(next_state)
                    self.children[state].add(next_state)
                    self.parents_by_state[next_state].add(state)
                    self.edges_by_state[state].add((act, next_state))
                    self.transitions[state][act].append((next_state, prob))
                if abs(prob_sum - 1.0) > prob_tol:
                    raise ValueError(
                        f"Probabilities for state '{state}', action '{act}' "
                        f"sum to {prob_sum}, expected 1.0."
                    )

        if self.root not in all_states:
            raise ValueError(f"Root '{self.root}' not found in transitions.")

        for state in all_states:
            if state == self.root:
                if self.parents_by_state.get(state):
                    raise ValueError(f"Root '{state}' must have no parent.")
                continue
            parents = self.parents_by_state.get(state, set())
            if len(parents) != 1:
                raise ValueError(
                    f"State '{state}' must have exactly one parent, found {parents}."
                )

        self._validate_acyclic(all_states)

        self.leaves = {s for s in all_states if not spec.transitions.get(s)}
        for term_state in spec.terminal_rewards.keys():
            if term_state not in self.leaves:
                raise ValueError(
                    f"Terminal reward provided for non-leaf state '{term_state}'."
                )

        self.all_states = all_states
        self.actions_by_state = {
            s: sorted(self.transitions.get(s, {}).keys()) for s in all_states
        }

    def _validate_acyclic(self, all_states: set[str]) -> None:
        visited = set()
        stack = set()

        def dfs(state: str) -> None:
            if state in stack:
                raise ValueError(f"Cycle detected at state '{state}'.")
            if state in visited:
                return
            stack.add(state)
            for _act, child in self.edges_by_state.get(state, ()):
                dfs(child)
            stack.remove(state)
            visited.add(state)

        dfs(self.root)
        if visited != all_states:
            missing = sorted(all_states - visited)
            raise ValueError(f"Unreachable states from root: {missing}.")

    def compute_depths(self) -> dict[str, int]:
        depth = {self.root: 0}
        q = deque([self.root])
        while q:
            state = q.popleft()
            for _act, child in self.edges_by_state.get(state, ()):
                if child not in depth:
                    depth[child] = depth[state] + 1
                    q.append(child)
        return depth

    def compute_leaf_counts(self) -> dict[str, int]:
        memo: dict[str, int] = {}

        def dfs(state: str) -> int:
            if state in memo:
                return memo[state]
            kids = list(self.children.get(state, ()))
            if not kids:
                memo[state] = 1
            else:
                memo[state] = sum(dfs(k) for k in kids)
            return memo[state]

        dfs(self.root)
        return memo


class TreeMDP(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        spec: TreeMDPSpec,
        max_steps: int = 2,
        rng=None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.spec = spec
        self.index = TreeMDPIndex(spec)
        self.states = tuple(sorted(self.index.all_states))
        self.actions = tuple(sorted(self.index.action_set))
        self.state = self.index.root
        self.max_steps = max_steps
        self.n_steps = 0
        self.render_mode = render_mode

        self.action_space = spaces_util.LiteralSpace(sorted(self.index.action_set))
        self.observation_space = spaces_util.LiteralSpace(
            sorted(self.index.all_states)
        )

        # TODO: use _get_valid_actions instead, since ActionSpaceMap doesn't add anything
        self.action_space_map = ActionSpaceMap(self._get_valid_actions)

        self.P, self.transition_probabilities, self.transition_rewards = (
            self._build_transition_data()
        )
        if rng is None:
            rng = random.Random(None)
        self.rng = rng

    def transition_fn(self, state, act):
        outcomes = self.index.transitions.get(state, {}).get(act)
        if not outcomes:
            raise ValueError(f"No transitions for state '{state}' and action '{act}'.")
        states = [s for s, _p in outcomes]
        probs = [p for _s, p in outcomes]
        return self.rng.choices(states, probs)[0]

    def transition_prob(self, state, act):
        outcomes = self.index.transitions.get(state, {}).get(act)
        if not outcomes:
            return {}
        return {s2: prob for s2, prob in outcomes}

    def reward_fn(self, state, action, next_state):
        if next_state in self.index.leaves:
            return self.spec.terminal_rewards.get(next_state, 0.0)
        return 0.0

    def check_terminate(self, state):
        return self.state in self.index.leaves or self.n_steps >= self.max_steps

    def _build_transition_data(self, reward_fn=None):
        reward_fn = reward_fn or self.reward_fn
        # P = defaultdict(lambda: defaultdict(list))
        P = {}  # For compatibility with other Gymnasium envs
        transition_probabilities = {}
        transition_rewards = {}
        valid_acts: list[str]
        for state in iter(self.observation_space):
            P[state] = {}
            transition_probabilities[state] = {}
            transition_rewards[state] = {}
            valid_acts = self._get_valid_actions(state)
            for act_name in valid_acts:
                # delta = self.action_map[act_name]
                probs = self.transition_prob(state, act_name)
                P[state][act_name] = []
                transition_rewards[state][act_name] = {}
                transition_probabilities[state][act_name] = {}
                for next_state, prob in probs.items():
                    r = reward_fn(state, act_name, next_state)
                    done = self.check_terminate(next_state)
                    P[state][act_name].append((prob, next_state, r, done))
                    transition_rewards[state][act_name][next_state] = r
                    transition_probabilities[state][act_name][next_state] = prob

        return P, transition_probabilities, transition_rewards

    def _get_valid_actions(self, state) -> list[str]:
        return self.index.actions_by_state.get(str(state), [])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.index.root
        self.n_steps = 0
        obs = self.index.root
        info = {}
        return obs, info

    def step(self, action):
        # assert self.state in self.states
        assert self.n_steps < self.max_steps
        self.n_steps += 1
        state_prev = copy.copy(self.state)

        new_state = self.transition_fn(self.state, action)
        self.state = new_state

        terminated = self.check_terminate(self.state)  # reward = 0.0
        reward = self.reward_fn(state_prev, action, self.state)

        info = {}
        truncated = False
        if self.render_mode == "human":
            self.render()
        # print("Step result: ", state_prev, action, new_state, reward)
        return self.state, reward, terminated, truncated, info

    def render(self):
        print(f"Current state: {self.state}")


class TwoStageMDP(TreeMDP):
    def __init__(
        self,
        p1: float = 0.7,  # For first level (S1)
        p2: float = 0.7,  # For second level (G1/G3)
        reward_goal1: float = 0.0,
        reward_goal2: float = 0.0,
        reward_goal3: float = 0.0,
        reward_goal4: float = 0.0,
        max_steps: int = 2,
        rng=None,
        render_mode: Optional[str] = None,
    ):
        self.p1 = p1
        self.p2 = p2
        self.reward_goal1 = reward_goal1
        self.reward_goal2 = reward_goal2
        self.reward_goal3 = reward_goal3
        self.reward_goal4 = reward_goal4
        spec = TreeMDPSpec(
            root="S0",
            transitions={
                "S0": {
                    "a1": [("S1", p1), ("S2", 1 - p1)],
                    "a2": [("S2", p1), ("S1", 1 - p1)],
                },
                "S1": {
                    "a1": [("G1", p2), ("G2", 1 - p2)],
                    "a2": [("G2", p2), ("G1", 1 - p2)],
                },
                "S2": {
                    "a1": [("G3", p2), ("G4", 1 - p2)],
                    "a2": [("G4", p2), ("G3", 1 - p2)],
                },
            },
            terminal_rewards={
                "G1": reward_goal1,
                "G2": reward_goal2,
                "G3": reward_goal3,
                "G4": reward_goal4,
            },
        )
        super().__init__(
            spec=spec,
            max_steps=max_steps,
            rng=rng,
            render_mode=render_mode,
        )
