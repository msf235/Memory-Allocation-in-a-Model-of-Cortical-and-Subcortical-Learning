from collections.abc import Mapping
from typing import Callable, Iterator, Literal, Optional, get_args

import gymnasium as gym
import numpy as np

from decomp_rl.util import spaces as spaces_util

Direction = Literal["stay", "left", "right", "up", "down"]

Region = spaces_util.Region
Position = spaces_util.Position


def print_path(path, env):
    # TODO: vectorize
    # if not isinstance(env, VecEnv):
    #     env = DummyVecEnv([lambda: env])
    h = env.get_attr("height")[0]
    w = env.get_attr("width")[0]
    # start, goal = env.start, env.goal
    start = env.get_attr("start")[0]
    goal_regions = env.get_attr("goal_regions")[0]
    penalties = env.get_attr("penalty_regions")[0]

    grid = np.full((h, w), ".", dtype=str)
    for region in penalties:
        for pos in region:
            grid[pos] = "X"  # Possibly overwritten below
    for step_i, pos in enumerate(path):
        grid[pos] = "o"  # default to 'o' (could be overwritten below)
        if pos == start:
            grid[pos] = "S"
        for region in goal_regions:
            if spaces_util.in_region(pos, region):
                grid[pos] = "G"
        if step_i == len(path) - 1:
            grid[pos] = "A"

    grid[start] = "S"
    grid = np.flipud(grid.T)

    print("--" * (w + 2))
    for row in grid:
        print(" " + "".join(row) + " ")
    print("--" * (w + 2))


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
        valid_directions_fn: Callable[[Position], list[str]],
    ):
        """
        Args:
            valid_directions_fn: Function that takes a state and returns list of valid direction names.
        """
        self._valid_dirs = valid_directions_fn

    def __getitem__(self, state: Position) -> list[str]:
        return self._valid_dirs(state)

    def __iter__(self) -> Iterator:
        raise TypeError(
            "ActionSpaceMap is not iterable. Use explicitly for known states."
        )

    def __len__(self) -> int:
        raise TypeError("ActionSpaceMap does not have a predefined length.")

    def __call__(self, state: Position) -> list[str]:
        return self.__getitem__(state)


class Discrete2DEnv(gym.Env):
    """
    A simple 2D grid world with discrete actions: up, down, left, right, and stay put.
    Start at the top-left, goal at the bottom-right (by default),
    and configurable penalty regions.
    """

    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        width: int = 10,
        height: int = 10,
        penalty_regions: Optional[list[Region]] = None,
        start: tuple[int, int] = (0, 0),  # bottom left
        goal_regions: Optional[list[Region]] = None,  # Default to nearly top right
        terminate_on_goal: bool = True,
        max_steps: Optional[int] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.action_map = {
            "stay": spaces_util.DeltaPosition(0, 0),
            "up": spaces_util.DeltaPosition(0, 1),
            "down": spaces_util.DeltaPosition(0, -1),
            "left": spaces_util.DeltaPosition(-1, 0),
            "right": spaces_util.DeltaPosition(1, 0),
        }
        self.width = width
        self.height = height
        self.start = Position(*start)
        if goal_regions is None:
            self.goal_regions = [
                Region(self.width - 1, self.height - 1, self.width - 1, self.height - 1)
            ]
        else:
            self.goal_regions = goal_regions
        self.terminate_on_goal = terminate_on_goal
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.n_steps_episode = 0

        # Track the full path
        self.episode_path: list[tuple[int, int]] = []

        # Default penalty regions: two single-cell regions at 1/3 and 2/3 of dimensions
        if penalty_regions is None:
            h_third = self.height // 3
            w_third = self.width // 3
            self.penalty_regions = [
                Region(h_third, w_third, h_third + 1, w_third + 1),
                Region(2 * h_third, 2 * w_third, 2 * h_third + 1, 2 * w_third + 1),
            ]
        else:
            self.penalty_regions = penalty_regions

        self.grid_region = Region(0, 0, self.width - 1, self.height - 1)
        # Ensure penalty regions don't overlap start or goal
        for penalty_region in self.penalty_regions:
            if spaces_util.in_region(self.start, penalty_region):
                raise ValueError("Penalty regions must not overlap start.")
        for penalty_region in self.penalty_regions:
            for goal_region in self.goal_regions:
                if spaces_util.overlap_regions(penalty_region, goal_region):
                    raise ValueError("Penalty regions must not overlap goal regions.")

        # Action space: 0=up, 1=down, 2=left, 3=right, 4=stay
        # self.action_space = spaces.Discrete(5)
        self.action_space = spaces_util.LiteralSpace(
            ["stay", "up", "down", "left", "right"]
        )
        self.action_space_map = ActionSpaceMap(self._get_valid_actions)
        self.acts_dtype = self.action_space.dtype
        # Observation: agent's (row, col) position
        self.observation_space = spaces_util.PositionSpace([self.width, self.height])
        self.obs_dtype = self.observation_space.dtype
        self.agent_pos = spaces_util.Position(*self.start)
        # self.agent_pos = np.array(self.start, dtype=self.obs_dtype)

        self.grid_shape = tuple(self.observation_space.nvec)

        # \mathcal{P} and \mathcal{R} from Sutton and Barto
        self.P, self.transition_probabilities, self.transition_rewards = (
            self._build_transition_data()
        )
        self.n_steps = 0

    def _build_transition_data(self, reward_fn=None):
        reward_fn = reward_fn or self.reward_fn
        # P = defaultdict(lambda: defaultdict(list))
        P = {}  # For compatibility with other Gymnasium envs
        transition_probabilities = {}
        transition_rewards = {}
        valid_acts: list[str]
        for state in spaces_util.iter_space(self.observation_space):
            P[state] = {}
            transition_probabilities[state] = {}
            transition_rewards[state] = {}
            valid_acts = self._get_valid_actions(state)
            for act_name in valid_acts:
                delta = self.action_map[act_name]
                P[state][act_name] = []
                next_state = state + delta
                r = reward_fn(state, act_name, next_state)
                _, done = self.check_terminate(next_state)
                P[state][act_name].append((1.0, next_state, r, done))
                transition_probabilities[state][act_name] = {next_state: 1.0}
                transition_rewards[state][act_name] = {next_state: r}

        return P, transition_probabilities, transition_rewards

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        del options  # Not used
        super().reset(seed=seed)
        self.agent_pos = Position(*self.start)
        # start new path
        self.episode_path = [tuple(self.agent_pos)]
        obs = self.agent_pos.copy()
        self.n_steps = 0
        info = {}
        return obs, info

    def render_on(self):
        self.render_mode = "human"

    def render_off(self):
        self.render_mode = None

    def check_terminate(self, next_pos):  # TODO: check 'terminate' versus 'done'
        # TODO: refactor, since there's a lot of code similar to below repeated elsewhere

        # Check for goal
        # reached_goal = tuple(self.agent_pos) == self.goal
        reached_goal = False
        for goal_region in self.goal_regions:
            if spaces_util.in_region(tuple(next_pos), goal_region):
                reached_goal = True
        # reached_goal = self.in_region(self.agent_pos, self.goal)

        # Check for termination
        goal_terminate = self.terminate_on_goal and reached_goal
        exceed = self.max_steps is not None and self.n_steps_episode >= self.max_steps
        if goal_terminate or exceed:
            terminated = True
            self.n_steps_episode = -1  # Incremented to 0 at the end of step
        else:
            terminated = False
        return reached_goal, terminated

    def reward_fn(self, pos, action, next_pos):
        """action not used."""
        for region in self.goal_regions:
            if spaces_util.in_region(tuple(pos), region):
                return 0.0  # If already reached goal, no reward
            elif spaces_util.in_region(tuple(next_pos), region):
                return 1.0  # If first time reach goal, reward
        # Check for penalties
        for region in self.penalty_regions:
            if spaces_util.in_region(tuple(next_pos), region):
                return -1.0
        return 0.0

    def step(self, action: Direction):
        assert action in get_args(Direction)
        # First check for already having reached goal, which is an
        # absorbing state with zero reward.
        for region in self.goal_regions:
            if spaces_util.in_region(tuple(self.agent_pos), region):
                return self.agent_pos, 0, True, False, {}

        # Move agent and clip to grid boundaries
        new_pos = self.agent_pos + self.action_map[action]

        # self.episode_path.append(new_pos)

        truncated = False

        reward = self.reward_fn(self.agent_pos, None, new_pos)
        _, terminated = self.check_terminate(new_pos)

        obs = new_pos  # immutable, so no need to copy
        info = {}
        self.agent_pos = new_pos  # Update agent position
        self.render()
        self.n_steps_episode += 1  # TODO: consolidate these
        self.n_steps += 1
        return obs, reward, terminated, truncated, info

    def _get_valid_actions(self, state: spaces_util.Position) -> list[str]:
        for region in self.goal_regions:
            if spaces_util.in_region(tuple(state), region):
                return ["stay"]
        valid_acts = []
        for action_name, action_delta in self.action_map.items():
            if spaces_util.in_region(tuple(state + action_delta), self.grid_region):
                valid_acts.append(action_name)
        return valid_acts

    def render(self):
        # Simple ASCII rendering

        # w_px = self.width * self._cell_size
        # img = np.ones((h_px, w_px, 3), dtype=np.uint8) * 255
        grid = np.full((self.width, self.height), ".", dtype=str)
        # Mark penalty regions
        for region in self.penalty_regions:
            for pos in region:
                grid[tuple(pos)] = "X"
        for region in self.goal_regions:
            for pos in region:
                grid[tuple(pos)] = "G"
        grid[tuple(self.agent_pos)] = "A"
        gridT = grid.T
        # gridv = np.flipud(gridT)
        if self.render_mode == "human":
            print("--" * (self.width + 2))
            print("\n".join("".join(row) for row in gridT))
            print("--" * (self.width + 2))

        if self.render_mode == "rgb_array":
            return grid  # TODO: true rgb array
