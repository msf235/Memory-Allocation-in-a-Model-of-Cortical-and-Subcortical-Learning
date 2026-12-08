import copy
import dataclasses
from typing import Any, Callable

import numpy as np

from decomp_rl.data import types
from decomp_rl.util.policy import DiscretePolicySampler

# from imitation.data.types import TrajectoryWithRew, TransitionsWithRew
# from torch.utils import data as th_data


# from imitation.data.rollout import TrajectoryAccumulator, make_min_episodes


#
#
# def make_min_timesteps(n: int) -> GenTrajTerminationFn:
#     """Terminate at the first episode after collecting n timesteps of data.
#
#     Args:
#         n: Minimum number of timesteps of data to collect.
#             May overshoot to nearest episode boundary.
#
#     Returns:
#         A function implementing this termination condition.
#     """
#     assert n >= 1
#
#     def f(trajectories: Sequence[TrajectoryWithRew]):
#         timesteps = sum(len(t.obs) - 1 for t in trajectories)
#         return timesteps >= n
#
#     return f


def dataclass_quick_asdict(obj) -> dict[str, Any]:
    """Extract dataclass to items using `dataclasses.fields` + dict comprehension.

    This is a quick alternative to `dataclasses.asdict`, which expensively and
    undocumentedly deep-copies every numpy array value.
    See https://stackoverflow.com/a/52229565/1091722.

    This is also used to preserve DictObj objects, as `dataclasses.asdict`
    unwraps them recursively.

    Args:
        obj: A dataclass instance.

    Returns:
        A dictionary mapping from `obj` field names to values.
    """
    d = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    return d


# @dataclasses.dataclass(frozen=True)
# class Trajectory:
#     """A trajectory, e.g. a one episode rollout from a policy."""
#
#     obs: Any  # TODO
#     """Observations, shape (trajectory_len + 1, ) + observation_shape."""
#
#     acts: Any  # TODO
#     """Actions, shape (trajectory_len, ) + action_shape."""
#
#     infos: Optional[np.ndarray]  # TODO?
#     """An array of info dicts, shape (trajectory_len, ).
#
#     The info dict is returned by some environments `step()` and contains auxiliary
#     diagnostic information. For example the monitor wrapper adds an info dict
#     to the last step of each episode containing the episode return and length.
#     """
#
#     terminal: bool
#     """Does this trajectory (fragment) end in a terminal state?
#
#     Episodes are always terminal. Trajectory fragments are also terminal when they
#     contain the final state of an episode (even if missing the start of the episode).
#     """
#
#     def __len__(self) -> int:
#         """Returns number of transitions, equal to the number of actions."""
#         return len(self.acts)
#
#     # def __eq__(self, other) -> bool: # TODO
#     #     if not isinstance(other, Trajectory):
#     #         return False
#     #
#     #     dict_self = dataclass_quick_asdict(self)
#     #     dict_other = dataclass_quick_asdict(other)
#     #     # Trajectory objects may still have different keys if different subclasses
#     #     if dict_self.keys() != dict_other.keys():
#     #         return False
#     #
#     #     if len(self) != len(other):
#     #         # Short-circuit: if trajectories are of different length, then unequal.
#     #         # Redundant as later checks would catch this, but speeds up common case.
#     #         return False
#     #
#     #     for k, self_v in dict_self.items():
#     #         other_v = dict_other[k]
#     #         if k == "infos":
#     #             # Treat None equivalent to sequence of empty dicts
#     #             self_v = [{}] * len(self) if self_v is None else self_v
#     #             other_v = [{}] * len(other) if other_v is None else other_v
#     #         if isinstance(self_v, DictObs):
#     #             if not self_v == other_v:
#     #                 return False
#     #         if not np.array_equal(self_v, other_v):
#     #             return False
#     #
#     #     return True
#
#     def __post_init__(self):
#         """Performs input validation: check shapes are as specified in docstring."""
#         if len(self.obs) != len(self.acts) + 1:
#             raise ValueError(
#                 "expected one more observations than actions: "
#                 f"{len(self.obs)} != {len(self.acts)} + 1",
#             )
#         if self.infos is not None and len(self.infos) != len(self.acts):
#             raise ValueError(
#                 "infos when present must be present for each action: "
#                 f"{len(self.infos)} != {len(self.acts)}",
#             )
#         if len(self.acts) == 0:
#             raise ValueError("Degenerate trajectory: must have at least one action.")
#
#     def __setstate__(self, state):
#         if "terminal" not in state:
#             warnings.warn(
#                 "Loading old version of Trajectory."
#                 "Support for this will be removed in future versions.",
#                 DeprecationWarning,
#             )
#             state["terminal"] = True
#         self.__dict__.update(state)


def _rews_validation(rews: np.ndarray | list[float], acts: Any):  # TODO
    if len(rews) != len(acts):
        raise ValueError(
            "rewards must be 1D array, one entry for each action: "
            f"{len(rews)} != ({len(acts)},)",
        )
    # if not np.issubdtype(rews.dtype, np.floating): # TODO
    #     raise ValueError(f"rewards dtype {rews.dtype} not a float")


# @dataclasses.dataclass(frozen=True, eq=False)
# class TrajectoryWithRew(Trajectory):
#     """A `Trajectory` that additionally includes reward information."""
#
#     rews: np.ndarray | list[float]
#     """Reward, shape (trajectory_len, ). dtype float."""
#
#     def __post_init__(self):
#         """Performs input validation, including for rews."""
#         super().__post_init__()
#         _rews_validation(self.rews, self.acts)


GenTrajTerminationFn = Callable[[types.TrajectoryWithRew], bool]

# def generate_trajectories(
#     policy,
#     env,
#     sample_until: GenTrajTerminationFn,
#     rng: np.random.Generator,
#     *,
#     deterministic_policy: bool = False,
# ) -> Sequence[TrajectoryWithRew]:
#     """Generate trajectory dictionaries from a policy and an environment.
#
#     Args:
#         policy: Nested dictionary where policy[state][action] is a dictionary over
#             possible next states with their probabilities, i.e.
#             policy[state][action] == {next_state_1: 0.1, next_state_2: 0.4, ...}
#         env: The environment to interact with.
#         sample_until: A function determining the termination condition.
#             It takes a sequence of trajectories, and returns a bool.
#             Most users will want to use one of `min_episodes` or `min_timesteps`.
#         rng: used for shuffling trajectories.
#
#     Returns:
#         Sequence of trajectories, satisfying `sample_until`. Additional trajectories
#         may be collected to avoid biasing process towards short episodes; the user
#         should truncate if required.
#     """
#     # get_actions = policy_to_callable(policy, venv, deterministic_policy)
#     get_actions = DiscretePolicySampler(policy)
#
#     # Collect rollout tuples.
#     trajectories = []
#     # accumulator for incomplete trajectories
#     trajectories_accum = TrajectoryAccumulator()
#     obs = env.reset()
#     # for env_idx, ob in enumerate(obs): # This is for VecEnv
#     #     # Seed with first obs only. Inside loop, we'll only add second obs from
#     #     # each (s,a,r,s') tuple, under the same "obs" key again. That way we still
#     #     # get all observations, but they're not duplicated into "next obs" and
#     #     # "previous obs" (this matters for, e.g., Atari, where observations are
#     #     # really big).
#     #     trajectories_accum.add_step(dict(obs=ob), env_idx)
#     trajectories_accum.add_step(dict(obs=obs))
#
#     # Now, we sample until `sample_until(trajectories)` is true.
#     # If we just stopped then this would introduce a bias towards shorter episodes,
#     # since longer episodes are more likely to still be active, i.e. in the process
#     # of being sampled from. To avoid this, we continue sampling until all epsiodes
#     # are complete.
#     #
#     # To start with, all environments are active.
#     state = None
#     dones = np.zeros(venv.num_envs, dtype=bool)
#     while np.any(active):
#         acts, state = get_actions(obs, state, dones)
#         obs, rews, dones, infos = venv.step(acts)
#         assert isinstance(obs, np.ndarray)
#
#         # If an environment is inactive, i.e. the episode completed for that
#         # environment after `sample_until(trajectories)` was true, then we do
#         # *not* want to add any subsequent trajectories from it. We avoid this
#         # by just making it never done.
#         dones &= active
#
#         new_trajs = trajectories_accum.add_steps_and_auto_finish(
#             acts,
#             obs,
#             rews,
#             dones,
#             infos,
#         )
#         trajectories.extend(new_trajs)
#
#         if sample_until(trajectories):
#             # Termination condition has been reached. Mark as inactive any
#             # environments where a trajectory was completed this timestep.
#             active &= ~dones
#
#     # Note that we just drop partial trajectories. This is not ideal for some
#     # algos; e.g. BC can probably benefit from partial trajectories, too.
#
#     # Each trajectory is sampled i.i.d.; however, shorter episodes are added to
#     # `trajectories` sooner. Shuffle to avoid bias in order. This is important
#     # when callees end up truncating the number of trajectories or transitions.
#     # It is also cheap, since we're just shuffling pointers.
#     rng.shuffle(trajectories)  # type: ignore[arg-type]
#
#     # Sanity checks.
#     for trajectory in trajectories:
#         n_steps = len(trajectory.acts)
#         # extra 1 for the end
#         exp_obs = (n_steps + 1,) + venv.observation_space.shape
#         real_obs = trajectory.obs.shape
#         assert real_obs == exp_obs, f"expected shape {exp_obs}, got {real_obs}"
#         exp_act = (n_steps,) + venv.action_space.shape
#         real_act = trajectory.acts.shape
#         assert real_act == exp_act, f"expected shape {exp_act}, got {real_act}"
#         exp_rew = (n_steps,)
#         real_rew = trajectory.rews.shape
#         assert real_rew == exp_rew, f"expected shape {exp_rew}, got {real_rew}"
#
#     return trajectories


def generate_trajectory(policy, env, sample_until: GenTrajTerminationFn, rng=None):
    """Currently forces environment to reset, due to Gymnasium not
    having a standardized internal observation saved data
    (the initial state is only accessed by resetting the environment)
    sample_until should be a function that takes in a trajectory and
    returns False if the episode should be terminated.

    env is mutated! (call env.reset())
    """
    policy_sampler = DiscretePolicySampler(policy, rng)
    state = env.reset()[0]
    # trajectories_accum = []
    # trajectories_accum.append(dict(obs=state))
    # trajectories = []
    states = [state]  # states will be one entry longer than actions and rewards
    actions = []
    rewards = []
    trajectory = None

    # state_reward = []
    active = True  # TODO: perhaps feed [] to sample_until instead. As is behavior matches imitation
    # for step in range(num_steps):
    while active:
        action = policy_sampler(state)
        next_state, reward, done, _, info = env.step(action)
        # print(state, action, next_state, reward)
        # breakpoint()

        # state_reward.append((state, action, reward))
        state = next_state

        actions.append(action)
        rewards.append(reward)
        states.append(state)

        trajectory = types.TrajectoryWithRew(  # Params copied by reference, so not that inefficient
            obs=states, acts=actions, rews=rewards, infos=None, terminal=done
        )

        active = sample_until(trajectory)

    assert trajectory is not None

    return trajectory


#
# @dataclasses.dataclass(frozen=True)
# class SARSATransitions(th_data.Dataset, Sequence[Mapping[str, np.ndarray]]):
#     """Batch of SARSA transitions: (s, a, r, s', a', done)."""
#
#     obs: Any
#     acts: Any
#     rews: np.ndarray | list[float]
#     next_obs: Any
#     next_acts: Any
#
#     def __len__(self) -> int:
#         return len(self.obs)
#
#     def __post_init__(self):
#         n = len(self.obs)
#         if not (
#             len(self.acts)
#             == len(self.rews)
#             == len(self.next_obs)
#             == len(self.next_acts)
#             == n
#         ):
#             raise ValueError("All arrays must have same length.")
#
#     def __getitem__(self, idx: int) -> Mapping[str, np.ndarray]:
#         return {
#             "obs": self.obs[idx],
#             "acts": self.acts[idx],
#             "rews": self.rews[idx],
#             "next_obs": self.next_obs[idx],
#             "next_acts": self.next_acts[idx],
#         }


def flatten_trajectory(traj: types.Trajectory) -> types.Transitions:
    """Convert TrajectoryWithRew into SARSATransitions for SARSA learning.

    Assumes `traj` has an extra 'do nothing' step at the end, so we can
    create (s, a, r, s', a') pairs for every timestep except the very last obs.
    """
    next_obs = traj.obs[1:]
    if traj.infos is None:
        # infos = np.array([{}] * len(traj))
        infos = [{}] * len(traj)
    else:
        infos = traj.infos
    dones = [False] * len(traj.acts)
    dones[-1] = traj.terminal

    return types.Transitions(
        obs=traj.obs[:-1],
        acts=traj.acts,
        next_obs=next_obs,
        infos=infos,
        dones=dones,
    )


# def flatten_trajectory(
#     trajectory: types.Trajectory,
# ) -> types.Transitions:
#     """Flatten a trajectory dictionary.
#
#     Args:
#         trajectory: trajectory
#
#     Returns:
#         The trajectory flattened into a single batch of Transitions.
#     """
#
#     # def all_of_type(key, desired_type):
#     #     return all(
#     #         isinstance(getattr(traj, key), desired_type) for traj in trajectories
#     #     )
#
#     # assert all_of_type("obs", types.DictObs) or all_of_type("obs", np.ndarray)
#     # assert all_of_type("acts", np.ndarray)
#
#     # mypy struggles without Any annotation here.
#     # The necessary constraints are enforced above.
#     # TODO: simplify the below as in SARSA faltten
#     keys = ["obs", "next_obs", "acts", "dones", "infos"]
#     parts: Mapping[str, list[Any]] = {key: [] for key in keys}
#
#     parts["acts"].append(trajectory.acts)
#
#     obs = trajectory.obs
#     parts["obs"].append(obs[:-1])
#     parts["next_obs"].append(obs[1:])
#
#     dones = np.zeros(len(trajectory.acts), dtype=bool)
#     dones[-1] = trajectory.terminal
#     parts["dones"].append(dones)
#
#     if trajectory.infos is None:
#         infos = np.array([{}] * len(trajectory))
#     else:
#         infos = trajectory.infos
#     parts["infos"].append(infos)
#
#     cat_parts = {
#         key: types.concatenate_maybe_dictobs(part_list)
#         for key, part_list in parts.items()
#     }
#     lengths = set(map(len, cat_parts.values()))
#     assert len(lengths) == 1, f"expected one length, got {lengths}"
#     breakpoint()
#     return types.Transitions(**cat_parts)
#


def flatten_trajectory_with_rew(
    trajectory: types.TrajectoryWithRew,
) -> types.TransitionsWithRew:
    transitions = flatten_trajectory(trajectory)
    return types.TransitionsWithRew(  # TODO: check
        **types.dataclass_quick_asdict(transitions),
        rews=trajectory.rews,
    )


def flatten_trajectory_sarsa(traj: types.TrajectoryWithRew) -> types.SARSATransitions:
    """Convert TrajectoryWithRew into SARSATransitions for SARSA learning.

    Assumes `traj` has an extra 'do nothing' step at the end, so we can
    create (s, a, r, s', a') pairs for every timestep except the very last obs.
    """
    n = len(traj)
    obs = traj.obs[:n]
    acts = traj.acts[:n]
    rews = traj.rews[:n]
    next_obs = traj.obs[1 : n + 1]
    next_acts = copy.copy(acts)
    next_acts.pop(0)
    next_acts.append(None)
    dones = [False] * n
    dones[-1] = traj.terminal

    return types.SARSATransitions(
        obs=obs,
        acts=acts,
        rews=rews,
        next_obs=next_obs,
        next_acts=next_acts,
        dones=dones,
    )


# def flatten_trajectory2(traj, exclude_keys=None)
#     """New implementation. Allows flexible choice of keys. Work in progress."""
#     next_obs = traj.obs[1:]
#     if traj.infos is None:
#         infos = [{}] * len(traj)
#     else:
#         infos = traj.infos
#     dones = [False] * len(traj.acts)
#     dones[-1] = traj.terminal
#     if hasattr(traj, 'rews'):
#         return types.TransitionsWithRew(
#             obs=traj.obs[:-1],
#             acts=traj.acts,
#             next_obs=next_obs,
#             infos=infos,
#             dones=dones,
#             rews=traj.rews,
#         )
#
#     return types.Transitions(
#         obs=traj.obs[:-1],
#         acts=traj.acts,
#         next_obs=next_obs,
#         infos=infos,
#         dones=dones,
#     )

# def sarsa_collate_fn(
#     batch: Sequence[Mapping[str, np.ndarray]],
# ) -> Mapping[str, np.ndarray]:
#     """Collate SARSA transitions for PyTorch DataLoader."""
#     obs = np.stack([b["obs"] for b in batch])
#     acts = np.stack([b["acts"] for b in batch])
#     rews = np.stack([b["rews"] for b in batch])
#     next_obs = np.stack([b["next_obs"] for b in batch])
#     next_acts = np.stack([b["next_acts"] for b in batch])
#     dones = np.stack([b["dones"] for b in batch])
#     infos = [b["infos"] for b in batch]  # keep as list of dicts
#     return {
#         "obs": obs,
#         "acts": acts,
#         "rews": rews,
#         "next_obs": next_obs,
#         "next_acts": next_acts,
#         "dones": dones,
#         "infos": infos,
#     }


## Copied from imitation

# def flatten_trajectories(
#     trajectories: Iterable[types.Trajectory],
# ) -> types.Transitions:
#     """Flatten a series of trajectory dictionaries into arrays.
#
#     Args:
#         trajectories: list of trajectories.
#
#     Returns:
#         The trajectories flattened into a single batch of Transitions.
#     """
#
#     def all_of_type(key, desired_type):
#         return all(
#             isinstance(getattr(traj, key), desired_type) for traj in trajectories
#         )
#
#     assert all_of_type("obs", types.DictObs) or all_of_type("obs", np.ndarray)
#     assert all_of_type("acts", np.ndarray)
#
#     # mypy struggles without Any annotation here.
#     # The necessary constraints are enforced above.
#     keys = ["obs", "next_obs", "acts", "dones", "infos"]
#     parts: Mapping[str, List[Any]] = {key: [] for key in keys}
#     for traj in trajectories:
#         parts["acts"].append(traj.acts)
#
#         obs = traj.obs
#         parts["obs"].append(obs[:-1])
#         parts["next_obs"].append(obs[1:])
#
#         dones = np.zeros(len(traj.acts), dtype=bool)
#         dones[-1] = traj.terminal
#         parts["dones"].append(dones)
#
#         if traj.infos is None:
#             infos = np.array([{}] * len(traj))
#         else:
#             infos = traj.infos
#         parts["infos"].append(infos)
#
#     cat_parts = {
#         key: types.concatenate_maybe_dictobs(part_list)
#         for key, part_list in parts.items()
#     }
#     lengths = set(map(len, cat_parts.values()))
#     assert len(lengths) == 1, f"expected one length, got {lengths}"
#     return types.Transitions(**cat_parts)
#
#
#
# def flatten_trajectories_with_rew(
#     trajectories: Sequence[types.TrajectoryWithRew],
# ) -> types.TransitionsWithRew:
#     transitions = flatten_trajectories(trajectories)
#     rews = np.concatenate([traj.rews for traj in trajectories])
#     return types.TransitionsWithRew(
#         **types.dataclass_quick_asdict(transitions),
#         rews=rews,
#     )
#
#
#
# def generate_transitions(
#     policy: AnyPolicy,
#     venv: VecEnv,
#     n_timesteps: int,
#     rng: np.random.Generator,
#     *,
#     truncate: bool = True,
#     **kwargs: Any,
# ) -> types.TransitionsWithRew:
#     """Generate obs-action-next_obs-reward tuples.
#
#     Args:
#         policy: Can be any of the following:
#             - A stable_baselines3 policy or algorithm trained on the gym environment
#             - A Callable that takes an ndarray of observations and returns an ndarray
#             of corresponding actions
#             - None, in which case actions will be sampled randomly
#         venv: The vectorized environments to interact with.
#         n_timesteps: The minimum number of timesteps to sample.
#         rng: The random state to use for sampling trajectories.
#         truncate: If True, then drop any additional samples to ensure that exactly
#             `n_timesteps` samples are returned.
#         **kwargs: Passed-through to generate_trajectories.
#
#     Returns:
#         A batch of Transitions. The length of the constituent arrays is guaranteed
#         to be at least `n_timesteps` (if specified), but may be greater unless
#         `truncate` is provided as we collect data until the end of each episode.
#     """
#     traj = generate_trajectories(
#         policy,
#         venv,
#         sample_until=make_min_timesteps(n_timesteps),
#         rng=rng,
#         **kwargs,
#     )
#     transitions = flatten_trajectories_with_rew(traj)
#     if truncate and n_timesteps is not None:
#         as_dict = types.dataclass_quick_asdict(transitions)
#         truncated = {k: arr[:n_timesteps] for k, arr in as_dict.items()}
#         transitions = types.TransitionsWithRew(**truncated)
#     return transitions
#
#
#
# [docs]
# def rollout(
#     policy: AnyPolicy,
#     venv: VecEnv,
#     sample_until: GenTrajTerminationFn,
#     rng: np.random.Generator,
#     *,
#     unwrap: bool = True,
#     exclude_infos: bool = True,
#     verbose: bool = True,
#     **kwargs: Any,
# ) -> Sequence[types.TrajectoryWithRew]:
#     """Generate policy rollouts.
#
#     This method is a wrapper of generate_trajectories that allows
#     the user to additionally replace the rewards and observations with the original
#     values if the environment is wrapped, to exclude the infos from the
#     trajectories, and to print summary statistics of the rollout.
#
#     The `.infos` field of each Trajectory is set to `None` to save space.
#
#     Args:
#         policy: Can be any of the following:
#             1) A stable_baselines3 policy or algorithm trained on the gym environment.
#             2) A Callable that takes an ndarray of observations and returns an ndarray
#             of corresponding actions.
#             3) None, in which case actions will be sampled randomly.
#         venv: The vectorized environments.
#         sample_until: End condition for rollout sampling.
#         rng: Random state to use for sampling.
#         unwrap: If True, then save original observations and rewards (instead of
#             potentially wrapped observations and rewards) by calling
#             `unwrap_traj()`.
#         exclude_infos: If True, then exclude `infos` from pickle by setting
#             this field to None. Excluding `infos` can save a lot of space during
#             pickles.
#         verbose: If True, then print out rollout stats before saving.
#         **kwargs: Passed through to `generate_trajectories`.
#
#     Returns:
#         Sequence of trajectories, satisfying `sample_until`. Additional trajectories
#         may be collected to avoid biasing process towards short episodes; the user
#         should truncate if required.
#     """
#     trajs = generate_trajectories(
#         policy,
#         venv,
#         sample_until,
#         rng=rng,
#         **kwargs,
#     )
#     if unwrap:
#         trajs = [unwrap_traj(traj) for traj in trajs]
#     if exclude_infos:
#         trajs = [dataclasses.replace(traj, infos=None) for traj in trajs]
#     if verbose:
#         stats = rollout_stats(trajs)
#         logging.info(f"Rollout stats: {stats}")
#     return trajs
