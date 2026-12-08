"""
Largely taken from HumanCompatibleAI/imitation. TODO: properly cite and check
license.

Types and helper methods for transitions and trajectories."""

import collections
import dataclasses
import itertools
import numbers
import os
import warnings
from typing import (Any, Callable, Dict, Iterable, Iterator, List, Mapping,
                    Optional, Sequence, Tuple, TypedDict, TypeVar, Union,
                    overload)

import numpy as np

T = TypeVar("T")

AnyPath = Union[str, bytes, os.PathLike]
AnyTensor = Union[np.array]


@dataclasses.dataclass(frozen=True)
class DictObs:
    """Stores observations from an environment with a dictionary observation space.

    Provides an interface that is similar to observations in a numpy array.
    Length, slicing, indexing, and iterating operations will operate on the first
    dimension of the constituent arrays, as they would for observations in a single
    array.

    There are also utility functions for mapping / stacking / concatenating
    lists of dictobs.
    """

    _d: Dict[str, np.ndarray]

    @classmethod
    def from_obs_list(cls, obs_list: List[Dict[str, np.ndarray]]) -> "DictObs":
        """Stacks the observation list into a single DictObs."""
        return cls.stack(map(cls, obs_list))

    def __post_init__(self):
        if not all(
            isinstance(v, (np.ndarray, numbers.Number)) for v in self._d.values()
        ):
            raise TypeError("Values must be NumPy arrays")

    def __len__(self):
        """Returns the first dimension of constituent arrays.

        Only defined if there is at least one array, and all arrays have the same
        length of first dimension. Otherwise raises ValueError.

        Len of a DictObs usually represents number of timesteps, or number of
        environments in a VecEnv.

        Use `dict_len` to get the number of entries in the dictionary.

        Raises:
            RuntimeError: if the arrays have different lengths or there are no arrays.

        Returns:
            The length (first dimension) of the constituent arrays
        """
        lens = set(len(v) for v in self._d.values())
        if len(lens) == 1:
            return lens.pop()
        elif len(lens) == 0:
            raise RuntimeError("Length not defined as DictObs is empty")
        else:
            raise RuntimeError(
                f"Length not defined; arrays have conflicting first dimensions: {lens}",
            )

    @property
    def dict_len(self):
        """Returns the number of arrays in the DictObs."""
        return len(self._d)

    def __getitem__(
        self,
        key: Union[int, slice, Tuple[Union[int, slice], ...]],
    ) -> "DictObs":
        """Indexes or slices each array.

        See `.get` for accessing a value from the underlying dictionary.

        Note that it will still return singleton values as np.arrays, not scalars,
        to be consistent with DictObs type signature.

        Args:
            key: a single slice

        Returns:
            A new DictObj object with each array indexed.
        """
        # asarray handles case where we slice to a single array element.
        return self.__class__({k: np.asarray(v[key]) for k, v in self._d.items()})

    def __iter__(self) -> Iterator["DictObs"]:
        """Iterates over the first dimension of each array.

        Raises:
            ValueError if len() is not defined.

        Returns:
            Iterator of dictobjs by first dimension.
        """
        return (self[i] for i in range(len(self)))

    def __eq__(self, other):
        if not isinstance(other, self.__class__):
            return False
        if not self.keys() == other.keys():
            return False
        return all(np.array_equal(self.get(k), other.get(k)) for k in self.keys())

    @property
    def shape(self) -> Dict[str, Tuple[int, ...]]:
        """Returns a dictionary with shape-tuples in place of the arrays."""
        return {k: v.shape for k, v in self.items()}

    @property
    def dtype(self) -> Dict[str, np.dtype]:
        """Returns a dictionary with dtype-tuples in place of the arrays."""
        return {k: v.dtype for k, v in self.items()}

    def keys(self):
        return self._d.keys()

    def values(self):
        return self._d.values()

    def items(self):
        return self._d.items()

    def __contains__(self, key):
        return key in self._d

    def get(self, key: str) -> np.ndarray:
        """Returns the array for the given key, or raises KeyError."""
        return self._d[key]

    def unwrap(self) -> Dict[str, np.ndarray]:
        """Returns a copy of the underlying dictionary (arrays are not copied)."""
        return dict(self._d)

    def map_arrays(self, fn: Callable[[np.ndarray], np.ndarray]) -> "DictObs":
        """Returns a new DictObs with `fn` applied to every array."""
        return self.__class__({k: fn(v) for k, v in self.items()})

    @staticmethod
    def _unravel(dictobs_list: Iterable["DictObs"]) -> Dict[str, List[np.ndarray]]:
        """Converts a list of DictObs into a dictionary of lists of arrays."""
        it1, it2 = itertools.tee(dictobs_list)
        # assert all have same keys
        key_set = set(frozenset(obs.keys()) for obs in it1)
        if len(key_set) == 0:
            raise ValueError("Empty list of DictObs")
        if not len(key_set) == 1:
            raise ValueError(f"Inconsistent keys: {key_set}")

        unraveled: Dict[str, List[np.ndarray]] = collections.defaultdict(list)
        for ob_dict in it2:
            for k, array in ob_dict._d.items():
                unraveled[k].append(array)
        return unraveled

    @classmethod
    def stack(cls, dictobs_list: Iterable["DictObs"], axis=0) -> "DictObs":
        """Returns a single dictobs stacking the arrays by key."""
        return cls(
            {
                k: np.stack(arr_list, axis=axis)
                for k, arr_list in cls._unravel(dictobs_list).items()
            },
        )

    @classmethod
    def concatenate(cls, dictobs_list: Iterable["DictObs"], axis=0) -> "DictObs":
        """Returns a single dictobs concatenating the arrays by key."""
        return cls(
            {
                k: np.concatenate(arr_list, axis=axis)
                for k, arr_list in cls._unravel(dictobs_list).items()
            },
        )


# DictObs utilities


Observation = Union[np.ndarray, DictObs]
ObsVar = TypeVar("ObsVar", np.ndarray, DictObs)


def assert_not_dictobs(x: Observation) -> np.ndarray:
    """Typeguard to assert `x` is an array, not a DictObs."""
    assert not isinstance(x, DictObs), "Dictionary observations are not supported here."
    return x


def concatenate_maybe_dictobs(arrs: List[ObsVar]) -> ObsVar:
    """Concatenates a list of observations appropriately (depending on type)."""
    assert len(arrs) > 0
    if isinstance(arrs[0], DictObs):
        return DictObs.concatenate(arrs)
    else:
        return np.concatenate(arrs)


def stack_maybe_dictobs(arrs: List[ObsVar]) -> ObsVar:
    """Stacks a list of observations appropriately (depending on type)."""
    assert len(arrs) > 0
    if isinstance(arrs[0], DictObs):
        return DictObs.stack(arrs)
    else:
        return np.stack(arrs)


# the following overloads have a type error as a DictObs matches both definitions, but
# the return types are incompatible. Ideally T would exclude DictObs but that's not
# possible.
@overload
def maybe_unwrap_dictobs(  # type: ignore[misc]
    maybe_dictobs: DictObs,
) -> Dict[str, np.ndarray]: ...


@overload
def maybe_unwrap_dictobs(maybe_dictobs: T) -> T: ...


def maybe_unwrap_dictobs(maybe_dictobs):
    """Unwraps if a DictObs, otherwise returns the object."""
    if isinstance(maybe_dictobs, DictObs):
        return maybe_dictobs.unwrap()
    else:
        if not isinstance(maybe_dictobs, (np.ndarray, int)):
            warnings.warn(f"trying to unwrap object of type {type(maybe_dictobs)}")
        return maybe_dictobs


@overload
def maybe_wrap_in_dictobs(obs: Union[Dict[str, np.ndarray], DictObs]) -> DictObs: ...


@overload
def maybe_wrap_in_dictobs(obs: np.ndarray) -> np.ndarray: ...


def maybe_wrap_in_dictobs(
    obs: Union[Dict[str, np.ndarray], np.ndarray, DictObs],
) -> Observation:
    """Converts an observation into a DictObs, if necessary."""
    if isinstance(obs, dict):
        return DictObs(obs)
    else:
        if not isinstance(obs, (np.ndarray, DictObs, float, int)):
            warnings.warn(f"tried to wrap {type(obs)} as an observation")
        return obs


def map_maybe_dict(fn, maybe_dict):
    """Either maps fn over dictionary values or applies fn to `maybe_dict`.

    Args:
        fn: function to apply. Must take a single argument.
        maybe_dict: either a dict or a value that can be passed to fn.

    Returns:
        Either a dict (if maybe_dict was a dict) or `fn(maybe_dict)`.
    """
    if isinstance(maybe_dict, dict):
        return {k: fn(v) for k, v in maybe_dict.items()}
    else:
        return fn(maybe_dict)


class TransitionMappingNoNextObs(TypedDict):
    """Dictionary with `obs` and `acts`."""

    obs: Union[Observation, np.array]
    acts: AnyTensor


# inheritance with total=False so these are not required
class TransitionMapping(TransitionMappingNoNextObs, total=False):
    """Dictionary with `obs` and `acts`, maybe also `next_obs`, `dones`, `rew`."""

    next_obs: Union[Observation, np.array]
    dones: AnyTensor
    rew: AnyTensor


def dataclass_quick_asdict(obj) -> Dict[str, Any]:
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


@dataclasses.dataclass(frozen=True)
class Trajectory:
    """A trajectory, e.g. a one episode rollout from a policy."""

    obs: Any  # TODO
    """Observations, shape (trajectory_len + 1, ) + observation_shape."""

    acts: Any  # TODO
    """Actions, shape (trajectory_len, ) + action_shape."""

    infos: Optional[np.ndarray]  # TODO?
    """An array of info dicts, shape (trajectory_len, ).

    The info dict is returned by some environments `step()` and contains auxiliary
    diagnostic information. For example the monitor wrapper adds an info dict
    to the last step of each episode containing the episode return and length.
    """

    terminal: bool
    """Does this trajectory (fragment) end in a terminal state?

    Episodes are always terminal. Trajectory fragments are also terminal when they
    contain the final state of an episode (even if missing the start of the episode).
    """

    def __len__(self) -> int:
        """Returns number of transitions, equal to the number of actions."""
        return len(self.acts)

    def __hash__(self) -> int:
        obs_hash = hash(tuple(self.obs))
        acts_hash = hash(tuple(self.acts))
        infos_hash = hash(tuple(self.infos)) if self.infos is not None else hash(None)
        return hash((obs_hash, acts_hash, infos_hash, self.terminal))

    def __eq__(self, other) -> bool:
        if not isinstance(other, Trajectory):
            return False

        # Compare obs
        if isinstance(self.obs, np.ndarray) or isinstance(other.obs, np.ndarray):
            if not np.array_equal(self.obs, other.obs):
                return False
        else:
            if self.obs != other.obs:
                return False

        # Compare acts
        if isinstance(self.acts, np.ndarray) or isinstance(other.acts, np.ndarray):
            if not np.array_equal(self.acts, other.acts):
                return False
        else:
            if self.acts != other.acts:
                return False

        # Compare infos, treating None as [{}] * len(self)
        self_infos = [{}] * len(self) if self.infos is None else self.infos
        other_infos = [{}] * len(other) if other.infos is None else other.infos
        if isinstance(self_infos, np.ndarray) or isinstance(other_infos, np.ndarray):
            if not np.array_equal(self_infos, other_infos):
                return False
        else:
            if self_infos != other_infos:
                return False

        # Compare terminal
        if self.terminal != other.terminal:
            return False

        return True

    # def __eq__(self, other) -> bool: # TODO
    #     if not isinstance(other, Trajectory):
    #         return False
    #
    #     dict_self = dataclass_quick_asdict(self)
    #     dict_other = dataclass_quick_asdict(other)
    #     # Trajectory objects may still have different keys if different subclasses
    #     if dict_self.keys() != dict_other.keys():
    #         return False
    #
    #     if len(self) != len(other):
    #         # Short-circuit: if trajectories are of different length, then unequal.
    #         # Redundant as later checks would catch this, but speeds up common case.
    #         return False
    #
    #     for k, self_v in dict_self.items():
    #         other_v = dict_other[k]
    #         if k == "infos":
    #             # Treat None equivalent to sequence of empty dicts
    #             self_v = [{}] * len(self) if self_v is None else self_v
    #             other_v = [{}] * len(other) if other_v is None else other_v
    #         if isinstance(self_v, DictObs):
    #             if not self_v == other_v:
    #                 return False
    #         if not np.array_equal(self_v, other_v):
    #             return False
    #
    #     return True

    def __post_init__(self):
        """Performs input validation: check shapes are as specified in docstring."""
        if len(self.obs) != len(self.acts) + 1:
            raise ValueError(
                "expected one more observations than actions: "
                f"{len(self.obs)} != {len(self.acts)} + 1",
            )
        if self.infos is not None and len(self.infos) != len(self.acts):
            raise ValueError(
                "infos when present must be present for each action: "
                f"{len(self.infos)} != {len(self.acts)}",
            )
        if len(self.acts) == 0:
            raise ValueError("Degenerate trajectory: must have at least one action.")

    def __setstate__(self, state):
        if "terminal" not in state:
            warnings.warn(
                "Loading old version of Trajectory."
                "Support for this will be removed in future versions.",
                DeprecationWarning,
            )
            state["terminal"] = True
        self.__dict__.update(state)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            n = len(range(*idx.indices(len(self.acts))))
            start = idx.start if idx.start is not None else 0
            terminal = (
                self.terminal
                if (idx.stop is None or idx.stop >= len(self.acts))
                else False
            )
            infos = None if self.infos is None else self.infos[idx]
            return type(self)(
                obs=self.obs[start : start + n + 1],
                acts=self.acts[idx],
                infos=infos,
                terminal=terminal,
            )
        raise TypeError("Indexing must be a slice")


def _rews_validation(rews: np.ndarray | list[float], acts: Any):  # TODO
    if len(rews) != len(acts):
        raise ValueError(
            "rewards must be 1D array, one entry for each action: "
            f"{len(rews)} != ({len(acts)},)",
        )
    # if not np.issubdtype(rews.dtype, np.floating): # TODO
    #     raise ValueError(f"rewards dtype {rews.dtype} not a float")


import heapq
from dataclasses import dataclass, field
from typing import Any, List


@dataclass(order=True)
class ScoredItem:
    score: float
    item: Any = field(compare=False)


class TopK:
    """Example usage:
    topk = TopK(3)
    topk.add("apple", 5)
    topk.add("banana", 7)
    topk.add("cherry", 3)
    topk.add("date", 10)
    topk.add("elderberry", 6)

    for si in topk.get_sorted():
        print(si.item, si.score)
    """

    def __init__(self, k: int, score_thr=None):
        self.k = k
        self._heap: List[ScoredItem] = []
        if score_thr is None:
            self.score_thr = -float("inf")
        else:
            self.score_thr = score_thr

    def add(self, item: Any, score: float):
        if score <= self.score_thr:
            return
        scored_item = ScoredItem(score, item)
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, scored_item)
        else:
            # Push new item and pop smallest if necessary
            heapq.heappushpop(self._heap, scored_item)

    def get_sorted(self) -> List[ScoredItem]:
        # Returns items sorted in descending order by score
        return sorted(self._heap, key=lambda x: x.score, reverse=True)

    def get_items(self) -> List[Any]:
        """Return the objects, sorted by score high → low."""
        return [si.item for si in self.get_sorted()]

    def get_scores(self) -> List[float]:
        """Return the scores (like dict values), sorted high → low."""
        return [si.score for si in self.get_sorted()]

    def __repr__(self) -> str:
        pairs = ", ".join(f"{repr(si.item)}: {si.score}" for si in self.get_sorted())
        return f"TopK(k={self.k}, {{{pairs}}})"

    def __len__(self) -> int:
        """Returns the number of items in the top-k."""
        return len(self._heap)


@dataclasses.dataclass(frozen=True, eq=False)
class TrajectoryWithRew(Trajectory):
    """A `Trajectory` that additionally includes reward information."""

    rews: np.ndarray | list[float]
    """Reward, shape (trajectory_len, ). dtype float."""

    def __post_init__(self):
        """Performs input validation, including for rews."""
        super().__post_init__()
        _rews_validation(self.rews, self.acts)

    def __eq__(self, other) -> bool:
        if not isinstance(other, TrajectoryWithRew):
            return False
        return super().__eq__(other) and tuple(self.rews) == tuple(other.rews)

    def __hash__(self) -> int:
        return hash((super().__hash__(), tuple(self.rews)))

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            n = len(range(*idx.indices(len(self.acts))))
            start = idx.start if idx.start is not None else 0
            return TrajectoryWithRew(
                obs=self.obs[start : start + n + 1],
                acts=self.acts[idx],
                infos=None if self.infos is None else self.infos[idx],
                terminal=(
                    self.terminal
                    if (idx.stop is None or idx.stop >= len(self.acts))
                    else False
                ),
                rews=self.rews[idx],
            )
        raise TypeError("Indexing must be a slice")


Pair = Tuple[T, T]
TrajectoryPair = Pair[Trajectory]
TrajectoryWithRewPair = Pair[TrajectoryWithRew]


TransitionsMinimalSelf = TypeVar("TransitionsMinimalSelf", bound="TransitionsMinimal")


@dataclasses.dataclass(frozen=True)
class TransitionsMinimal(Sequence[Mapping[str, np.ndarray]]):
    """A Torch-compatible `Dataset` of obs-act transitions.

    This class and its subclasses are usually instantiated via
    `imitation.data.rollout.flatten_trajectories`.

    Indexing an instance `trans` of TransitionsMinimal with an integer `i`
    returns the `i`th `Dict[str, np.ndarray]` sample, whose keys are the field
    names of each dataclass field and whose values are the ith elements of each field
    value.

    Slicing returns a possibly empty instance of `TransitionsMinimal` where each
    field has been sliced.
    """

    obs: Any  # TODO
    """
    Previous observations. Shape: (batch_size, ) + observation_shape.

    The i'th observation `obs[i]` in this array is the observation seen
    by the agent when choosing action `acts[i]`. `obs[i]` is not required to
    be from the timestep preceding `obs[i+1]`.
    """

    acts: Any  # TODO
    """Actions. Shape: (batch_size,) + action_shape."""

    infos: list
    """List of info dicts. Shape: (batch_size,)."""

    def __len__(self) -> int:
        """Returns number of transitions. Always positive."""
        return len(self.obs)

    def __post_init__(self):
        """Performs input validation: check shapes & dtypes match docstring.

        Also make array values read-only.

        Raises:
            ValueError: if batch size (array length) is inconsistent
                between `obs`, `acts` and `infos`.
        """
        for val in vars(self).values():
            if isinstance(val, np.ndarray):
                val.setflags(write=False)

        if len(self.obs) != len(self.acts):
            raise ValueError(
                "obs and acts must have same number of timesteps: "
                f"{len(self.obs)} != {len(self.acts)}",
            )

        if len(self.infos) != len(self.obs):
            raise ValueError(
                "obs and infos must have same number of timesteps: "
                f"{len(self.obs)} != {len(self.infos)}",
            )

    # TODO(adam): uncomment below once pytype bug fixed in
    # issue https://github.com/google/pytype/issues/1108
    # @overload
    # def __getitem__(self: T, key: slice) -> T:
    #     pass  # pragma: no cover
    #
    # @overload
    # def __getitem__(self, key: int) -> Mapping[str, np.ndarray]:
    #     pass  # pragma: no cover

    @overload
    def __getitem__(self, key: int) -> Mapping[str, np.ndarray]:
        pass

    @overload
    def __getitem__(self: TransitionsMinimalSelf, key: slice) -> TransitionsMinimalSelf:
        pass

    def __getitem__(self, key):
        """See TransitionsMinimal docstring for indexing and slicing semantics."""
        d = dataclass_quick_asdict(self)
        d_item = {k: v[key] for k, v in d.items()}

        if isinstance(key, slice):
            # Return type is the same as this dataclass. Replace field value with
            # slices.
            return dataclasses.replace(self, **d_item)
        else:
            assert isinstance(key, int)
            # Return type is a dictionary. Array values have no batch dimension.
            #
            # Dictionary of np.ndarray values is a convenient
            # torch.util.data.Dataset return type, as a torch.util.data.DataLoader
            # taking in this `Dataset` as its first argument knows how to
            # automatically concatenate several dictionaries together to make
            # a single dictionary batch with `torch.Tensor` values.
            return d_item

    def extend(self, other_trans):
        self.obs.extend(other_trans.obs)
        self.acts.extend(other_trans.acts)
        if self.infos is not None:
            self.infos.extend(other_trans.infos)


@dataclasses.dataclass(frozen=True)
class Transitions(TransitionsMinimal):
    """A batch of obs-act-obs-done transitions."""

    next_obs: Any
    """New observation. Shape: (batch_size, ) + observation_shape.

    The i'th observation `next_obs[i]` in this array is the observation
    after the agent has taken action `acts[i]`.

    Invariants:
        * `next_obs.dtype == obs.dtype`
        * `len(next_obs) == len(obs)`
    """

    dones: np.ndarray | list[bool]  # TODO: maybe remove ndarray (for extend)
    """
    Boolean array indicating episode termination. Shape: (batch_size, ).

    `done[i]` is true iff `next_obs[i]` the last observation of an episode.
    """

    def __post_init__(self):
        """Performs input validation: check shapes & dtypes match docstring."""
        super().__post_init__()
        # TODO: bring these back in
        # if self.obs.shape != self.next_obs.shape:
        #     raise ValueError(
        #         "obs and next_obs must have same shape: "
        #         f"{self.obs.shape} != {self.next_obs.shape}",
        #     )
        # if self.obs.dtype != self.next_obs.dtype:
        #     raise ValueError(
        #         "obs and next_obs must have the same dtype: "
        #         f"{self.obs.dtype} != {self.next_obs.dtype}",
        #     )
        # if self.dones.shape != (len(self.acts),):
        #     raise ValueError(
        #         "dones must be 1D array, one entry for each timestep: "
        #         f"{self.dones.shape} != ({len(self.acts)},)",
        #     )
        # if self.dones.dtype != bool:
        #     raise ValueError(f"dones must be boolean, not {self.dones.dtype}")

    def extend(self, other_trans):
        self.obs.extend(other_trans.obs)
        self.acts.extend(other_trans.acts)
        self.infos.extend(other_trans.infos)
        self.dones.extend(other_trans.dones)


@dataclasses.dataclass(frozen=True)
class TransitionsWithRew(Transitions):
    """A batch of obs-act-obs-rew-done transitions."""

    rews: np.ndarray | list[float]
    """
    Reward. Shape: (batch_size, ). dtype float.

    The reward `rew[i]` at the i'th timestep is received after the
    agent has taken action `acts[i]`.
    """

    def __post_init__(self):
        """Performs input validation, including for rews."""
        super().__post_init__()
        _rews_validation(self.rews, self.acts)


@dataclasses.dataclass(frozen=True)
class SARSATransitions(Sequence[Mapping[str, np.ndarray]]):
    """Batch of SARSA transitions: (s, a, r, s', a', done).
    TODO: Inherit from TransitionsMinimal or others."""

    obs: Any
    acts: Any
    rews: np.ndarray | list[float]
    next_obs: Any
    next_acts: Any
    dones: Any

    def __len__(self) -> int:
        return len(self.obs)

    def __post_init__(self):
        n = len(self.obs)
        if not (
            len(self.acts)
            == len(self.rews)
            == len(self.next_obs)
            == len(self.next_acts)
            == len(self.dones)
            == n
        ):
            raise ValueError("All arrays must have same length.")

    def __getitem__(self, idx: int) -> Mapping[str, np.ndarray]:
        return {
            "obs": self.obs[idx],
            "acts": self.acts[idx],
            "rews": self.rews[idx],
            "next_obs": self.next_obs[idx],
            "next_acts": self.next_acts[idx],
            "dones": self.dones[idx],
        }

    def extend(self, other_trans):
        self.obs.extend(other_trans.obs)
        self.acts.extend(other_trans.acts)
        self.rews.extend(other_trans.rews)
        self.infos.extend(other_trans.infos)
        self.dones.extend(other_trans.infos)
