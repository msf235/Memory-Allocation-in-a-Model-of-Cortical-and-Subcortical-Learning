from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generator, Iterable, Iterator, Mapping, Sequence, Union

import numpy as np
from gymnasium import spaces
from gymnasium.spaces.discrete import Discrete
from gymnasium.spaces.space import MaskNDArray, Space


@dataclass(frozen=True)
class Position:
    x: int
    y: int

    def __add__(self, delta: DeltaPosition) -> "Position":
        return Position(x=self.x + delta.dx, y=self.y + delta.dy)

    def __sub__(self, other: "Position") -> DeltaPosition:
        return DeltaPosition(dx=self.x - other.x, dy=self.y - other.y)

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.int64)

    @staticmethod
    def from_array(arr: np.ndarray) -> "Position":
        return Position(x=int(arr[0]), y=int(arr[1]))

    def copy(self) -> "Position":
        return Position(x=self.x, y=self.y)

    def __iter__(self):
        yield self.x
        yield self.y

    def __array__(self, dtype=None) -> np.ndarray:
        arr = np.array([self.x, self.y], dtype=np.int64)
        return arr if dtype is None else arr.astype(dtype)

    def __repr__(self) -> str:
        return f"Position(x={self.x}, y={self.y})"


@dataclass(frozen=True)
class DeltaPosition:
    dx: int
    dy: int

    def __add__(self, other: Any) -> Any:
        if isinstance(other, DeltaPosition):
            return DeltaPosition(dx=self.dx + other.dx, dy=self.dy + other.dy)
        elif isinstance(other, Position):
            return Position(x=self.dx + other.x, y=self.dy + other.y)
        return NotImplemented

    def __neg__(self) -> "DeltaPosition":
        return DeltaPosition(dx=-self.dx, dy=-self.dy)

    def __sub__(self, other: "DeltaPosition") -> "DeltaPosition":
        return DeltaPosition(dx=self.dx - other.dx, dy=self.dy - other.dy)

    def to_array(self) -> np.ndarray:
        return np.array([self.dx, self.dy], dtype=np.int64)

    def __iter__(self):
        yield self.dx
        yield self.dy

    def __array__(self, dtype=None) -> np.ndarray:
        arr = np.array([self.dx, self.dy], dtype=np.int64)
        return arr if dtype is None else arr.astype(dtype)

    def __repr__(self) -> str:
        return f"DeltaPosition(dx={self.dx}, dy={self.dy})"


class PositionSpace(Space[Position]):
    def __init__(
        self,
        nvec: Sequence[int],
        dtype: type[np.integer[Any]] = np.int64,
        seed: int | np.random.Generator | None = None,
        start: Sequence[int] | None = None,
    ):
        self.dtype = np.dtype(dtype)
        if not np.issubdtype(self.dtype, np.integer):
            raise ValueError("PositionSpace only supports integer dtypes.")

        self.nvec = np.array(nvec, dtype=self.dtype)
        if start is not None:
            self.start = np.array(start, dtype=self.dtype)
        else:
            self.start = np.zeros_like(self.nvec)

        assert self.nvec.shape == self.start.shape
        assert (self.nvec > 0).all()

        self._shape = self.nvec.shape
        super().__init__(shape=(), dtype=object, seed=seed)

    def sample(
        self,
        mask: tuple[MaskNDArray, ...] | None = None,
        probability: tuple[MaskNDArray, ...] | None = None,
    ) -> Position:
        if mask is not None and probability is not None:
            raise ValueError("Only one of mask or probability can be used.")

        if mask is not None:
            sampled = self._apply_mask(mask, self.nvec, self.start, "mask")
        elif probability is not None:
            sampled = self._apply_mask(
                probability, self.nvec, self.start, "probability"
            )
        else:
            sampled = (self.np_random.random(self.nvec.shape) * self.nvec).astype(
                self.dtype
            ) + self.start

        return Position.from_array(np.array(sampled, dtype=self.dtype))

    def _apply_mask(
        self,
        sub_mask: MaskNDArray | tuple[MaskNDArray, ...],
        sub_nvec: Sequence[int],
        sub_start: Sequence[int],
        mask_type: str,
    ) -> list[int]:
        assert isinstance(sub_mask, tuple), "mask must be a tuple of arrays"
        assert len(sub_mask) == len(sub_nvec)

        sampled = []
        for m, n, s in zip(sub_mask, sub_nvec, sub_start):
            if mask_type == "mask":
                if np.any(m == 1):
                    val = self.np_random.choice(np.where(m == 1)[0]) + s
                else:
                    val = s
            elif mask_type == "probability":
                assert np.isclose(np.sum(m), 1.0)
                val = self.np_random.choice(np.arange(n), p=m) + s
            else:
                raise ValueError("Unsupported mask type.")
            sampled.append(int(val))
        return sampled

    def contains(self, x: Any) -> bool:
        if isinstance(x, Position):
            arr = x.to_array()
        elif isinstance(x, Sequence):
            arr = np.array(x, dtype=self.dtype)
        else:
            return False

        return (
            isinstance(arr, np.ndarray)
            and arr.shape == self.nvec.shape
            and np.all(self.start <= arr)
            and np.all(arr - self.start < self.nvec)
        )

    def to_jsonable(self, sample_n: Sequence[Position]) -> list[list[int]]:
        return [list(p.to_array()) for p in sample_n]

    def from_jsonable(self, sample_n: list[list[int]]) -> list[Position]:
        return [Position.from_array(np.array(arr)) for arr in sample_n]

    def __repr__(self) -> str:
        if np.any(self.start != 0):
            return (
                f"PositionSpace(nvec={self.nvec.tolist()}, start={self.start.tolist()})"
            )
        return f"PositionSpace(nvec={self.nvec.tolist()})"

    def __eq__(self, other: Any) -> bool:
        return (
            isinstance(other, PositionSpace)
            and np.all(self.nvec == other.nvec)
            and np.all(self.start == other.start)
            and self.dtype == other.dtype
        )

    def __iter__(self) -> Generator[Position]:
        ranges = [range(n) for n in self.nvec]
        for combo in itertools.product(*ranges):
            yield Position(*combo)

    # def __getitem__(self, index: int | tuple[int, ...]) -> Discrete:
    # n = self.nvec[index]
    # s = self.start[index]
    # space = Discrete(n, start=s)
    # space.np_random.bit_generator.state = self.np_random.bit_generator.state
    # return space

    def __len__(self) -> int:
        return np.prod(self.nvec).item()
        # return len(self.nvec)


class LiteralSpace(Space[str]):
    r"""A space consisting of finitely many string literal elements.

    Example:
        >>> from custom_spaces import LiteralSpace
        >>> action_space = LiteralSpace(["x", "y"], seed=42)
        >>> action_space.sample()
        'x'
        >>> action_space.contains("x")
        True
        >>> action_space.contains("z")
        False
    """

    def __init__(
        self,
        values: list[str],
        seed: int | np.random.Generator | None = None,
    ):
        assert isinstance(values, list) and all(
            isinstance(v, str) for v in values
        ), "All values must be strings"

        self.values = values
        self.n = len(values)
        super().__init__((), str, seed)

    @property
    def is_np_flattenable(self) -> bool:
        return False

    def sample(
        self,
        mask: MaskNDArray | None = None,
        probability: MaskNDArray | None = None,
    ) -> str:
        if mask is not None and probability is not None:
            raise ValueError("Only one of `mask` or `probability` can be provided")

        if mask is not None:
            assert isinstance(mask, np.ndarray) and mask.dtype == np.int8
            assert mask.shape == (self.n,)
            valid_indices = np.where(mask == 1)[0]
            if len(valid_indices) == 0:
                return self.values[0]
            return self.values[self.np_random.choice(valid_indices)]

        if probability is not None:
            assert (
                isinstance(probability, np.ndarray) and probability.dtype == np.float64
            )
            assert probability.shape == (self.n,)
            assert np.isclose(np.sum(probability), 1.0)
            return self.values[self.np_random.choice(np.arange(self.n), p=probability)]

        return self.np_random.choice(self.values)

    def contains(self, x: Any) -> bool:
        return isinstance(x, str) and x in self.values

    def __repr__(self) -> str:
        return f"LiteralSpace({self.values})"

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, LiteralSpace) and self.values == other.values

    def __setstate__(self, state: Iterable[tuple[str, Any]] | Mapping[str, Any]):
        state = dict(state)
        super().__setstate__(state)

    def to_jsonable(self, sample_n: Sequence[str]) -> list[str]:
        return list(sample_n)

    def from_jsonable(self, sample_n: list[str]) -> list[str]:
        return list(sample_n)

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        """Allows conversion to list or set."""
        return iter(self.values)


def flatten(state: tuple[int, ...], shape: tuple[int, ...]) -> int:
    """
    Flatten a MultiDiscrete state tuple into a single integer index.

    Example:
        shape = (5, 5)
        flatten((2, 3), shape) -> 13
    """
    idx = 0
    multiplier = 1
    for s, dim in zip(reversed(state), reversed(shape)):
        idx += s * multiplier
        multiplier *= dim
    return idx


def unflatten(idx: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    """
    Recover the MultiDiscrete state tuple from a flat index.

    Example:
        shape = (5, 5)
        unflatten(13, shape) -> (2, 3)
    """
    coords = []
    for dim in reversed(shape):
        coords.append(idx % dim)
        idx //= dim
    return tuple(reversed(coords))


# def get_valid_directions(
#     idx: tuple[int, ...], shape: tuple[int, ...], directions: dict[str, tuple[int, ...]]
# ) -> list[str]:
#     """For instance
#     directions = {
#         "stay": (0, 0),
#         "up": (-1, 0),
#         "down": (1, 0),
#         "left": (0, -1),
#         "right": (0, 1),
#     }
#     """
#     valid = []
#     for name, delta in directions.items():
#         next_state = tuple(i + d for i, d in zip(idx, delta))
#         if all(0 <= ni < dim for ni, dim in zip(next_state, shape)):
#             valid.append(name)
#     return valid


DiscreteType = Union[
    spaces.Discrete,
    spaces.MultiDiscrete,
    spaces.Tuple,
    LiteralSpace,
]


class Region:
    def __init__(self, x_min: int, y_min: int, x_max: int, y_max: int) -> None:
        """
        A rectangular region from (x_min, y_min) inclusive
        to (x_max, y_max) exclusive.
        """
        if x_max < x_min or y_max < y_min:
            raise ValueError("Invalid region dimensions")

        self.x_min = x_min
        self.y_min = y_min
        self.x_max = x_max
        self.y_max = y_max

    def __iter__(self) -> Iterator[Position]:
        for y in range(self.y_min, self.y_max + 1):
            for x in range(self.x_min, self.x_max + 1):
                yield Position(x, y)

    def __repr__(self) -> str:
        return f"Region(({self.x_min}, {self.y_min}) to ({self.x_max}, {self.y_max}))"


def in_region(pos: tuple[int, int], region: Region) -> bool:
    # TODO: probably take pos as Position instead of tuple
    (x, y) = pos
    x_cond = region.x_min <= x <= region.x_max
    y_cond = region.y_min <= y <= region.y_max
    return x_cond and y_cond


def overlap_regions(
    region1: Region,
    region2: Region,
) -> bool:
    return (
        region1.x_min < region2.x_max
        and region1.x_max > region2.x_min
        and region1.y_min < region2.y_max
        and region1.y_max > region2.y_min
    )


def iter_space(space: DiscreteType) -> Iterator:
    """
    Iterate over all possible elements in a gymnasium space.

    Supports Discrete, MultiDiscrete, and Tuple spaces.
    """
    if isinstance(space, spaces.Discrete):
        for i in range(space.start, space.start + space.n):
            yield i

    elif isinstance(space, spaces.MultiDiscrete):
        ranges = [range(n) for n in space.nvec]
        for combo in itertools.product(*ranges):
            yield combo

    elif isinstance(space, spaces.Tuple):
        sub_iters = [iter_space(s) for s in space.spaces]
        for combo in itertools.product(*sub_iters):
            yield combo

    elif isinstance(space, LiteralSpace):
        for act in space.values:
            yield act

    elif isinstance(space, PositionSpace):
        ranges = [range(n) for n in space.nvec]
        for combo in itertools.product(*ranges):
            yield Position(*combo)

    else:
        raise NotImplementedError(
            f"iter_space is not implemented for space type {type(space)}"
        )
