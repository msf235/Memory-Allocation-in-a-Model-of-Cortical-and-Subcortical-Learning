from abc import ABC, abstractmethod
from typing import Any, Generic, Mapping, Optional, TypeVar

import numpy as np
from gymnasium import spaces

from decomp_rl.util import spaces as spaces_util

ObsType = TypeVar("ObsType", bound=np.ndarray)
PredType = TypeVar("PredType", bound=np.ndarray)
ActType = TypeVar("ActType", bound=np.ndarray)

Position = spaces_util.Position


# class BasePredictor(ABC, Generic[ObsType, PredType]):
#     observation_space: spaces.Space
#     output_space: spaces.Space
#
#     def __init__(
#         self, observation_space: spaces.Space, output_spaces: Mapping[Position, Any]
#     ) -> None:
#         self.observation_space = observation_space
#         self.output_spaces = output_spaces
#
#     @abstractmethod
#     def __call__(self, observations: ObsType, **kwargs: Any) -> PredType:
#         pass
#
#
# class BasePolicy(BasePredictor[ObsType, ActType], ABC):
#     action_spaces: Mapping[Position, Any]
#
#     def __init__(
#         self,
#         observation_space: spaces.Space,
#         action_spaces: Mapping[Position, Any],
#     ) -> None:
#         super().__init__(observation_space, action_spaces)
#         self.action_spaces = action_spaces
#
#     @abstractmethod
#     def __call__(self, observations: ObsType, **kwargs: Any) -> ActType:
#         pass
#
#     # @abstractmethod
#     # def action_prob(
#     #     self, observations: ObsType, actions: ActType, **kwargs: Any
#     # ) -> np.ndarray:
#     #     pass

# class BaseCritic(BasePredictor):
#     @abstractmethod
#     def value(self, observation: Any, **kwargs) -> Any:
#         pass
#
#     def predict(self, observation: Any, **kwargs) -> Any:
#         return self.value(observation, **kwargs)


def get_uniform_tabular_policy(observation_space, action_spaces):
    # states = spaces_util.iter_space(observation_space)
    states = list(observation_space)
    probs = {}
    for state in states:
        probs[state] = {}
        valid_acts = action_spaces[state]
        if len(valid_acts) == 0:
            continue
        p = 1.0 / len(valid_acts)
        for act in valid_acts:
            probs[state][act] = p
    return probs
