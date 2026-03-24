"""Action-selection policies."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence
from typing import Generic, TypeVar

from .qtable import QTable

ActionT = TypeVar("ActionT", bound=Hashable)


class Policy(ABC, Generic[ActionT]):
    """Policy used by an agent to choose actions."""

    @abstractmethod
    def select_action(
        self,
        state: Hashable,
        actions: Sequence[ActionT],
        qtable: QTable[ActionT],
    ) -> ActionT:
        """Select an action for the encoded state."""


class EpsilonGreedyPolicy(Policy[ActionT]):
    """Simple epsilon-greedy exploration policy."""

    def __init__(self, epsilon: float = 0.1, seed: int | None = None) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1.")
        self.epsilon = epsilon
        self._rng = random.Random(seed)

    def select_action(
        self,
        state: Hashable,
        actions: Sequence[ActionT],
        qtable: QTable[ActionT],
    ) -> ActionT:
        action_list = tuple(actions)
        if not action_list:
            raise ValueError("At least one action is required to select an action.")

        if self._rng.random() < self.epsilon:
            return self._rng.choice(action_list)
        return qtable.best_action(state, action_list)
