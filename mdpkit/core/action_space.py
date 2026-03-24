"""Action space abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence
from typing import Generic, TypeVar

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT", bound=Hashable)


class ActionSpace(ABC, Generic[StateT, ActionT]):
    """Provides valid actions for a given state."""

    @abstractmethod
    def available_actions(self, state: StateT) -> Sequence[ActionT]:
        """Return the valid actions for the state."""


class StaticActionSpace(ActionSpace[StateT, ActionT]):
    """Action space with the same valid actions for every state."""

    def __init__(self, actions: Sequence[ActionT]) -> None:
        action_list = tuple(actions)
        if not action_list:
            raise ValueError("StaticActionSpace requires at least one action.")
        self._actions = action_list

    def available_actions(self, state: StateT) -> Sequence[ActionT]:
        return self._actions
