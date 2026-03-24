"""Environment primitives."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT")


@dataclass(frozen=True, slots=True)
class Transition(Generic[StateT]):
    """Single environment transition result."""

    next_state: StateT
    reward: float
    done: bool


class Environment(ABC, Generic[StateT, ActionT]):
    """Abstract MDP environment.

    The environment is the single source of truth for transitions and rewards.
    """

    @abstractmethod
    def reset(self) -> StateT:
        """Reset the environment and return the initial state."""

    @abstractmethod
    def step(self, action: ActionT) -> Transition[StateT]:
        """Advance the environment by one action."""
