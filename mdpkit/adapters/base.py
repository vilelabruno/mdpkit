"""Base adapter contract for domain-specific MDP builders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable
from typing import Generic, TypeVar

from mdpkit.core.action_space import ActionSpace
from mdpkit.core.environment import Environment
from mdpkit.core.state_encoder import StateEncoder

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT", bound=Hashable)


class Adapter(ABC, Generic[StateT, ActionT]):
    """Builds domain objects without polluting the reusable core."""

    @abstractmethod
    def build_environment(self) -> Environment[StateT, ActionT]:
        """Create the environment for the domain."""

    @abstractmethod
    def build_state_encoder(self) -> StateEncoder[StateT]:
        """Create the state encoder for the domain."""

    @abstractmethod
    def build_action_space(self) -> ActionSpace[StateT, ActionT]:
        """Create the action space for the domain."""
