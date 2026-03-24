"""State encoding utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable
from typing import Generic, TypeVar

StateT = TypeVar("StateT")


class StateEncoder(ABC, Generic[StateT]):
    """Encodes raw environment states into discrete keys."""

    @abstractmethod
    def encode(self, state: StateT) -> Hashable:
        """Convert a raw state into a hashable representation."""


class IdentityStateEncoder(StateEncoder[Hashable]):
    """Pass-through encoder for already discrete states."""

    def encode(self, state: Hashable) -> Hashable:
        hash(state)
        return state
