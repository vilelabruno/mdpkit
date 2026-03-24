"""Agent primitives."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence
from typing import Generic, TypeVar

from .action_space import ActionSpace
from .policy import Policy
from .qtable import QTable
from .state_encoder import StateEncoder

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT", bound=Hashable)


class Agent(ABC, Generic[StateT, ActionT]):
    """Base agent with reusable action selection plumbing."""

    def __init__(
        self,
        *,
        action_space: ActionSpace[StateT, ActionT],
        state_encoder: StateEncoder[StateT],
        policy: Policy[ActionT],
        qtable: QTable[ActionT] | None = None,
    ) -> None:
        self.action_space = action_space
        self.state_encoder = state_encoder
        self.policy = policy
        self.qtable = qtable or QTable()

    def encode_state(self, state: StateT) -> Hashable:
        return self.state_encoder.encode(state)

    def available_actions(self, state: StateT) -> Sequence[ActionT]:
        actions = tuple(self.action_space.available_actions(state))
        if not actions:
            raise ValueError("The action space returned no actions for the state.")
        return actions

    def choose_action(self, state: StateT, *, explore: bool = True) -> ActionT:
        encoded_state = self.encode_state(state)
        actions = self.available_actions(state)
        if explore:
            return self.policy.select_action(encoded_state, actions, self.qtable)
        return self.qtable.best_action(encoded_state, actions)

    @property
    def exploration_rate(self) -> float:
        return float(getattr(self.policy, "epsilon", 0.0))

    @abstractmethod
    def observe(
        self,
        state: StateT,
        action: ActionT,
        reward: float,
        next_state: StateT,
        done: bool,
    ) -> float:
        """Update internal values after a transition."""
