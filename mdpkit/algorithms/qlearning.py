"""Q-learning implementation."""

from __future__ import annotations

from collections.abc import Hashable
from typing import TypeVar

from mdpkit.core.agent import Agent

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT", bound=Hashable)


class QLearningAgent(Agent[StateT, ActionT]):
    """Tabular Q-learning agent."""

    def __init__(
        self,
        *,
        action_space,
        state_encoder,
        policy,
        qtable=None,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
    ) -> None:
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must be in the interval (0, 1].")
        if not 0.0 <= discount_factor <= 1.0:
            raise ValueError("discount_factor must be between 0 and 1.")

        super().__init__(
            action_space=action_space,
            state_encoder=state_encoder,
            policy=policy,
            qtable=qtable,
        )
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

    def observe(
        self,
        state: StateT,
        action: ActionT,
        reward: float,
        next_state: StateT,
        done: bool,
    ) -> float:
        encoded_state = self.encode_state(state)
        encoded_next_state = self.encode_state(next_state)

        current_q = self.qtable.get(encoded_state, action)
        next_actions = () if done else self.available_actions(next_state)
        next_best_value = 0.0 if done else self.qtable.max_value(encoded_next_state, next_actions)
        target = reward + (self.discount_factor * next_best_value)
        updated_q = current_q + self.learning_rate * (target - current_q)

        self.qtable.set(encoded_state, action, updated_q)
        return updated_q
