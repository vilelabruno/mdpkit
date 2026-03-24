"""Q-value storage."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Generic, TypeVar

ActionT = TypeVar("ActionT", bound=Hashable)


class QTable(Generic[ActionT]):
    """Sparse in-memory storage for Q(s, a)."""

    def __init__(self) -> None:
        self._table: dict[Hashable, dict[ActionT, float]] = {}

    def get(self, state: Hashable, action: ActionT) -> float:
        return self._table.get(state, {}).get(action, 0.0)

    def set(self, state: Hashable, action: ActionT, value: float) -> None:
        self._table.setdefault(state, {})[action] = float(value)

    def max_value(self, state: Hashable, actions: Sequence[ActionT]) -> float:
        action_list = tuple(actions)
        if not action_list:
            return 0.0
        return max(self.get(state, action) for action in action_list)

    def best_action(self, state: Hashable, actions: Sequence[ActionT]) -> ActionT:
        action_list = tuple(actions)
        if not action_list:
            raise ValueError("At least one action is required to select a best action.")

        best_action = action_list[0]
        best_value = self.get(state, best_action)
        for action in action_list[1:]:
            value = self.get(state, action)
            if value > best_value:
                best_action = action
                best_value = value
        return best_action

    def __len__(self) -> int:
        return sum(len(actions) for actions in self._table.values())

    def to_dict(self) -> dict[Hashable, dict[ActionT, float]]:
        return {state: dict(actions) for state, actions in self._table.items()}

    @classmethod
    def from_dict(
        cls,
        data: Mapping[Hashable, Mapping[ActionT, float]],
    ) -> "QTable[ActionT]":
        table = cls()
        for state, actions in data.items():
            table._table[state] = {action: float(value) for action, value in actions.items()}
        return table
