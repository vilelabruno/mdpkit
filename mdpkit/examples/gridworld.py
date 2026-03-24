"""Toy GridWorld used to validate the core end-to-end."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from mdpkit.algorithms import QLearningAgent
from mdpkit.core import (
    ActionSpace,
    Environment,
    EpsilonGreedyPolicy,
    IdentityStateEncoder,
    Transition,
)
from mdpkit.training import Trainer

GridState = tuple[int, int]
GridAction = Literal["right", "down", "left", "up"]


@dataclass(frozen=True, slots=True)
class GridWorldConfig:
    width: int = 4
    height: int = 4
    start: GridState = (0, 0)
    goal: GridState = (3, 3)
    step_reward: float = -1.0
    goal_reward: float = 10.0


class GridWorldActionSpace(ActionSpace[GridState, GridAction]):
    """Dynamic action space that only exposes valid moves."""

    _ordered_moves: tuple[tuple[GridAction, tuple[int, int]], ...] = (
        ("right", (1, 0)),
        ("down", (0, 1)),
        ("left", (-1, 0)),
        ("up", (0, -1)),
    )

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

    def available_actions(self, state: GridState) -> tuple[GridAction, ...]:
        x, y = state
        valid_actions: list[GridAction] = []
        for action, (dx, dy) in self._ordered_moves:
            nx = x + dx
            ny = y + dy
            if 0 <= nx < self.width and 0 <= ny < self.height:
                valid_actions.append(action)
        return tuple(valid_actions)

    def delta(self, action: GridAction) -> tuple[int, int]:
        for candidate, delta in self._ordered_moves:
            if candidate == action:
                return delta
        raise ValueError(f"Unknown action: {action}")


class GridWorld(Environment[GridState, GridAction]):
    """Deterministic grid with a single goal state."""

    def __init__(self, config: GridWorldConfig | None = None) -> None:
        self.config = config or GridWorldConfig()
        self._validate_config()
        self.action_space = GridWorldActionSpace(self.config.width, self.config.height)
        self._state = self.config.start

    def reset(self) -> GridState:
        self._state = self.config.start
        return self._state

    def step(self, action: GridAction) -> Transition[GridState]:
        if action not in self.action_space.available_actions(self._state):
            raise ValueError(f"Invalid action {action!r} for state {self._state!r}.")

        dx, dy = self.action_space.delta(action)
        x, y = self._state
        next_state = (x + dx, y + dy)
        done = next_state == self.config.goal
        reward = self.config.goal_reward if done else self.config.step_reward

        self._state = next_state
        return Transition(next_state=next_state, reward=reward, done=done)

    def _validate_config(self) -> None:
        if self.config.width <= 0 or self.config.height <= 0:
            raise ValueError("Grid dimensions must be positive.")
        for name, (x, y) in {"start": self.config.start, "goal": self.config.goal}.items():
            if not (0 <= x < self.config.width and 0 <= y < self.config.height):
                raise ValueError(f"{name} must be inside the grid bounds.")


def build_demo(
    *,
    seed: int | None = 7,
    epsilon: float = 0.2,
    learning_rate: float = 0.4,
    discount_factor: float = 0.95,
) -> tuple[GridWorld, QLearningAgent[GridState, GridAction], Trainer[GridState, GridAction]]:
    environment = GridWorld()
    agent = QLearningAgent(
        action_space=environment.action_space,
        state_encoder=IdentityStateEncoder(),
        policy=EpsilonGreedyPolicy(epsilon=epsilon, seed=seed),
        learning_rate=learning_rate,
        discount_factor=discount_factor,
    )
    trainer = Trainer(environment, agent, max_steps_per_episode=32)
    return environment, agent, trainer


def greedy_path(
    environment: GridWorld,
    agent: QLearningAgent[GridState, GridAction],
    *,
    max_steps: int = 32,
) -> tuple[GridState, ...]:
    state = environment.reset()
    path = [state]

    for _ in range(max_steps):
        action = agent.choose_action(state, explore=False)
        transition = environment.step(action)
        path.append(transition.next_state)
        state = transition.next_state
        if transition.done:
            break

    return tuple(path)


def main() -> None:
    environment, agent, trainer = build_demo()
    training_history = trainer.train(episodes=600)
    evaluation_history = trainer.evaluate(episodes=3)
    path = greedy_path(environment, agent)

    average_reward = sum(item.total_reward for item in evaluation_history) / len(evaluation_history)
    average_steps = sum(item.steps for item in evaluation_history) / len(evaluation_history)

    print(
        "Treino final:",
        f"reward={training_history[-1].total_reward:.2f}",
        f"steps={training_history[-1].steps}",
        f"terminated={training_history[-1].terminated}",
    )
    print("Avaliação média:", f"reward={average_reward:.2f}", f"steps={average_steps:.2f}")
    print("Trajeto guloso:", " -> ".join(str(state) for state in path))


if __name__ == "__main__":
    main()
