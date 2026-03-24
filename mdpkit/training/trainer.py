"""Training loop orchestration."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import Generic, TypeVar

from mdpkit.core.agent import Agent
from mdpkit.core.environment import Environment

from .callbacks import Callback
from .metrics import EpisodeMetrics

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT", bound=Hashable)


class Trainer(Generic[StateT, ActionT]):
    """Orchestrates environment interaction across episodes."""

    def __init__(
        self,
        environment: Environment[StateT, ActionT],
        agent: Agent[StateT, ActionT],
        *,
        max_steps_per_episode: int = 100,
        callbacks: Iterable[Callback] | None = None,
    ) -> None:
        if max_steps_per_episode <= 0:
            raise ValueError("max_steps_per_episode must be positive.")

        self.environment = environment
        self.agent = agent
        self.max_steps_per_episode = max_steps_per_episode
        self.callbacks = list(callbacks or [])

    def train(self, episodes: int) -> list[EpisodeMetrics]:
        if episodes <= 0:
            raise ValueError("episodes must be positive.")
        return [
            self._run_episode(episode=episode, explore=True, learn=True)
            for episode in range(1, episodes + 1)
        ]

    def evaluate(self, episodes: int) -> list[EpisodeMetrics]:
        if episodes <= 0:
            raise ValueError("episodes must be positive.")
        return [
            self._run_episode(episode=episode, explore=False, learn=False)
            for episode in range(1, episodes + 1)
        ]

    def _run_episode(
        self,
        *,
        episode: int,
        explore: bool,
        learn: bool,
    ) -> EpisodeMetrics:
        for callback in self.callbacks:
            callback.on_episode_start(episode)

        state = self.environment.reset()
        total_reward = 0.0
        steps = 0
        terminated = False

        for _ in range(self.max_steps_per_episode):
            action = self.agent.choose_action(state, explore=explore)
            transition = self.environment.step(action)

            if learn:
                self.agent.observe(
                    state,
                    action,
                    transition.reward,
                    transition.next_state,
                    transition.done,
                )

            total_reward += transition.reward
            steps += 1
            state = transition.next_state
            terminated = transition.done

            if terminated:
                break

        exploration_rate = self.agent.exploration_rate if explore else 0.0
        metrics = EpisodeMetrics(
            episode=episode,
            total_reward=total_reward,
            steps=steps,
            terminated=terminated,
            exploration_rate=exploration_rate,
        )

        for callback in self.callbacks:
            callback.on_episode_end(metrics)

        return metrics
