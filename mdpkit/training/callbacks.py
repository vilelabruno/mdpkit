"""Callback hooks for training loops."""

from __future__ import annotations

from typing import Protocol

from .metrics import EpisodeMetrics


class Callback(Protocol):
    """Minimal callback protocol for episode lifecycle events."""

    def on_episode_start(self, episode: int) -> None:
        """Called before an episode starts."""

    def on_episode_end(self, metrics: EpisodeMetrics) -> None:
        """Called after an episode ends."""
