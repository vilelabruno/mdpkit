"""Training metrics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    """Aggregate episode statistics."""

    episode: int
    total_reward: float
    steps: int
    terminated: bool
    exploration_rate: float
