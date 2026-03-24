"""Example environments and demos."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "GridWorld",
    "GridWorldActionSpace",
    "GridWorldConfig",
    "build_demo",
    "greedy_path",
    "main",
]

if TYPE_CHECKING:
    from .gridworld import (
        GridWorld,
        GridWorldActionSpace,
        GridWorldConfig,
        build_demo,
        greedy_path,
        main,
    )


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import gridworld

        return getattr(gridworld, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
