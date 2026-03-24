"""Basic Q-table persistence."""

from __future__ import annotations

import pickle
from collections.abc import Hashable
from pathlib import Path
from typing import TypeVar

from mdpkit.core.qtable import QTable

ActionT = TypeVar("ActionT", bound=Hashable)


def save_qtable(qtable: QTable[ActionT], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        pickle.dump(qtable.to_dict(), handle)


def load_qtable(path: str | Path) -> QTable[ActionT]:
    source = Path(path)
    with source.open("rb") as handle:
        payload = pickle.load(handle)
    return QTable.from_dict(payload)
