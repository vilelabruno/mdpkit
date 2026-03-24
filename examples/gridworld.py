from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mdpkit.examples.gridworld import build_demo, greedy_path


def main() -> None:
    environment, agent, trainer = build_demo()
    training_history = trainer.train(episodes=600)
    evaluation_history = trainer.evaluate(episodes=3)
    path = greedy_path(environment, agent)

    print(
        "Treino final:",
        f"reward={training_history[-1].total_reward:.2f}",
        f"steps={training_history[-1].steps}",
        f"terminated={training_history[-1].terminated}",
    )
    print(
        "Avaliação média:",
        f"reward={sum(item.total_reward for item in evaluation_history) / len(evaluation_history):.2f}",
        f"steps={sum(item.steps for item in evaluation_history) / len(evaluation_history):.2f}",
    )
    print("Trajeto guloso:", " -> ".join(str(state) for state in path))


if __name__ == "__main__":
    main()
