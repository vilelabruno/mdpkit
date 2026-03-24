from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mdpkit.examples.gridworld import build_demo, greedy_path
from mdpkit.storage import load_qtable, save_qtable


class GridWorldIntegrationTests(unittest.TestCase):
    def test_qlearning_solves_gridworld(self) -> None:
        environment, agent, trainer = build_demo()
        trainer.train(episodes=600)

        evaluation = trainer.evaluate(episodes=1)[0]
        path = greedy_path(environment, agent)

        self.assertTrue(evaluation.terminated)
        self.assertEqual(evaluation.steps, 6)
        self.assertAlmostEqual(evaluation.total_reward, 5.0)
        self.assertEqual(path[0], environment.config.start)
        self.assertEqual(path[-1], environment.config.goal)
        self.assertEqual(len(path) - 1, 6)

    def test_qtable_persistence_round_trip(self) -> None:
        _, agent, trainer = build_demo()
        trainer.train(episodes=200)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qtable.pkl"
            save_qtable(agent.qtable, path)
            restored = load_qtable(path)

        self.assertEqual(restored.to_dict(), agent.qtable.to_dict())


if __name__ == "__main__":
    unittest.main()
