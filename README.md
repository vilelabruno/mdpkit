[![CI](https://github.com/vilelabruno/mdpkit/actions/workflows/ci.yml/badge.svg)](https://github.com/vilelabruno/mdpkit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# mdpkit

`mdpkit` is a small, opinionated Python library for modeling tabular reinforcement
learning problems as Markov Decision Processes (MDPs).

The project is intentionally structured around a reusable core plus domain adapters.
The goal is to make reinforcement learning examples look like production software
instead of disconnected notebooks or one-off scripts.

## Why this project exists

Most introductory RL repositories stop at toy examples. `mdpkit` is meant to bridge
that gap:

- a generic core for environments, state encoding, action spaces, policies, Q-tables,
  and training loops
- a clean separation between the learning algorithm and the business/domain problem
- enough engineering discipline to serve as a public open-source portfolio project
- a roadmap for practical examples such as recommendations, CRM decisioning, pricing,
  and educational counter-examples

## Current status

The repository is in an early but functional stage.

What is already implemented:

- reusable core abstractions
- tabular `Q-learning`
- `epsilon-greedy` exploration
- episode-level training metrics
- basic Q-table persistence
- end-to-end `GridWorld` example

Planned next steps:

- richer state encoders and production-oriented logging
- the first business-facing adapter, starting with recommendation/NBO
- notebooks demonstrating real-world use cases and modeling trade-offs

## Project structure

```text
mdpkit/
  core/         # Domain-agnostic primitives
  algorithms/   # RL algorithms such as Q-learning
  training/     # Trainers, metrics, callbacks
  adapters/     # Domain-specific builders
  storage/      # Persistence helpers
  examples/     # Built-in example environments
examples/       # Runnable scripts
notebooks/      # Narrative demos and business-oriented applications
tests/          # Automated checks
```

## Installation

For now, install from source:

```bash
git clone https://github.com/vilelabruno/mdpkit.git
cd mdpkit
python3 -m pip install -e ".[dev]"
```

## Quick start

Run the built-in example:

```bash
python3 -m mdpkit.examples.gridworld
```

Run the test suite:

```bash
python3 -m unittest discover -s tests -v
```

Minimal API example:

```python
from mdpkit.algorithms import QLearningAgent
from mdpkit.examples.gridworld import GridWorld
from mdpkit.core import EpsilonGreedyPolicy, IdentityStateEncoder
from mdpkit.training import Trainer

environment = GridWorld()
agent = QLearningAgent(
    action_space=environment.action_space,
    state_encoder=IdentityStateEncoder(),
    policy=EpsilonGreedyPolicy(epsilon=0.2, seed=7),
    learning_rate=0.4,
    discount_factor=0.95,
)
trainer = Trainer(environment, agent, max_steps_per_episode=32)
trainer.train(episodes=600)
```

## Notebooks

The `notebooks/` directory is reserved for narrative demonstrations of possible
applications. The intent is to show how the same core can support different problem
framings, such as:

- next-best-offer recommendation
- CRM journey orchestration
- dynamic pricing
- educational examples showing when RL is the wrong tool

## Development

Common local commands:

```bash
make test
make lint
make build
make clean
```

If you do not want to use `make`, the underlying commands are documented in the
repository files and CI workflow.

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a
pull request.

By participating in this project, you agree to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Security

If you discover a security issue, follow the guidance in [SECURITY.md](SECURITY.md).

## License

This project is distributed under the terms of the [MIT License](LICENSE).
