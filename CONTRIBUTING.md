# Contributing to mdpkit

Thanks for considering a contribution.

## What to contribute

Useful contributions include:

- bug fixes and test improvements
- new examples and notebooks
- adapters for real-world problem framing
- documentation clarifications
- packaging, CI, and tooling improvements

## Development setup

```bash
git clone https://github.com/vilelabruno/mdpkit.git
cd mdpkit
python3 -m pip install -e ".[dev]"
```

## Before opening a pull request

Run the local checks:

```bash
make lint
make test
make build
```

## Coding guidelines

- keep the core domain-agnostic
- do not mix business-specific assumptions into reusable primitives
- prefer explicit, readable code over clever abstractions
- add or update tests whenever behavior changes
- keep public-facing docs in English

## Notebook guidelines

- place notebooks under `notebooks/`
- use descriptive names such as `01-gridworld-basics.ipynb`
- keep outputs intentional and lightweight
- prefer deterministic examples when possible
- document the business framing, state design, action design, and reward definition

## Pull request guidelines

- describe the problem being solved
- describe the design trade-offs
- mention any new dependencies
- list the verification steps you ran locally

## Questions

If you are unsure whether a change belongs in the core or in an adapter, open an issue
first so the public API stays coherent.
