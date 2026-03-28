# Contributing to Dai

Dai is a local-first AI project. All contributions should respect that principle.

## Development Setup

```bash
git clone <your-fork-url>
cd dai
make setup        # creates .venv, installs deps, runs initial setup
```

This creates a virtual environment at `.venv/` with Python 3.11+.

For development (editable install + pytest):

```bash
make dev
```

## Running Tests

```bash
make test                 # runs full suite
.venv/bin/pytest tests/ -v  # or directly
```

Write tests for any new functionality. Keep them fast and offline.

## Code Style

- Use type hints on all function signatures.
- Add docstrings to public functions and classes.
- Keep dependencies minimal. Current stack: MLX, Rich, prompt-toolkit.
- Run `make clean` to remove caches before committing.

## PR Process

1. Fork the repo and create a feature branch.
2. Make your changes. Add or update tests.
3. Run `make test` and confirm everything passes.
4. Open a PR with a clear description of what and why.

Keep PRs focused. One feature or fix per PR.

## Welcome Contributions

- **New mind modes** -- extend how Dai thinks and responds.
- **Memory backends** -- new ways to store and retrieve learned knowledge.
- **UI improvements** -- better terminal experience via Rich/prompt-toolkit.
- **Tests** -- more coverage is always welcome.
- **Bug fixes** -- especially around the sleep/learning cycle.
- **Documentation** -- usage examples, architecture notes.

## What to Avoid

- **External API dependencies** -- no OpenAI, no cloud LLM calls. Dai runs locally on MLX.
- **Cloud services** -- no remote storage, no telemetry, no SaaS integrations.
- **Heavy dependencies** -- if it pulls in the world, it probably doesn't belong here.

Dai is local-first. Keep it that way.
