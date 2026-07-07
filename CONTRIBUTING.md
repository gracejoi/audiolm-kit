# Contributing

Thanks for taking the time to contribute! This project values small, focused
changes with tests.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Before you open a pull request

Run the same checks CI does:

```bash
ruff check .          # lint
ruff format --check . # formatting
mypy                  # types
pytest                # tests
```

All four must pass. New behavior needs a test; a bug fix should come with a
regression test that fails before the fix.

## Style

- Keep the runtime dependency footprint at NumPy only. Dev-only tools are fine.
- Prefer readable NumPy over clever tricks — clarity is a feature of this
  project.
- Public functions get docstrings; comments explain *why*, not *what*.
- Match the surrounding code's conventions.

## Commits and PRs

- Keep each commit to one logical change.
- Conventional-commit prefixes (`feat:`, `fix:`, `docs:`, `refactor:`) are
  appreciated but not required.
- Describe what changed and why in the PR; link any related issue.

## Reporting bugs

Open an issue with a minimal reproduction (the smallest snippet that triggers
it) and your environment details. The bug-report template has the fields we
need.
