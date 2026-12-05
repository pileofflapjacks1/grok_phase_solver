# Agent rules

| Rule | Enforced by |
|---|---|
| No syntax errors, undefined names, repeated dict keys, or redefined functions | `ruff check .` (rules in `pyproject.toml`, run by `tests/test_lint.py` in CI) |
| Core install is plain Python; PyTorch stays in optional extras and is imported inside functions | Judgment call, review (see `generate/__init__.py`) |

Add a rule here only with what enforces it. Prefer a lint or test over prose.
