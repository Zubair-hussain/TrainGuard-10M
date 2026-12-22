---
title: Testing and continuous integration
description: The automated tests and GitHub Actions workflows that check TrainGuard data generation, model shape, notebook sync and documentation.
---
# Testing and continuous integration

```bash
pip install pytest
python -m pytest
```

| Test | Protects |
|---|---|
| `tests/test_generate.py` | Determinism, split sizes, run boundaries and label rules |
| `tests/test_model.py` | Parameter count, output shape and gradients |
| `tests/test_train.py` | Training, checkpoint export and reload on a tiny dataset |
| `tests/test_repository.py` | Notebook matches the source; documented results match the files |

The tests make their own small datasets, so you do not need the full data. `smoke_test.py` does the same end-to-end check on slices of the full dataset.

## Workflows

| Workflow | Runs | Purpose |
|---|---|---|
| `ci.yml` | Push and pull request | Lint and tests |
| `docs.yml` | Push and pull request | Build this site; deploy from `main` |
| `links.yml` | Weekly | Find broken links |
| `codeql.yml` | Push, pull request, weekly | Security scan |
