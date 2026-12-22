# Contributing to TrainGuard-10M

## Useful contributions

- Stronger baselines, such as gradient-boosted trees on window statistics
- Results over several training seeds
- Evaluation on real telemetry that you have permission to share
- Bug fixes and clearer documentation

## Set up

```bash
pip install -r requirements.txt pytest ruff
ruff check .
python -m pytest
```

Preview the documentation:

```bash
pip install -r docs/requirements.txt
mkdocs serve
```

## Rules

1. Keep changes small and explain why they are needed.
2. Choose settings on validation data. Never tune on the test split.
3. Include the command, seed and output for any new score.
4. Say clearly when a result comes from simulated data.
5. After changing `generate.py`, `model.py`, `train.py` or `LICENSE`, rebuild the notebook with `prepare_notebook.py`.
6. Keep `llms.txt` and `docs/llms.txt` identical.
7. Never commit tokens, credentials or private telemetry.

A change to the simulator changes the dataset. Open an issue first, because it needs a new dataset version.
