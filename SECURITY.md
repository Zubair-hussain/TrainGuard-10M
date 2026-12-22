# Security policy

Fixes are made on the `main` branch.

## Report a vulnerability

Use **Security → Report a vulnerability** on GitHub if it is available. Otherwise, open an issue asking for a private contact, and leave out the technical details.

Never put tokens, credentials or private data in an issue.

## Safe use

- Load weights from `model.safetensors`, which does not run code.
- Check dataset files against `results/dataset-manifest.json`.
- Keep Hugging Face and Kaggle credentials outside the repository.
