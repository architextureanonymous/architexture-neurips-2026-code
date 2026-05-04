# ArchiTexture Proposal-Space Release

This directory is the anonymous code release bundle for the NeurIPS 2026 ED submission.

What is included:

- the proposal-space implementation in `proposal_space_route/`
- the retained scripts in `scripts/`
- the lightweight regression tests in `tests/`
- the release metadata and package manifest files at the repository root

What is intentionally omitted:

- heavyweight checkpoints and model artifacts
- raw benchmark data roots
- experiment outputs and large report trees
- local environment caches and notebook scratch files

Quick start:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m pytest tests -q
```

The dataset-dependent entrypoints expect the external dataset releases documented in the dataset package.
