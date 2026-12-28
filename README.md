# NormGenesis-Evo

**NormGenesis-Evo: Does Multi-Agent Social Simulation Teach Scope-Sensitive Dialogue Adaptation?**

A longitudinal multi-agent dialogue generation, leak-audited public-history SFT export, and scope-sensitive transfer auditing framework across English, Chinese, and Korean.

## Repository Structure

- `normgenesis/` — Core longitudinal social simulation engine, state-update validators, and storage utilities.
- `scripts/` — Experiment orchestration, LoRA fine-tuning, evaluation, and audit scripts.
- `configs/` — World, study, and model configurations.
- `tests/` — Unit tests for simulation, validation, and export pipelines.
- `paper/` — Latest ACL paper source (`acl.tex`), Korean translation (`acl.md`), figures, and compiled PDF (`build/acl.pdf`).
- `arr/` — Anonymized ACL Rolling Review submission package (`acl.tex`, `acl.sty`, `figures/`, `acl.pdf`).
- `arxiv/` — arXiv preprint package (`acl.tex`, `acl.sty`, `figures/`, `acl.pdf`, `normgenesis_evo_arxiv.tar.gz`).

## Quick Start

```bash
python3 -m unittest discover -s tests -v
python3 -m normgenesis run configs/smoke.json outputs/my-smoke
```

Requires Python 3.11+. Large experiment outputs and checkpoints (`outputs/`) are excluded from Git tracking.
