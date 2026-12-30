# NormGenesis-Evo: Does Multi-Agent Social Simulation Teach Scope-Sensitive Dialogue Adaptation?

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-111111?style=flat-square)](https://bk123477.github.io/NormGenesis-Evo/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.44300-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.44300)
[![PDF](https://img.shields.io/badge/Paper-PDF-2563eb?style=flat-square)](https://arxiv.org/pdf/2612.44300)

> **Project Page:** https://bk123477.github.io/NormGenesis-Evo/  
> **arXiv Preprint:** https://arxiv.org/abs/2612.44300  
> **Author:** Minki Hong (Independent Researcher)

---

## Overview

A socially competent dialogue system must remember expectations negotiated in prior encounters without overgeneralizing them to unrelated people or settings. **NormGenesis-Evo** tests a central falsifiable proposition:

> *Numeric state convergence during multi-agent simulation is neither a sufficient proxy for interpersonal adaptation nor a guarantee that exported public transcripts improve a downstream learner over episodic memory alone.*

We pair an evidence-linked API engine with a **126-world multilingual GPU experiment** (English, Chinese, Korean; **Qwen3.5-4B** and **OLMo 3 7B**) under five schedule-paired controls—**full adaptation**, **episodic memory only**, **static state**, **shuffled other-agent history**, and **no interaction**—and audit every link through **16 LoRA adapters**, **28 order-swapped LLM-judge contrasts** (4,032 pairwise judgments across 1,152 predictions), and **blinded native-speaker human evaluation**.

![NormGenesis-Evo Architecture](assets/fig1_architecture.png)

---

## Key Findings

1. **State convergence reflects update-loop drift, not authentic history (RQ1).**  
   Internal acceptance rises from `.375` to `.698` (Qwen) and `.901` (OLMo) in `full` worlds, yet rises comparably under `shuffled_history` (`.702`, `.840`), which replaces a speaker's memory with other agents' encounters. Two LLM judges agree on only **35.7%** (`1,029/2,880`) of post-world behavioral probe stances.
2. **State-committed SFT transcripts yield no reliable gain over episodic memory (RQ2a).**  
   Once private numeric states are stripped before SFT export, `full` and `memory_only` adapters generate **verbatim identical responses in 74/144 (51.4%) pairs**, and all eight exploratory 95% confidence intervals include neutral `.50`.
3. **LLM judges are highly order-sensitive, and oracle segment isolation repairs overtransfer (RQ2b–c).**  
   Swapping candidate A/B display order removes **35.9%** (Judge Q) and **58.2%** (Judge N) of pairwise judgments. Single-topic training norms overtransfer into test privacy and formality shifts, while isolating the relevant history segment at inference repairs cross-domain overtransfer.
4. **Blinded human evaluation separates scope adherence from boundary violations (RQ3).**  
   Across 2×2 scope-transfer scenarios, verbatim overlap centers `full`-vs-`memory_only` preference near parity (`0.556` and `0.444`; tie rate `0.443`), while context-fit and overgeneralization ratings penalize mechanical rule extension. Direct AI–human exact agreement is `0.853` overall across 109 shared items, but only `0.364` on the 22 non-tie items.

---

## Repository Structure

- `index.html`, `assets/` — Interactive project page deployed on GitHub Pages.
- `paper/acl.tex` — Main paper LaTeX source (self-contained) and figures.
- `normgenesis/` — Core longitudinal social simulation engine, state-update validators, and storage utilities.
- `scripts/` — Experiment orchestration, LoRA fine-tuning, evaluation, and audit scripts.
- `configs/` — World, study, and model configurations.
- `tests/` — Unit tests for simulation, validation, and export pipelines.

## Quick Start

```bash
python3 -m unittest discover -s tests -v
python3 -m normgenesis run configs/smoke.json outputs/my-smoke
```

Requires Python 3.11+. Large experiment outputs (`outputs/`) are archived externally and excluded from Git tracking.

## Citation

If you find this work useful, please cite our arXiv preprint:

```bibtex
@article{hong2026normgenesisevo,
  title={NormGenesis-Evo: Does Multi-Agent Social Simulation Teach Scope-Sensitive Dialogue Adaptation?},
  author={Minki Hong},
  journal={arXiv preprint arXiv:2612.44300},
  year={2026},
  url={https://arxiv.org/abs/2612.44300}
}
```
