# PhD Research Programme

**Carbon-Aware LLM Energy Benchmarking, Certification and Scheduling**

Daniel Cregg | University of Galway | Supervisors: Prof. Jim Duggan & Dr. Enda Howley

## Overview

This repository contains the planning documents for a PhD programme that addresses a pressing unsolved problem: there is currently no independent, rigorous, and trustworthy method for measuring, verifying, and certifying the energy and carbon efficiency of large language models (LLMs).

**Thesis narrative:** Measure it → Certify it → Ground it in real carbon data → Schedule around it.

## The Four Contributions

| # | Contribution | Description | Target Output |
|---|---|---|---|
| **C1** | LLM Energy Benchmarking Framework | Rigorous, reproducible methodology for measuring LLM inference energy (Joules per Token) on real GPU hardware | Journal paper (IEEE TSUSC / FGCS) |
| **C2** | Carbon-Aware Certification Framework | Blockchain-anchored, tamper-proof energy/carbon certificates for LLMs — an independent energy label for AI | Journal paper |
| **C3** | EirGrid Carbon Integration | Real-time Irish grid carbon intensity data integrated into certification — same model, different carbon cost depending on when it runs | Journal paper |
| **C4** | Carbon-Aware Scheduling via MORL | Multi-objective reinforcement learning scheduler that shifts AI workloads to low-carbon grid windows using real measurements from C1-C3 | Journal paper (IEEE TSUSC / JAIR) |

## Documents

| File | Description |
|---|---|
| [01_research_path.docx](01_research_path.docx) | Full PhD programme plan — four contributions, timeline, supervisor presentation structure |
| [02_paper1_specification.docx](02_paper1_specification.docx) | Detailed specification for Paper 1 (C1) — framework architecture, research questions, empirical study design, target journals |
| [03_claude_gpu_prompt.md](03_claude_gpu_prompt.md) | Implementation prompt for building the energy-bench framework on a GPU machine — module specs, benchmark prompts, output schema, validation checks |

## Timeline

| Phase | Period | Focus | Target |
|---|---|---|---|
| 1 | Mar–Aug 2026 | Re-engagement, lit review, energy-bench methodology | C1 groundwork |
| 2 | Sep 2026–Feb 2027 | C1 framework + C2 certification + blockchain | Journal paper: C1+C2 |
| 3 | Mar–Aug 2027 | EirGrid integration, carbon variation empirical study | Journal paper: C3 |
| 4 | Sep 2027–Feb 2028 | MORL scheduling with real benchmarks | Journal paper: C4 |
| 5 | Mar–Aug 2028 | Thesis writing, review, corrections, viva prep | Thesis submission Aug 2028 |

## Related Repositories

- [energy-bench](https://github.com/danielcregg/energy-bench) — C1: GPU energy benchmarking framework (in progress)
- [ca-morl](https://github.com/danielcregg/ca-morl) — C4: Carbon-aware multi-objective RL for Kubernetes
- [ca-morl-gpu](https://github.com/danielcregg/ca-morl-gpu) — C4: GPU-accelerated simulation experiments
