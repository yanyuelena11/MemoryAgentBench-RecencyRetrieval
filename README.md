# MemoryAgentBench-RecencyRetrieval

Recency-aware retrieval and explicit fact consolidation for resolving conflicting facts in agent memory.

## Start here

- [Final report (PDF)](Final_Project/report/Final_Report.pdf)
- [Reproducibility notebook](Final_Project/notebooks/Reproduce_Results.ipynb)
- [Open the notebook in Google Colab](https://colab.research.google.com/github/yanyuelena11/MemoryAgentBench-RecencyRetrieval/blob/main/Final_Project/notebooks/Reproduce_Results.ipynb)
- [Complete setup and reproduction instructions](Final_Project/README.md)
- [Question-by-question comparisons](Final_Project/results/analysis/question_comparison.csv)

The notebook's default workflow verifies saved results without an API key or paid model requests. Optional generation and model downloads are disabled by default.

## Main finding

On the frozen SH 64K experiment, exact match was:

- Full-passage control: **71%**
- Extracted relevant facts retaining all versions: **74%**
- Newest-fact consolidation: **93%**

On the 99 questions without exact SH 32K overlap, consolidation fixed 21 control errors and introduced zero regressions. The method uses benchmark-specific entity/relation templates and was evaluated on single-hop questions.

## Distinguishing the experiments

| Experiment | Control | Treatment |
|---|---:|---:|
| Initial adapted SH 32K retrieval baseline | 27% | — |
| Paired SH 32K relevance versus conflict-aware ranking | 79% | 61% |
| SH 32K consolidation development, complete fact chunks | 82% | 97% |
| SH 64K frozen consolidation validation | 71% | 93% |

Controls from different stages are not interchangeable. The main controlled gain is 71% to 93%, not 27% to 93%. The contribution is an implemented consolidation method, controlled comparisons, and error analysis within this benchmark setting; literature-wide novelty is not claimed.

## Verify locally

After downloading or cloning this repository:

```bash
cd Final_Project
python scripts/analyze.py
python scripts/prepare_evidence.py --verify-only --output runs/check
```

These commands use Python 3.10 or later and need no API credentials. The recorded outputs were also rescored with the preserved upstream evaluator, reproducing all four metrics for 1,200 archived answer records. New hosted-model runs may differ from historical outputs.

## Repository organization

All maintained final-project material is under [`Final_Project/`](Final_Project/):

- `src/` — frozen ranking source and earlier versions
- `scripts/` — analysis, evidence preparation, error audit, and optional API replay
- `notebooks/` — clean reproduction notebook and historical baseline notebook
- `results/` — immutable experiment archives and regenerated summaries
- `report/` — report PDF, LaTeX source, bibliography, and NeurIPS style
- `docs/` — provenance, validation record, and error analysis
- `tests/` — focused checks of the research logic

The original `DeepSeekMemoryAgentBench.ipynb` and `factconsolidation_sh_results.json` at the repository root are preserved from the initial HW3 baseline submission. Use the new notebook for the final-project workflow.

## Attribution and AI assistance

This project builds on [MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) by Yuanzhe Hu, Yu Wang and Julian McAuley, described in [Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions](https://arxiv.org/abs/2507.05257).

The original repository supplies the benchmark, prompt templates and evaluation framework. The adapted implementation uses local Contriever embeddings and DeepSeek generation. Vendored upstream files retain their MIT license. Generative AI assisted implementation, debugging, analysis, documentation and LaTeX formatting; the report contains the full disclosure.
