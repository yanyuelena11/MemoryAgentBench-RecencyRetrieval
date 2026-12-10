# MemoryAgentBench-RecencyRetrieval

An empirical study of recency-aware ranking and explicit fact consolidation on
MemoryAgentBench's single-hop FactConsolidation task. The contribution is an
implemented benchmark-specific method, controlled experiments, and error analysis.
This project does not introduce a new benchmark or establish literature-wide novelty.

## Start here

From this folder, with Python 3.10 or later:

```bash
python scripts/analyze.py
python scripts/prepare_evidence.py --verify-only --output runs/check
```

These commands are free and offline. They verify file checksums, question/answer
alignment, EM/F1/substring scores, paired changes, complete fact boundaries, and
the archived SH 64K consolidation evidence. They rebuild the result CSVs and the
LaTeX result table. The first command aggregates stored ROUGE-L scores; use the
optional upstream rescoring command below to recompute ROUGE too.

For Google Colab, open `notebooks/Reproduce_Results.ipynb`. It separates offline
verification, optional rescoring, optional paid generation, and optional reranking.

## Results and fair comparisons

| Experiment | Control EM | Treatment EM | Interpretation |
|---|---:|---:|---|
| Initial SH 32K reproduction | 27% | — | Contriever retrieval and DeepSeek generation |
| SH 32K paired ordering | 79% | 61% | Fact relevance versus conflict-aware recency ranking |
| SH 32K development, complete fact chunks | 82% | 97% | Full passages versus consolidation |
| SH 64K frozen validation | 71% | 93% | Full passages versus consolidation |

SH 64K extracted facts retaining all conflicting versions scored 74%. On the
99 questions without exact SH 32K overlap, consolidation fixed 21 control errors
and introduced zero regressions. The 27%, 79%, 82%, and 71% controls belong to
different settings. Do not describe 27% to 93% as the isolated effect of consolidation.

Query concatenation is excluded from the report at the author's request. Its
historical result remains archived and auditable. Simple general recency scoring
was implemented but has no completed 100-question result in this package. The
61% result is specifically conflict-aware reranking.

## Optional new model outputs

Install the replay dependencies in a fresh environment:

```bash
python -m pip install -r requirements-replay.txt
python scripts/rescore.py
python scripts/replay.py --output runs/sh64k-replay --limit 5
```

The last command is a dry run. To actually generate new answers, supply
`DEEPSEEK_API_KEY` through your environment or Colab Secrets, then explicitly run:

```bash
python scripts/replay.py --output runs/sh64k-replay --limit 5 --run-api
python scripts/replay.py --output runs/sh64k-replay --limit 100 --run-api
```

This replays **archived evidence** using the original benchmark memory formatting,
question prompts, system prompt, temperature 0, 10-token limit and disabled thinking.
Each completed response is saved atomically. Repeating the same command resumes
without regenerating saved answers. Identical evidence shares one answer across
conditions. Use a new output directory if settings change.

The historical model alias is `deepseek-flash`. Availability and provider weights
may change. The runner fails rather than silently choosing a replacement. A
`--model` override is a new experiment and must be reported separately. New API
answers need not reproduce historical percentages, even at temperature zero.

## Optional recomputation of ranking

```bash
python -m pip install -r requirements-ranking.txt
python scripts/prepare_evidence.py --output runs/sh64k-prepared --limit 5
python scripts/replay.py --prepared runs/sh64k-prepared/records.json --output runs/sh64k-new --limit 5 --run-api
```

Preparation downloads Contriever and a MiniLM cross-encoder, reconstructs all 132
original chunks from the archive, embeds them, reranks all candidates, and creates
the three evidence conditions without using reference answers for selection.
It makes no generator API calls. For 100 questions, use a fresh preparation
directory and `--limit 100`. SH 32K can be selected with `--archive
results/archives/consolidation-fact-chunks-v2-results.zip`; its older parser is
selected automatically. This driver was reconstructed during packaging. The
historical model revisions and Python dependency versions were not preserved,
so recomputed rankings are not claimed to be bit-for-bit identical.

## Folder guide

- `report/Final_Report.tex` and `Final_Report.pdf`: final-project report draft.
- `report/results_table.tex`: generated directly from archived per-question scores.
- `src/recency_ranking.py`: exact frozen SH 64K ranking source.
- `src/legacy/`: preserved source for the earlier SH 32K experiments.
- `scripts/`: maintained verification, evidence preparation, and generation entry points.
- `notebooks/Reproduce_Results.ipynb`: clean entry point for Colab or Jupyter.
- `notebooks/Historical_Baseline.ipynb`: original baseline notebook, outputs removed.
- `results/archives/`: unmodified historical results and evidence.
- `results/analysis/`: regenerated summaries and 200 question-level comparisons.
- `configs/source_manifest.json`: SHA-256 checksums of frozen source and results.
- `docs/PROVENANCE.md`: experiment versions, known gaps, and reproducibility limits.
- `docs/ERROR_ANALYSIS.md`: inspected failures and their causes.

## Attribution

This project builds on [MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench)
by Yuanzhe Hu, Yu Wang and Julian McAuley, described in
[Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions](https://arxiv.org/abs/2507.05257).
Dataset: [ai-hyz/MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench).
The recorded benchmark commit is `538026089d1a8a8eff05121d0db89b388f360eba`.

`vendor/memoryagentbench/` preserves the upstream evaluation utilities and prompt
templates unchanged, with the upstream MIT license. Ranking and consolidation
extensions are project code. The benchmark uses normalized CLS embeddings for
its Contriever implementation; the reconstruction follows that implementation.

Generative AI assisted implementation, debugging, analysis, documentation and
LaTeX formatting. See the report's disclosure. No API credentials belong in this
repository. Repository: https://github.com/yanyuelena11/MemoryAgentBench-RecencyRetrieval.
