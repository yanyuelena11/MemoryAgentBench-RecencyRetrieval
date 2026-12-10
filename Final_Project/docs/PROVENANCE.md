# Experiment provenance

## Version boundaries

| Stage | Evidence and source | Status |
|---|---|---|
| Initial reproduction | Historical baseline notebook and 100-answer JSON | 27% EM; adapted models, not a model-for-model paper replication |
| Query concatenation | `query_concatenation_sh32k_100.json` | Local archive 29% EM; excluded from the report at the author’s request |
| Paired recency experiment | 65 archived dialogue-wrapped passages, older ranker | 79% versus 61%; same selected ten texts, order differs on 41 questions |
| Initial consolidation | Saved paired-control responses and new fact-condition responses | 79%, 78%, 94%; developmental |
| Complete fact chunks, SH 32K | 2,310 facts, 66 chunks, older occupation parser | 82%, 81%, 97%; developmental |
| Frozen validation, SH 64K | 4,580 facts, 132 chunks, corrected occupation parser | 71%, 74%, 93%; 100 questions, 99 without exact question overlap |

The three percentages in each consolidation row refer to full passages, extracted
matching facts retaining all versions, and latest matching facts after consolidation.
Only within-stage comparisons isolate those evidence conditions. SH 32K fixes
were development decisions. SH 64K error inspection did not update the frozen rules.

## Exact source versions

- Earlier ranker SHA-256: `0223b3f02030c49d201b5a5a4ca47cdc15b73f313d53ea96b5c921bbdbf4dc21`.
- Frozen SH 64K ranker SHA-256: `1c2d7928daebcf4b4657f1f65ee29a1cf928d05a83b0900a801934b879531678`.
- Benchmark Git commit: `538026089d1a8a8eff05121d0db89b388f360eba`.
- System-prompt SHA-256: `fbb5a811635de72d10075fa9ef51c69e6e33b8ea4ed5fbfd193526910de6a2a5`.

Every preserved archive and source file has a SHA-256 entry in
`configs/source_manifest.json`. The manifests are integrity checks, not signatures
or proof of experimental validity. The archived fields and question alignment are
also checked independently by the analysis scripts.

## What is and is not reproduced

1. **Analysis reproduction:** deterministic recomputation of result tables, answer
   flips and overlap subsets from preserved outputs. No API key or network needed.
2. **Upstream rescoring:** recomputes EM, F1, substring EM and ROUGE-L using the
   unchanged upstream utility file. Requires the small replay dependency set.
3. **Evidence verification:** reconstructs every complete chunk from the union of
   archived full passages, checks the original chunk-list hash, reruns extraction
   and consolidation, and compares all delivered evidence against the archive.
4. **Generation replay:** sends preserved evidence and prompts to the provider.
   It produces new results in `runs/`, not replacement historical scores.
5. **Ranking reconstruction:** reruns the relevance model on all preserved chunks.
   The clean driver was created after the experiments. It is not the original
   interactive notebook, and new model downloads can differ from historical ones.

The original baseline notebook and earlier helper modules are retained as historical
source. The latest interactive Colab notebook was not present in the supplied local
folder. This package reconstructs the final three-condition workflow from the
frozen ranker, archived evidence, and verified upstream prompt/evaluation code.

Historical Python package versions and Hugging Face model revision IDs were not
recorded. Requirements files deliberately do not claim to be historical lockfiles.
New replay runs save their installed package versions, request settings, provider
model label, finish reason and usage. API aliases and provider behavior can change.

## Query-concatenation discrepancy

The local archive contains 100 unique question IDs, 29 exact matches, 30.40% F1,
and 7 improvements / 5 regressions relative to the preserved 27% baseline.
An earlier conversation reported 25 exact matches and 6 improvements / 8 regressions.
There is no local artifact establishing that earlier run. Do not merge the two
results, infer that they are the same run, or describe query concatenation as a
verified negative result from this local file. The author chose to leave this experiment out of the report. The saved 29% run remains archived; the earlier 25% claim is not supported by an available local artifact.

The exact query-concatenation editing cell was not included in the local baseline
notebook. Its result can be rescored, but exact regeneration of that historical
variant is not claimed by the clean replay driver.

## Uncompleted experiment

`chunk-recency` implements a general chunk-recency bonus. No complete 100-question
evaluation for it is present. Its result must not be equated with the completed
`conflict-recency` experiment, which gates bonuses on detected conflicts, exact
entity/relation matches, and relevance of at least 0.5.

## Publication preparation

The package is published in the Final_Project folder of
https://github.com/yanyuelena11/MemoryAgentBench-RecencyRetrieval. The current report
is a final-project draft because final submission instructions and length limits
have not yet been provided. Preserve the original HW3 submission separately.
