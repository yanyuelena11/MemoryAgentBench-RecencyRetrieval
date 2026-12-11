# Packaging validation

Checked locally during packaging, completed 2026-12-10.

- All frozen source and archive SHA-256 checks passed.
- Independently recomputed EM, token F1 and substring EM from all archived outputs used by the analysis.
- The unchanged upstream evaluator reproduced EM, F1, substring EM and ROUGE-L for all 1,200 archived answer records.
- Question IDs, prompts, references and delivered evidence align for both final 100-question consolidation experiments.
- Both complete corpora reconstruct to their historical chunk-list hashes: 66 SH 32K chunks and 132 SH 64K chunks.
- The appropriate frozen parser reproduces every saved extracted/consolidated evidence record for both final settings.
- Exact question overlap was recomputed; the SH 64K non-overlap subset has 99 questions, 21 fixes and zero regressions against full passages.
- All default cells in the maintained notebook executed locally with API calls and model downloads disabled.
- Five focused tests passed for conflict gating, recency/relevance tradeoffs, consolidation, fallback and reference-answer isolation.
- Maintained Python scripts and notebook code cells parse successfully.
- A scan found no key-like credentials in publishable text files; notebook outputs and execution state were removed.

The paid replay entry point passed a dry run and a mock-client test of generation,
three-condition scoring, atomic writes, and resume without duplicate requests.
The real provider integration was not executed. No DeepSeek requests
were sent during packaging. The heavy ranking reconstruction was not rerun with
model downloads. These are documented optional paths, not claims of repeated
historical accuracy. `configs/analysis_validation_environment.json` records the
software environment used for the independent metric rescore.

The revised six-page NeurIPS-style PDF was compiled and all pages visually inspected on 2026-12-11. Related work and contribution framing were checked against MemoryAgentBench v4, MQuAKE, and Mem0; experimental results were unchanged.
