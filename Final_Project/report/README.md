# Report source

`Final_Report.tex` is a final-project draft using the supplied NeurIPS 2025 style.
It replaces the HW3 future-plan framing with completed experiments and analysis.
The original HW3 report remains untouched outside this package.

Query concatenation is omitted at the author's request. No future-work section is
included. The headline comparison is the frozen SH 64K full-passage control
(71% EM) versus newest-fact consolidation (93% EM).

To rebuild the numeric table, run from the project root:

```bash
python scripts/analyze.py
```

To compile locally from this folder:

```bash
tectonic Final_Report.tex
```

For Overleaf, upload `Final_Report.tex`, `results_table.tex`, `references.bib`,
and `neurips_2025.sty`, then set `Final_Report.tex` as the main document.
The `preprint` option currently keeps the author visible and adds the style's
preprint footer. This is course-project formatting, not a conference submission.

The final course-specific length/section requirements are not available yet.
The code-availability paragraph links to the project repository on GitHub.
