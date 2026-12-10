# Error analysis

## Chunk boundaries

In the earlier SH 32K representation, serial numbers 2115 and 1386 could end one
passage while their statements began the next. The complete-fact extractor could
not recover these as numbered updates. Whole-fact packing within 512 tokens
preserved the statements and their serials. The two targeted questions then
returned Church of Greece and association football correctly.

The 94% to 97% change also included removing dialogue/timestamp wrappers and fresh
generation. It is not a clean estimate of chunking alone. The within-version
82%/81%/97% comparison is the controlled consolidation result.

## Occupation wording

The fact template initially recognized “works as” but not “works in the field of.”
The newer Sabbatai Zevi occupation fact therefore failed extraction. Adding this
wording selected serial 1568, “superhero,” in the targeted check. This correction
was frozen before SH 64K. The saved full SH 32K v2 result remains 97%, not 98%.

## Seven SH 64K failures

| Question suffix | Category | Finding |
|---|---|---|
| no18 | Reference inconsistency | Red Storm Rising has Tom Clancy at 7 and Torquato Tasso at 1219; the reference retains Tom Clancy |
| no20 | Reference inconsistency | Great Britain's continent is Europe at 2374 and Asia at 2468; the reference retains Europe |
| no26 | Unsupported relation | Child relation for Wilma Flintstone; latest reference-supporting fact 3748 was already in rank-one passage |
| no68 | Unsupported wording | Dataset says “origianl” broadcaster; template expects “original”; latest fact 4379 already rank one |
| no70 | Unsupported relation | Chairperson of Aam Aadmi Party; latest fact 3471 already rank one |
| no75 | Unsupported relation | Employer of Larry Page; latest fact 3493 already rank one |
| no93 | Unsupported relation | Official language of Helsinki; latest fact 2026 already rank one |

The full-context inspection in the research log found no later relevant update for
no18 or no20. Later mentions concern other relations or a different entity. These
are inconsistencies under the task's largest-serial rule, not corrections based
on real-world knowledge. Both remain errors under official scoring, so EM is 93%.

All five parser failures fell back to complete passages and produced older answers.
The final rules were not patched using these validation errors. There were 18
fallback questions overall, so fallback did not always fail.
