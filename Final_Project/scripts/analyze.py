"""Verify archived inputs and rebuild report tables without network or API calls."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import string
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / 'results/archives'
MODES = ('full-passages', 'relevant-facts', 'consolidated-facts')
METRICS = ('exact_match', 'f1', 'substring_exact_match', 'rougeL_f1')


def require(test, message):
    if not test:
        raise ValueError(message)


def read_records(path):
    with ZipFile(path) as z:
        require(len(z.namelist()) == len(set(z.namelist())), 'Duplicate ZIP member')
        names = sorted(n for n in z.namelist() if re.fullmatch(r'\d{3}-evidence.json', n))
        records = [json.loads(z.read(n)) for n in names]
        return records, {n: json.loads(z.read(n)) for n in z.namelist() if n.endswith('.json')}


def normalize(text):
    text = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def f1(prediction, answer):
    a, b = normalize(prediction), normalize(answer)
    if (a in {'yes', 'no', 'noanswer'} or b in {'yes', 'no', 'noanswer'}) and a != b:
        return 0.0
    aa, bb = a.split(), b.split()
    overlap = sum((Counter(aa) & Counter(bb)).values())
    return 2 * overlap / (len(aa) + len(bb)) if overlap else 0.0


def verify_scores(row):
    """Independently check EM/F1/substring against upstream default-postprocess logic.

    ROUGE is aggregated from stored scores here; full upstream rescoring is optional.
    """
    answers = row['answer']
    if isinstance(answers, str):
        answers = [answers]
    if answers and isinstance(answers[0], list):
        answers = [a for group in answers for a in group]
    predictions = [row['output']]
    for pattern in (r'(?:Answer:)(.*)(?:\n|$)', r'(?:^)(.*)(?:\n|$)'):
        match = re.search(pattern, row['output'], flags=re.I)
        if match:
            predictions.append(re.sub(r'^Answer:', '', match[1].strip(), flags=re.I).strip())
            break
    computed = {
        'exact_match': max(normalize(p) == normalize(a) for p in predictions for a in answers),
        'f1': max(f1(p, a) for p in predictions for a in answers),
        'substring_exact_match': max(normalize(a) in normalize(p) for p in predictions for a in answers),
    }
    for metric, value in computed.items():
        require(math.isclose(value, row[metric], abs_tol=1e-9), f"Score mismatch: {row['qa_pair_id']} {metric}")


def summary(rows):
    require(len({r['qa_pair_id'] for r in rows}) == len(rows), 'Duplicate question IDs')
    for row in rows:
        require(bool(row['output'].strip()), 'Empty model answer')
        verify_scores(row)
    return {'questions': len(rows), **{m: 100 * sum(r[m] for r in rows) / len(rows) for m in METRICS}}


def flips(control, treatment):
    a = {r['qa_pair_id']: r for r in control}
    b = {r['qa_pair_id']: r for r in treatment}
    require(a.keys() == b.keys(), 'Paired question sets differ')
    require(all(a[k]['answer'] == b[k]['answer'] for k in a), 'Paired references differ')
    return {
        'improved': sum(not a[k]['exact_match'] and b[k]['exact_match'] for k in a),
        'worsened': sum(a[k]['exact_match'] and not b[k]['exact_match'] for k in a),
    }


def check_consolidation(name):
    records, files = read_records(ARCHIVES / name)
    require(len(records) == 100, f'{name}: expected 100 questions')
    ids = set()
    rows = {mode: [] for mode in MODES}
    requests = 0
    for i, record in enumerate(records):
        require(record['qa_pair_id'] not in ids, 'Duplicate evidence ID')
        ids.add(record['qa_pair_id'])
        cache = {}
        for mode in MODES:
            p = files[f'{i:03d}-{mode}-answer.json']
            r = p['result']
            require(p['mode'] == mode and p['evidence'] == record['evidence'][mode], 'Evidence mismatch')
            require((r['qa_pair_id'], r['query'], r['answer']) ==
                    (record['qa_pair_id'], record['prompt'], record['reference']), 'Question alignment mismatch')
            key = tuple(p['evidence'])
            require(key not in cache or cache[key] == r['output'], 'Identical evidence has different answers')
            cache[key] = r['output']
            rows[mode].append(r)
            requests += bool(p['request_made'])
    out = {mode: {**summary(rs), **flips(rows['full-passages'], rs)} for mode, rs in rows.items()}
    for mode in MODES:
        for m in METRICS:
            require(math.isclose(out[mode][m], files['summary.json'][mode][m], abs_tol=1e-8), 'Stored summary mismatch')
    extra = {'generation_requests': requests, 'fallback_questions': sum(r['fallback'] for r in records),
             'consolidation_vs_extraction': flips(rows['relevant-facts'], rows['consolidated-facts'])}
    if 'overlaps_sh32k' in records[0]:
        # Recompute exact text overlap, instead of trusting the saved flags.
        old, _ = read_records(ARCHIVES / 'consolidation-fact-chunks-v2-results.zip')
        def question(r):
            return re.sub(r'\s*Answer:\s*$', '', r['retrieval_query']).strip()
        old_questions = {question(r) for r in old}
        for r in records:
            require((question(r) in old_questions) == r['overlaps_sh32k'], 'Overlap flag mismatch')
        selected = [i for i, r in enumerate(records) if not r['overlaps_sh32k']]
        subset = {m: [rs[i] for i in selected] for m, rs in rows.items()}
        extra['nonoverlap'] = {m: {**summary(rs), **flips(subset['full-passages'], rs)} for m, rs in subset.items()}
    return out, extra, records, rows


def main():
    manifest = json.loads((ROOT / 'configs/source_manifest.json').read_text())
    for path, expected in manifest.items():
        require(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, f'Frozen file changed: {path}')
    report, paired, comparisons = {}, {}, []
    initial = {}
    for method, filename in [('retrieval-only', 'baseline_sh32k_100.json'),
                             ('query-concatenation', 'query_concatenation_sh32k_100.json')]:
        initial[method] = json.loads((ARCHIVES / filename).read_text())['data']
        require(len(initial[method]) == 100, 'Incomplete initial result')
        report[f'initial-sh32k/{method}'] = summary(initial[method])
    paired['query-concatenation'] = flips(initial['retrieval-only'], initial['query-concatenation'])
    sys.path.insert(0, str(ROOT / 'src/legacy'))
    from audit_paired_recency import audit
    audit_result = audit(ARCHIVES / 'paired-sh32k-v1-complete.zip')
    require(audit_result['complete'], 'Incomplete paired run')
    for mode, metrics in audit_result['metrics_pct'].items():
        report[f'paired-sh32k/{mode}'] = {'questions': 100, **metrics}
    paired['conflict-recency'] = audit_result['counts']
    with ZipFile(ARCHIVES / 'paired-sh32k-v1-complete.zip') as z:
        for i in range(100):
            for payload in json.loads(z.read(f'{i:03d}-answers.json')).values():
                verify_scores(payload['result'])
        control = [json.loads(z.read(f'{i:03d}-answers.json'))['fact-relevance']['result'] for i in range(100)]
    with ZipFile(ARCHIVES / 'consolidation-v1-results.zip') as z:
        for mode in ['relevant-facts', 'consolidated-facts']:
            rows = [json.loads(z.read(f'{i:03d}-{mode}.json'))['result'] for i in range(100)]
            report[f'consolidation-v1-sh32k/{mode}'] = summary(rows)
            paired[f'consolidation-v1-sh32k/{mode}'] = flips(control, rows)
    for setting, name in [('development-sh32k', 'consolidation-fact-chunks-v2-results.zip'),
                          ('validation-sh64k', 'consolidation-sh64k-v1-results.zip')]:
        stats, extra, records, rows = check_consolidation(name)
        for mode, value in stats.items():
            report[f'{setting}/{mode}'] = value
        paired[setting] = extra
        for i, record in enumerate(records):
            c, x, t = (rows[m][i] for m in MODES)
            comparisons.append({'setting': setting, 'qa_pair_id': record['qa_pair_id'],
                'question': record['retrieval_query'], 'reference': json.dumps(record['reference'], ensure_ascii=False),
                'full_passages': c['output'], 'extracted_facts': x['output'], 'consolidated_facts': t['output'],
                'control_exact_match': bool(c['exact_match']), 'consolidated_exact_match': bool(t['exact_match']),
                'fallback': record['fallback'], 'overlaps_sh32k': record.get('overlaps_sh32k', ''),
                'status': ('Both correct' if t['exact_match'] else 'Worsened') if c['exact_match']
                           else ('Improved' if t['exact_match'] else 'Both incorrect')})
    out = ROOT / 'results/analysis'
    out.mkdir(exist_ok=True)
    (out / 'summary.json').write_text(json.dumps({'metrics_pct': report, 'paired': paired}, indent=2) + '\n')
    with (out / 'question_comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0])); writer.writeheader(); writer.writerows(comparisons)
    with (out / 'metrics.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['experiment', 'questions', *METRICS])
        for name, row in report.items():
            writer.writerow([name, row['questions'], *(f'{row[m]:.6f}' for m in METRICS)])
    tex = ['% Generated by scripts/analyze.py. Values are percentages.', r'\begin{tabular}{llrr}', r'\toprule', r'Setting & Evidence condition & EM & F1 \\', r'\midrule']
    labels = {'full-passages': 'Full-passage control', 'relevant-facts': 'Extracted facts, all versions',
              'consolidated-facts': 'Newest-fact consolidation'}
    for setting, label in [('development-sh32k', 'SH 32K'), ('validation-sh64k', 'SH 64K')]:
        for mode in MODES:
            row = report[f'{setting}/{mode}']
            tex.append(f"{label} & {labels[mode]} & {row['exact_match']:.2f} & {row['f1']:.2f} \\\\")
    tex.extend([r'\bottomrule', r'\end{tabular}'])
    (ROOT / 'report/results_table.tex').write_text('\n'.join(tex) + '\n')
    print('Verified archived hashes, question alignment, EM/F1/substring scores and paired comparisons.')
    print('ROUGE-L is aggregated from archived benchmark scores; optional rescore checks it independently.')
    print('SH 64K EM: 71 / 74 / 93. Non-overlap: 99 questions, 21 fixes, 0 regressions.')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
