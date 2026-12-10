"""Inspect every SH 64K consolidation error against the entire preserved corpus."""
import json
import sys
from analyze import ROOT, ARCHIVES, read_records
from prepare_evidence import corpus


def main():
    sys.path.insert(0, str(ROOT))
    from src.recency_ranking import FactCatalog, question_slot, question_text
    records, files = read_records(ARCHIVES / 'consolidation-sh64k-v1-results.zip')
    catalog = FactCatalog('\n'.join(corpus(records, 132)))
    output = []
    for i, record in enumerate(records):
        result = files[f'{i:03d}-consolidated-facts-answer.json']['result']
        if result['exact_match']:
            continue
        target = question_slot(question_text(record['retrieval_query']))
        matches = [{'serial': f.serial, 'text': f.text, 'value': f.value}
                   for f in catalog.facts.values() if target and f.slot == target]
        output.append({'qa_pair_id': record['qa_pair_id'], 'question': record['retrieval_query'],
            'reference': record['reference'], 'prediction': result['output'],
            'fallback': record['fallback'], 'recognized_slot': target,
            'matching_facts_in_entire_corpus': matches})
    path = ROOT / 'results/analysis/sh64k_error_audit.json'
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(f'Wrote {len(output)} error records to {path}')
    print('Empty parser matches indicate unsupported wording, not absence of facts from the corpus.')


if __name__ == '__main__':
    main()
