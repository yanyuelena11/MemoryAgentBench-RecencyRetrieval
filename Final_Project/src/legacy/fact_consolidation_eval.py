"""Evaluate evidence extraction and latest-fact consolidation on frozen SH inputs."""

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from audit_paired_recency import audit
from paired_recency_eval import FrozenRetriever


CONDITIONS = ('relevant-facts', 'consolidated-facts')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare(archive_path):
    """Select evidence using archived entity/relation matches, without reference answers."""
    audit(archive_path)
    prepared = []
    with ZipFile(archive_path) as archive:
        corpus = json.loads(gzip.decompress(archive.read('passages.json.gz')))
        settings = json.loads(archive.read('settings.json'))
        for index in range(settings['questions']):
            frozen = json.loads(archive.read(f'{index:03d}-frozen.json'))
            control = frozen['rankings']['fact-relevance']
            # Use only facts already present in the control's delivered passages.
            facts = {fact['serial']: fact for fact in control['matching_facts']
                     if fact['rank'] <= settings['top_k']}
            ordered = sorted(facts.values(), key=lambda fact: (fact['rank'], fact['serial']))
            latest = {}
            for fact in ordered:
                slot = tuple(fact['slot'])
                if slot not in latest or fact['serial'] > latest[slot]['serial']:
                    latest[slot] = fact
            retained = [fact for fact in ordered if latest[tuple(fact['slot'])] == fact]
            fallback = [corpus[key] for key in control['ordered_passages']]

            def passages(rows):
                return [f"{fact['serial']}. {fact['text']}" for fact in rows] or fallback

            prepared.append({
                'qa_pair_id': frozen['qa_pair_id'], 'prompt': frozen['prompt'],
                'retrieval_query': frozen['retrieval_query'], 'reference': frozen['reference'],
                'evidence': {'relevant-facts': passages(ordered),
                             'consolidated-facts': passages(retained)},
                'selected_serials': [fact['serial'] for fact in ordered],
                'retained_serials': [fact['serial'] for fact in retained],
                'fallback': not ordered,
                'control': json.loads(archive.read(f'{index:03d}-answers.json'))['fact-relevance']['result'],
            })
    return settings, prepared


def evaluate(archive_path, output_dir, *, rag_system, system_message, tokenizer,
             dataset_config, metrics_summarization, limit=100):
    """Resume from atomic per-request results and reuse identical evidence outputs."""
    settings, records = prepare(archive_path)
    if not 1 <= limit <= len(records):
        raise ValueError('Invalid question limit')
    if hashlib.sha256(system_message.encode()).hexdigest() != settings['system_message_sha256']:
        raise ValueError('Generator system prompt differs from the paired control')
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    totals = defaultdict(list)
    original_retriever = rag_system.retriever
    try:
        for index, record in enumerate(records[:limit]):
            cache = {}
            modes = CONDITIONS if index % 2 == 0 else tuple(reversed(CONDITIONS))
            for mode in modes:
                evidence = record['evidence'][mode]
                identity = digest({'record': record, 'mode': mode, 'settings': settings})
                path = directory / f'{index:03d}-{mode}.json'
                if path.exists():
                    payload = json.loads(path.read_text())
                    if payload['identity'] != identity:
                        raise ValueError(f'Existing result settings differ: {path}')
                else:
                    key = tuple(evidence)
                    requested = key not in cache
                    if requested:
                        rag_system.retriever = FrozenRetriever(record['retrieval_query'], evidence)
                        result = rag_system.answer_query(query=record['prompt'], top_k=len(evidence),
                                                         system_message=system_message)
                        answer = result['answer']
                        if not isinstance(answer, str) or not answer.strip():
                            raise ValueError(f"Empty answer for {record['qa_pair_id']}")
                        agent_output = {
                            'output': answer,
                            'input_len': len(tokenizer.encode(result['context_used'] + '\n' + record['prompt'], disallowed_special=())),
                            'output_len': len(tokenizer.encode(answer, disallowed_special=())),
                            'memory_construction_time': 0.0, 'query_time_len': result['query_time_len'],
                        }
                        _, scored = metrics_summarization(agent_output, record['prompt'], record['reference'],
                            dataset_config, defaultdict(list), [], index, record['qa_pair_id'])
                        cache[key] = scored[-1]
                    payload = {'identity': identity, 'mode': mode, 'request_made': requested,
                               'evidence': evidence, 'result': cache[key]}
                    temporary = path.with_suffix('.tmp')
                    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
                    temporary.replace(path)
                cache[tuple(evidence)] = payload['result']
                totals[mode].append(payload['result'])
            totals['fact-relevance'].append(record['control'])
            print(f"CONSOLIDATION {index + 1}/{limit} | {record['qa_pair_id']}", flush=True)
    finally:
        rag_system.retriever = original_retriever
    summary = {}
    for mode, rows in totals.items():
        summary[mode] = {metric: 100 * sum(row[metric] for row in rows) / len(rows)
                         for metric in ('exact_match', 'f1', 'substring_exact_match', 'rougeL_f1')}
    for mode in CONDITIONS:
        pairs = zip(totals['fact-relevance'], totals[mode])
        flips = [(bool(a['exact_match']), bool(b['exact_match'])) for a, b in pairs]
        summary[mode].update(improved=flips.count((False, True)), worsened=flips.count((True, False)))
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary
