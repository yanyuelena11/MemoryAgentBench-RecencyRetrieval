"""Optional paid generation from frozen evidence, using the benchmark prompt format.

This is an archive-evidence replay, not a rerun of retrieval. New outputs are kept
separate from the historical results and may differ even at temperature zero.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

from analyze import ROOT, ARCHIVES, MODES, read_records, summary, flips


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def messages(record, evidence, system_message):
    # Same strings as upstream methods/embedding_retriever.py at the recorded commit.
    memory = '\n'.join(f'Memory {i+1}:\n{text}' for i, text in enumerate(evidence))
    return [{'role': 'system', 'content': system_message},
            {'role': 'user', 'content': memory + '\n' + record['prompt']}]


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=ARCHIVES / 'consolidation-sh64k-v1-results.zip')
    p.add_argument('--prepared', type=Path, help='Optional records.json from prepare_evidence.py')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=5)
    p.add_argument('--model', default='deepseek-flash', help='Historical alias; overrides are new experiments')
    p.add_argument('--run-api', action='store_true', help='Actually send paid API requests; otherwise dry run')
    args = p.parse_args()
    records = json.loads(args.prepared.read_text()) if args.prepared else read_records(args.archive)[0]
    if not 1 <= args.limit <= len(records):
        p.error('Limit must be between 1 and the number of available questions')
    sys.path.insert(0, str(ROOT))
    from vendor.memoryagentbench.templates import SYSTEM_MESSAGE
    expected_hash = 'fbb5a811635de72d10075fa9ef51c69e6e33b8ea4ed5fbfd193526910de6a2a5'
    if hashlib.sha256(SYSTEM_MESSAGE.encode()).hexdigest() != expected_hash:
        raise ValueError('Historical system prompt changed')
    expected_requests = sum(len({tuple(r['evidence'][m]) for m in MODES}) for r in records[:args.limit])
    print(f'{args.limit} questions, at most {expected_requests} unique API requests before resume checks.')
    if not args.run_api:
        print('Dry run only. Add --run-api to generate new answers. No API key required for this check.')
        return
    if not os.environ.get('DEEPSEEK_API_KEY'):
        p.error('Set DEEPSEEK_API_KEY in the environment or Colab Secrets; never put it in source code')
    from openai import OpenAI
    import tiktoken
    from vendor.memoryagentbench.eval_other_utils import metrics_summarization
    client = OpenAI(api_key=os.environ['DEEPSEEK_API_KEY'], base_url='https://api.deepseek.com', timeout=90)
    tokenizer = tiktoken.get_encoding('cl100k_base')
    settings = {'model': args.model, 'temperature': 0.0, 'max_tokens': 10, 'thinking': 'disabled',
                'system_message_sha256': expected_hash, 'records_sha256': digest(records),
                'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'benchmark_commit': '538026089d1a8a8eff05121d0db89b388f360eba'}
    directory = args.output.resolve()
    if directory == ARCHIVES.resolve() or ARCHIVES.resolve() in directory.parents:
        raise ValueError('Refusing to write into historical archives')
    directory.mkdir(parents=True, exist_ok=True)
    setting_path = directory / 'settings.json'
    if setting_path.exists() and json.loads(setting_path.read_text()) != settings:
        raise ValueError('Existing run has different settings. Choose another output directory.')
    atomic_json(setting_path, settings)
    atomic_json(directory / 'environment.json', {'python': sys.version,
        'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
        'last_resumed_utc': datetime.now(timezone.utc).isoformat()})
    all_rows = {mode: [] for mode in MODES}
    for index, record in enumerate(records[:args.limit]):
        cache = {}
        modes = MODES if index % 2 == 0 else tuple(reversed(MODES))
        # Restore completed responses before making any requests for this question.
        for mode in modes:
            path = directory / f'{index:03d}-{mode}-answer.json'
            identity = digest({'settings': settings, 'record': record, 'mode': mode})
            if path.exists():
                saved = json.loads(path.read_text())
                if saved['identity'] != identity:
                    raise ValueError(f'Resume identity mismatch: {path}')
                cache[tuple(record['evidence'][mode])] = saved['result']
        for mode in modes:
            evidence = record['evidence'][mode]
            key = tuple(evidence)
            path = directory / f'{index:03d}-{mode}-answer.json'
            if path.exists():
                saved = json.loads(path.read_text())
            else:
                requested = key not in cache
                response_metadata = None
                if requested:
                    start = time.perf_counter()
                    response = client.chat.completions.create(model=args.model,
                        messages=messages(record, evidence, SYSTEM_MESSAGE), temperature=0.0,
                        max_tokens=10, extra_body={'thinking': {'type': 'disabled'}})
                    elapsed = time.perf_counter() - start
                    answer = response.choices[0].message.content
                    if not isinstance(answer, str) or not answer.strip():
                        raise RuntimeError('Empty answer. Stop and inspect model/thinking settings before continuing.')
                    context = '\n\n'.join(f'Passage {i+1}:\n{t}' for i, t in enumerate(evidence))
                    output = {'output': answer, 'input_len': len(tokenizer.encode(context+'\n'+record['prompt'], disallowed_special=())),
                              'output_len': len(tokenizer.encode(answer, disallowed_special=())),
                              'memory_construction_time': 0.0, 'query_time_len': elapsed}
                    _, scored = metrics_summarization(output, record['prompt'], record['reference'],
                        {'dataset': 'Conflict_Resolution', 'sub_dataset': record['qa_pair_id'].rsplit('_no',1)[0], 'debug': False},
                        defaultdict(list), [], index, record['qa_pair_id'])
                    cache[key] = scored[-1]
                    response_metadata = {'model': response.model, 'finish_reason': response.choices[0].finish_reason,
                        'usage': response.usage.model_dump() if response.usage else None}
                saved = {'identity': digest({'settings': settings, 'record': record, 'mode': mode}),
                    'mode': mode, 'request_made': requested, 'evidence': evidence, 'result': cache[key],
                    'response_metadata': response_metadata}
                atomic_json(path, saved)
            all_rows[mode].append(saved['result'])
        print(f"Completed {index+1}/{args.limit}: {record['qa_pair_id']}", flush=True)
    totals = {m: {**summary(rows), **flips(all_rows['full-passages'], rows)} for m, rows in all_rows.items()}
    atomic_json(directory / 'summary.json', totals)
    print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    main()
