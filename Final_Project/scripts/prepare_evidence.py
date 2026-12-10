"""Recompute relevance ranking and consolidation from the preserved complete corpus.

Uses the frozen archive's passage union (all 66/132 chunks), not reference answers
for selection. This is a reconstructed preparation driver, not the historical
Colab cell. Model snapshots were not recorded in that run; rankings can differ.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from analyze import ROOT, ARCHIVES, read_records, require


def corpus(records, expected_count):
    passages = {t for r in records for t in r['evidence']['full-passages']}
    require(len(passages) == expected_count, 'Archive does not contain the entire candidate corpus')
    ordered = sorted(passages, key=lambda t: int(re.match(r'(\d+)\.', t)[1]))
    return ordered


def select_evidence(catalog, question, selected):
    from src.recency_ranking import question_slot, question_text
    target = question_slot(question_text(question))
    facts = {f.serial: f for chunk in selected for f in catalog.in_chunk(chunk) if target and f.slot == target}
    # Preserve original selected-passage order, then fact serial within passage.
    ordered = []
    seen = set()
    for chunk in selected:
        for fact in sorted(catalog.in_chunk(chunk), key=lambda f: f.serial):
            if fact.serial in facts and fact.serial not in seen:
                ordered.append(fact); seen.add(fact.serial)
    latest = {}
    for fact in ordered:
        if fact.slot not in latest or latest[fact.slot].serial < fact.serial:
            latest[fact.slot] = fact
    retained = [f for f in ordered if latest[f.slot].serial == f.serial]
    def texts(fs):
        return [f'{f.serial}. {f.text}' for f in fs] or selected
    return {'full-passages': selected, 'relevant-facts': texts(ordered),
            'consolidated-facts': texts(retained)}, not ordered


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=ARCHIVES / 'consolidation-sh64k-v1-results.zip')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=5)
    p.add_argument('--verify-only', action='store_true', help='Check corpus and extraction without model downloads')
    args = p.parse_args()
    sys.path.insert(0, str(ROOT))
    records, files = read_records(args.archive)
    if records[0]['qa_pair_id'].startswith('factconsolidation_sh_32k'):
        from src.legacy import recency_ranking as ranking
        ranking_path = ROOT / 'src/legacy/recency_ranking.py'
    else:
        from src import recency_ranking as ranking
        ranking_path = ROOT / 'src/recency_ranking.py'
    manifest = files['manifest.json']
    chunks = corpus(records, manifest['candidate_count'])
    require(hashlib.sha256(json.dumps(chunks, ensure_ascii=False).encode()).hexdigest() == manifest['chunks_sha256'],
            'Reconstructed chunk order/hash differs from the historical run')
    catalog = ranking.FactCatalog('\n'.join(chunks))
    require(sum(len(catalog.in_chunk(c)) for c in chunks) == len(catalog.facts), 'Lost or split fact')
    recognized = 0
    differences = []
    for r in records:
        evidence, fallback = select_evidence(catalog, r['retrieval_query'], r['evidence']['full-passages'])
        recognized += not fallback
        if evidence != r['evidence']:
            differences.append(r['qa_pair_id'])
    print(f'{len(catalog.facts)} complete facts, {len(chunks)} chunks, {recognized} questions with matching selected facts.')
    print(f'Differences from historical extraction: {differences}')
    if args.verify_only:
        require(not differences, 'Extraction differs from archived evidence')
        return
    require(1 <= args.limit <= len(records), 'Invalid question limit')
    require(not args.output.exists(), 'Use a new output directory for recomputed rankings')
    import torch
    import numpy as np
    import faiss
    from transformers import AutoTokenizer, AutoModel
    tokenizer = AutoTokenizer.from_pretrained('facebook/contriever')
    model = AutoModel.from_pretrained('facebook/contriever').eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    def embed(text):
        inputs = tokenizer(text, padding=True, truncation=True, return_tensors='pt').to(device)
        with torch.no_grad():
            # Match the benchmark's normalized CLS pooling, not mean pooling.
            vector = torch.nn.functional.normalize(model(**inputs).last_hidden_state[:,0,:], p=2, dim=1)
        return vector.cpu().numpy().astype('float32')
    matrix = np.concatenate([embed(c) for c in chunks])
    index = faiss.IndexFlatL2(matrix.shape[1]); index.add(matrix)
    ranker = ranking.RecencyRanker(catalog, ranking.CrossEncoderScorer(device=device))
    args.output.mkdir(parents=True)
    prepared = []
    for i, record in enumerate(records[:args.limit]):
        distances, positions = index.search(embed(record['retrieval_query']), len(chunks))
        candidates = [(chunks[int(j)], float(d)) for j, d in zip(positions[0], distances[0])]
        selected, trace = ranker.rank(record['retrieval_query'], candidates, mode='fact-relevance', top_k=10)
        evidence, fallback = select_evidence(catalog, record['retrieval_query'], selected)
        prepared.append({**record, 'evidence': evidence, 'fallback': fallback})
        (args.output / f'{i:03d}-trace.json').write_text(json.dumps(trace, ensure_ascii=False))
        print(f"Prepared {i+1}/{args.limit}: {record['qa_pair_id']}", flush=True)
    (args.output / 'records.json').write_text(json.dumps(prepared, ensure_ascii=False, indent=2))
    (args.output / 'provenance.json').write_text(json.dumps({
        'source_archive_sha256': hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        'ranking_source_sha256': hashlib.sha256(ranking_path.read_bytes()).hexdigest(),
        'candidate_count': len(chunks), 'device': device, 'historical_driver': False,
        'mode': 'fact-relevance', 'top_k': 10}, indent=2))


if __name__ == '__main__':
    main()
