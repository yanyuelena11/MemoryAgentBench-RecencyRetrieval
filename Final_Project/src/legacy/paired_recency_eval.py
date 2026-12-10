"""Hold the actual MemoryAgentBench passages fixed across two reranking conditions."""

from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import re
from time import perf_counter

from recency_ranking import RecencyRanker


CONDITIONS = ("fact-relevance", "conflict-recency")


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def baseline_retrieval_query(prompt):
    # Match the upstream RAGSystem extraction for FactConsolidation.
    match = re.search(r"Now Answer the Question:\s*(.*)", prompt, re.DOTALL)
    if not match:
        raise ValueError("Expected a formatted FactConsolidation question")
    return match[1]


def prepare_pair(retriever, ranker, record, *, candidate_k=65, top_k=10,
                 weight=0.10, min_relevance=0.50):
    """Search once, score once, and rank the exact same passage strings twice."""
    if not 1 <= top_k <= candidate_k:
        raise ValueError("Require 1 <= top_k <= candidate_k")
    prompt, reference, qa_id = record
    if not qa_id:
        raise ValueError("A benchmark question ID is required")
    query = baseline_retrieval_query(prompt)

    start = perf_counter()
    found = retriever.vectorstore.similarity_search_with_score(query, k=candidate_k)
    candidates = tuple((doc.page_content, float(distance)) for doc, distance in found)

    @lru_cache(maxsize=1)
    def shared_scores(question, statements):
        return tuple(ranker.scorer(question, statements))

    paired_ranker = RecencyRanker(ranker.catalog, shared_scores)
    passages = {text_hash(text): text for text, _ in candidates}
    rankings = {}
    scores_by_serial = {}
    for mode in CONDITIONS:
        selected, trace = paired_ranker.rank(
            query, candidates, mode=mode, weight=weight,
            min_relevance=min_relevance, top_k=top_k,
        )
        if len(selected) != top_k:
            raise ValueError(f"{qa_id} has only {len(selected)} distinct chunks for top_k={top_k}")
        scores_by_serial[mode] = {
            fact["serial"]: fact["relevance"]
            for chunk in trace["chunks"] for fact in chunk["facts"]
        }
        relevant_ids = set(trace["matching_fact_ids"])
        rankings[mode] = {
            "passage_hashes": [text_hash(text) for text in selected],
            "conflict_detected": trace["conflict_detected"],
            "matching_facts": sorted((
                {**fact, "rank": chunk["reranked_position"]}
                for chunk in trace["chunks"] for fact in chunk["facts"]
                if fact["serial"] in relevant_ids
            ), key=lambda fact: (fact["serial"], fact["rank"])),
        }
    relevance = scores_by_serial[CONDITIONS[0]]
    if scores_by_serial[CONDITIONS[1]] != relevance or (relevance and shared_scores.cache_info().misses != 1):
        raise RuntimeError(f"Relevance scoring diverged between conditions for {qa_id}")

    control = rankings["fact-relevance"]["passage_hashes"]
    treatment = rankings["conflict-recency"]["passage_hashes"]
    return {
        "qa_pair_id": qa_id, "prompt": prompt, "reference": reference,
        "retrieval_query": query, "top_k": top_k, "candidate_k": candidate_k,
        "weight": weight, "min_relevance": min_relevance,
        "candidates": [{"hash": text_hash(text), "distance": distance} for text, distance in candidates],
        "passages": passages, "relevance_by_serial": relevance, "rankings": rankings,
        "same_passage_set": set(control) == set(treatment),
        "same_passage_order": control == treatment,
        "paired_preparation_seconds": perf_counter() - start,
    }


def save_pairs(retriever, ranker, records, path, **options):
    """Write one independently inspectable record per question, without API calls."""
    count = 0
    seen_ids = set()
    with open(path, "x", encoding="utf-8") as output:
        for record in records:
            pair = prepare_pair(retriever, ranker, record, **options)
            qa_id = pair["qa_pair_id"]
            if qa_id in seen_ids:
                raise ValueError(f"Duplicate question ID: {qa_id}")
            seen_ids.add(qa_id)
            print(json.dumps(pair, ensure_ascii=False, allow_nan=False), file=output, flush=True)
            count += 1
            print(f"Frozen {count}: {qa_id}", flush=True)
    return count


class FrozenRetriever:
    def __init__(self, query, passages):
        self.query = query
        self.passages = passages

    def retrieve(self, query, top_k):
        if query != self.query or top_k != len(self.passages):
            raise ValueError("The benchmark requested a different query or passage count")
        return self.passages


def _generate_pair(pair, index, rag_system, system_message, tokenizer):
    """Invoke the stock RAG generator, reusing the outcome for identical inputs."""
    output_by_passages = {}
    outputs = {}
    # Alternate request order across questions when the inputs differ.
    modes = CONDITIONS if index % 2 == 0 else tuple(reversed(CONDITIONS))
    for mode in modes:
        keys = tuple(pair["rankings"][mode]["passage_hashes"])
        if keys not in output_by_passages:
            passages = [pair["passages"][key] for key in keys]
            if len(passages) != pair["top_k"] or any(text_hash(text) != key for key, text in zip(keys, passages)):
                raise ValueError(f"A frozen passage failed verification for {pair['qa_pair_id']}")
            rag_system.retriever = FrozenRetriever(pair["retrieval_query"], passages)
            result = rag_system.answer_query(query=pair["prompt"], top_k=pair["top_k"], system_message=system_message)
            answer = result["answer"]
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError(f"Empty generator answer for {pair['qa_pair_id']}")
            output_by_passages[keys] = {
                "output": answer,
                "input_len": len(tokenizer.encode(result["context_used"] + "\n" + pair["prompt"], disallowed_special=())),
                "output_len": len(tokenizer.encode(answer, disallowed_special=())),
                # Paired search/scoring time is tracked once in the preparation record.
                "memory_construction_time": 0.0,
                "query_time_len": result["query_time_len"],
            }
        outputs[mode] = output_by_passages[keys]
    return outputs, len(output_by_passages)


def evaluate_pairs(path, output_path, *, rag_system, system_message, tokenizer,
                   dataset_config, metrics_summarization, expected_count):
    """Generate and score a specified frozen batch using the benchmark evaluator."""
    with open(path, encoding="utf-8") as source:
        pairs = [json.loads(line) for line in source]
    if expected_count < 1 or len(pairs) != expected_count:
        raise ValueError(f"Expected {expected_count} frozen questions, found {len(pairs)}")
    if len({pair["qa_pair_id"] for pair in pairs}) != len(pairs):
        raise ValueError("The frozen file contains duplicate question IDs")
    totals = {mode: (defaultdict(list), []) for mode in CONDITIONS}
    original_retriever = rag_system.retriever
    try:
        with open(output_path, "x", encoding="utf-8") as output:
            for index, pair in enumerate(pairs):
                outputs, requests = _generate_pair(pair, index, rag_system, system_message, tokenizer)
                scored = {}
                for mode in CONDITIONS:
                    metrics, records = totals[mode]
                    totals[mode] = metrics_summarization(
                        dict(outputs[mode]), pair["prompt"], pair["reference"],
                        dataset_config, metrics, records, index, pair["qa_pair_id"],
                    )
                    scored[mode] = totals[mode][1][-1]
                print(json.dumps({
                    "qa_pair_id": pair["qa_pair_id"], "requests": requests,
                    "same_passage_set": pair["same_passage_set"],
                    "same_passage_order": pair["same_passage_order"], "results": scored,
                }, ensure_ascii=False, allow_nan=False), file=output, flush=True)
                print(f"Scored {index + 1}/{expected_count}: {pair['qa_pair_id']}", flush=True)
    finally:
        rag_system.retriever = original_retriever
    return {mode: {key: sum(values) / len(values) for key, values in metrics.items() if values}
            for mode, (metrics, _) in totals.items()}
