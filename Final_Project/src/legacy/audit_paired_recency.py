"""Check a paired SH 32K archive and summarize the completed question pairs."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from recency_ranking import entity_key


MODES = ("fact-relevance", "conflict-recency")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def supporting_rank(ranking, reference):
    """Use a supporting rank only when the latest parsed fact matches a reference."""
    matching = ranking.get("matching_facts", [])
    if not matching:
        return None
    latest = max(fact["serial"] for fact in matching)
    references = reference if isinstance(reference, list) else [reference]
    acceptable = {entity_key(text) for text in references if isinstance(text, str)}
    return min((fact["rank"] for fact in matching if fact["serial"] == latest
                and fact.get("value") in acceptable), default=None)


def audit(path):
    with ZipFile(path) as archive:
        members = archive.namelist()
        require(len(members) == len(set(members)), "Duplicate archive member")
        settings = json.loads(archive.read("settings.json"))
        corpus = json.loads(gzip.decompress(archive.read("passages.json.gz")))
        require(all(digest(text) == key for key, text in corpus.items()), "Passage hash mismatch")
        require(digest(json.dumps(corpus, sort_keys=True, ensure_ascii=False)) == settings["corpus_sha256"],
                "Corpus hash mismatch")
        require(len(corpus) == settings["candidate_k"], "Wrong corpus size")
        frozen = {name[:3]: json.loads(archive.read(name)) for name in members
                  if re.fullmatch(r"\d{3}-frozen\.json", name)}
        generated = {name[:3]: json.loads(archive.read(name)) for name in members
                     if re.fullmatch(r"\d{3}-answers\.json", name)}

    require(generated.keys() <= frozen.keys(), "Answers without frozen inputs")
    require(len(frozen) <= settings["questions"], "Too many frozen questions")
    question_ids = set()
    counts = Counter()
    totals = {mode: Counter() for mode in MODES}
    retrieval_totals = {mode: Counter() for mode in MODES}
    examples = []
    for key, pair in sorted(frozen.items()):
        qa_id = pair["qa_pair_id"]
        require(qa_id not in question_ids, f"Duplicate question {qa_id}")
        question_ids.add(qa_id)
        candidates = [hash_id for hash_id, _ in pair["candidate_hashes_and_distances"]]
        require(len(candidates) == len(corpus) and set(candidates) == set(corpus), f"Candidate mismatch for {qa_id}")
        orders = {}
        for mode in MODES:
            hashes = pair["rankings"][mode]["ordered_passages"]
            require(len(hashes) == len(set(hashes)) == settings["top_k"] and set(hashes) <= corpus.keys(),
                    f"Invalid final passages for {qa_id}, {mode}")
            orders[mode] = hashes

        actual = generated.get(key, {})
        require(actual.keys() <= set(MODES), f"Unexpected condition for {qa_id}")
        for mode, payload in actual.items():
            result = payload["result"]
            require(payload["ordered_passages"] == orders[mode], f"Generation order drift for {qa_id}, {mode}")
            require(result["qa_pair_id"] == qa_id and result["query"] == pair["prompt"] and result["answer"] == pair["reference"],
                    f"Generation record mismatch for {qa_id}, {mode}")
            require(isinstance(result["output"], str) and result["output"].strip(), f"Empty answer for {qa_id}, {mode}")
        if set(actual) != set(MODES):
            continue

        order_changed = orders[MODES[0]] != orders[MODES[1]]
        set_changed = set(orders[MODES[0]]) != set(orders[MODES[1]])
        requests = sum(actual[mode]["request_made"] for mode in MODES)
        require(requests == 1 + order_changed, f"Unexpected generation count for {qa_id}")
        control, treatment = (actual[mode]["result"] for mode in MODES)
        if not order_changed:
            require(control["output"] == treatment["output"], f"Unchanged input has different outputs for {qa_id}")

        counts["completed"] += 1
        counts["generation_requests"] += requests
        counts["changed_order"] += order_changed
        counts["changed_passage_set"] += set_changed
        counts["output_changed"] += control["output"] != treatment["output"]
        counts["improved"] += not control["exact_match"] and treatment["exact_match"]
        counts["worsened"] += control["exact_match"] and not treatment["exact_match"]
        counts["conflict_detected"] += pair["rankings"][MODES[1]]["conflict_detected"]
        ranks = {mode: supporting_rank(pair["rankings"][mode], pair["reference"]) for mode in MODES}
        if all(rank is not None for rank in ranks.values()):
            counts["verified_support"] += 1
            counts["support_rank_improved"] += ranks[MODES[1]] < ranks[MODES[0]]
            counts["support_rank_worsened"] += ranks[MODES[1]] > ranks[MODES[0]]
            for mode, rank in ranks.items():
                retrieval_totals[mode]["rank_1"] += rank == 1
                retrieval_totals[mode]["top_10"] += rank <= 10
                retrieval_totals[mode]["reciprocal_rank"] += 1 / rank
        for mode in MODES:
            row = actual[mode]["result"]
            for metric in ("exact_match", "f1", "substring_exact_match", "rougeL_f1"):
                totals[mode][metric] += row[metric]
        if control["exact_match"] != treatment["exact_match"]:
            examples.append({"qa_pair_id": qa_id, "reference": pair["reference"],
                             "relevance_only": control["output"], "conflict_aware": treatment["output"],
                             "improved": bool(treatment["exact_match"]),
                             "changed_passage_set": set_changed, "supporting_ranks": ranks})

    n = counts["completed"]
    return {
        "target_questions": settings["questions"], "frozen_questions": len(frozen),
        "complete": n == settings["questions"],
        "counts": dict(counts),
        "metrics_pct": {mode: {metric: round(100 * value / n, 6) for metric, value in total.items()}
                        for mode, total in totals.items()} if n else {},
        "verified_support_pct": {
            mode: {metric: round(100 * value / counts["verified_support"], 6) for metric, value in total.items()}
            for mode, total in retrieval_totals.items()
        } if counts["verified_support"] else {},
        "answer_flips": examples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive), ensure_ascii=False, indent=2))
