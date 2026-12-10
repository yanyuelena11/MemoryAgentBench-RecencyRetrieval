"""FactConsolidation-SH ranking variants for the MemoryAgentBench Contriever baseline."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata


MODES = ("chunk-recency", "fact-relevance", "fact-recency", "conflict-recency")
MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
SERIAL = re.compile(r"(?<!\S)(\d+)\.\s+")
RAW_FACT = re.compile(r"^\s*(\d+)\.\s+", re.MULTILINE)

# Each row pairs a fact template with its corresponding SH question template.
# Named groups keep value text out of the conflict key.
TEMPLATES = (
    ("capital", r"the capital of (?P<entity>.+?) is (?P<value>.+)", r"what is the capital of (?P<entity>.+)"),
    ("continent", r"(?P<entity>.+?) is located in the continent of (?P<value>.+)", r"which continent is (?P<entity>.+?) located in"),
    ("sport", r"(?P<entity>.+?) is associated with the sport of (?P<value>.+)", r"which sport is (?P<entity>.+?) associated with"),
    ("position", r"(?P<entity>.+?) plays the position of (?P<value>.+)", r"what position does (?P<entity>.+?) play"),
    ("religion", r"(?P<entity>.+?) is affiliated with the religion of (?P<value>.+)", r"which religion is (?P<entity>.+?) affiliated with"),
    ("citizenship", r"(?P<entity>.+?) is a citizen of (?P<value>.+)", r"what is the country of citizenship of (?P<entity>.+)"),
    ("founder", r"(?P<entity>.+?) was founded by (?P<value>.+)", r"who founded (?P<entity>.+)"),
    ("developer", r"(?P<entity>.+?) was developed by (?P<value>.+)", r"who is the developer of (?P<entity>.+)"),
    ("author", r"the author of (?P<entity>.+?) is (?P<value>.+)", r"who is the author of (?P<entity>.+)"),
    ("spouse", r"(?P<entity>.+?) is married to (?P<value>.+)", r"who is (?P<entity>.+?) married to"),
    ("work_city", r"(?P<entity>.+?) worked in the city of (?P<value>.+)", r"which city did (?P<entity>.+?) work in"),
    ("birth_city", r"(?P<entity>.+?) was born in the city of (?P<value>.+)", r"which city was (?P<entity>.+?) born in"),
    ("death_city", r"(?P<entity>.+?) died in the city of (?P<value>.+)", r"which city did (?P<entity>.+?) die in"),
    ("language", r"(?P<entity>.+?) speaks the language of (?P<value>.+)", r"what language does (?P<entity>.+?) speak"),
    ("original_language", r"the original language of (?P<entity>.+?) is (?P<value>.+)", r"which language was (?P<entity>.+?) written in"),
    ("producer", r"the company that produced (?P<entity>.+?) is (?P<value>.+)", r"which company is (?P<entity>.+?) produced by"),
    ("headquarters", r"the headquarters of (?P<entity>.+?) is located in the city of (?P<value>.+)", r"which city is the headquarters? of (?P<entity>.+?) located in"),
    ("education", r"the univer(?:si|is)ty where (?P<entity>.+?) was educated is (?P<value>.+)", r"which university was (?P<entity>.+?) educated at"),
    ("broadcaster", r"the original broadcaster of (?P<entity>.+?) is (?P<value>.+)", r"who is the original broadcaster of (?P<entity>.+)"),
    ("ceo", r"the chief executive officer of (?P<entity>.+?) is (?P<value>.+)", r"who is the chief executive officer of (?P<entity>.+)"),
    ("head_of_state", r"the name of the current head of state in (?P<entity>.+?) is (?P<value>.+)", r"what is the name of the current head of state in (?P<entity>.+)"),
    ("head_of_government", r"the name of the current head of the (?P<entity>.+?) government is (?P<value>.+)", r"what is the name of the current head of the (?P<entity>.+?) government"),
    ("creator", r"(?P<entity>.+?) was created by (?P<value>.+)", r"who was (?P<entity>.+?) created by"),
    ("origin_country", r"(?P<entity>.+?) was created in the country of (?P<value>.+)", r"which country was (?P<entity>.+?) created in"),
    ("performer", r"(?P<entity>.+?) was performed by (?P<value>.+)", r"who performed (?P<entity>.+)"),
    ("music_genre", r"the type of music that (?P<entity>.+?) plays is (?P<value>.+)", r"what type of music does (?P<entity>.+?) play"),
    ("famous_for", r"(?P<entity>.+?) is famous for (?P<value>.+)", r"what is (?P<entity>.+?) famous for"),
    ("head_coach", r"the head coach of (?P<entity>.+?) is (?P<value>.+)", r"who is the head coach of (?P<entity>.+)"),
    ("occupation", r"(?P<entity>.+?) works (?:as (?:an? )?|in the field of )(?P<value>.+)", r"what kind of work does (?P<entity>.+?) do"),
)
TEMPLATES = tuple((relation, re.compile(fact, re.I), re.compile(question, re.I))
                  for relation, fact, question in TEMPLATES)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def question_text(query):
    query = query.rsplit("Now Answer the Question:", 1)[-1].strip()
    query = re.sub(r"^Based on the provided Knowledge Pool,\s*", "", query, flags=re.I)
    return re.sub(r"\s*Answer:\s*$", "", query, flags=re.I).strip()


def entity_key(entity):
    return normalize(entity).strip(" .?!").replace("’", "'")


def question_slot(question):
    for relation, _, pattern in TEMPLATES:
        if match := pattern.fullmatch(question.rstrip("? ")):
            return entity_key(match["entity"]), relation
    return None


@dataclass(frozen=True)
class Fact:
    serial: int
    text: str
    slot: tuple | None = None
    value: str | None = None


class FactCatalog:
    def __init__(self, context):
        marks = list(RAW_FACT.finditer(context))
        self.facts = {}
        self.signatures = {}
        for index, marker in enumerate(marks):
            end = marks[index + 1].start() if index + 1 < len(marks) else len(context)
            serial = int(marker[1])
            statement = " ".join(context[marker.end():end].split())
            if not statement or serial in self.facts:
                raise ValueError(f"Invalid fact at serial {serial}")
            slot = value = None
            for relation, pattern, _ in TEMPLATES:
                if match := pattern.fullmatch(statement.rstrip(".!? ")):
                    slot = entity_key(match["entity"]), relation
                    value = entity_key(match["value"])
                    break
            self.facts[serial] = Fact(serial, statement, slot, value)
            self.signatures[serial] = normalize(statement)
        if not self.facts:
            raise ValueError("No numbered facts found in the original benchmark context")
        self.max_serial = max(self.facts)

    @lru_cache(maxsize=4096)
    def in_chunk(self, chunk):
        normalized = normalize(chunk)
        facts = {}
        for marker in SERIAL.finditer(normalized):
            serial = int(marker[1])
            signature = self.signatures.get(serial)
            if signature and normalized.startswith(signature, marker.end()):
                facts[serial] = self.facts[serial]
        return tuple(facts.values())

    def recency(self, serial):
        return serial / max(1, self.max_serial)


class CrossEncoderScorer:
    """Score a batch of question–fact pairs on a 0–1 sigmoid scale."""

    def __init__(self, name=MODEL_NAME, device=None, batch_size=32):
        self.name = name
        self.device = device
        self.batch_size = batch_size

    @lru_cache(maxsize=128)
    def __call__(self, question, statements):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if not hasattr(self, "model"):
            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = AutoTokenizer.from_pretrained(self.name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.name)
            self.model.to(self.device).eval()
        scores = []
        with torch.inference_mode():
            for start in range(0, len(statements), self.batch_size):
                batch = list(statements[start:start + self.batch_size])
                inputs = self.tokenizer([question] * len(batch), batch, padding=True,
                                        truncation=True, max_length=256, return_tensors="pt")
                logits = self.model(**inputs.to(self.device)).logits
                if logits.shape != (len(batch), 1):
                    raise ValueError("The reranker must return one relevance logit per fact")
                scores.extend(logits[:, 0].sigmoid().cpu().tolist())
        return tuple(scores)


class RecencyRanker:
    def __init__(self, catalog, scorer=None):
        self.catalog = catalog
        self.scorer = scorer if scorer is not None else CrossEncoderScorer()

    def rank(self, query, candidates, *, mode="conflict-recency", weight=0.10,
             min_relevance=0.50, top_k=10):
        """Return original chunk text and a trace. Candidates are (text, squared L2 distance)."""
        if mode not in MODES or not math.isfinite(weight) or weight < 0:
            raise ValueError("Choose a supported mode and a finite nonnegative weight")
        if not 0 <= min_relevance <= 1 or top_k < 1:
            raise ValueError("Relevance threshold must be in [0, 1] and top_k positive")
        question = question_text(query)
        target = question_slot(question)
        chunks = []
        seen = set()
        for rank, (chunk, distance) in enumerate(candidates, 1):
            if chunk in seen:
                continue
            seen.add(chunk)
            chunks.append((rank, chunk, float(distance), self.catalog.in_chunk(chunk)))

        facts = {fact.serial: fact for _, _, _, members in chunks for fact in members}
        matching = [fact for fact in facts.values() if target and fact.slot == target]
        has_conflict = len({fact.value for fact in matching}) > 1
        relevance = {}
        if mode != "chunk-recency" and facts:
            ids = sorted(facts)
            scores = self.scorer(question, tuple(facts[serial].text for serial in ids))
            if len(scores) != len(ids) or any(not 0 <= score <= 1 for score in scores):
                raise ValueError("Expected one [0, 1] relevance score per fact")
            relevance = dict(zip(ids, scores))

        ranked = []
        for initial_rank, text, distance, members in chunks:
            # Contriever vectors are unit normalized, so squared L2 is in [0, 4].
            dense_relevance = 1 - distance / 4
            chunk_recency = max((self.catalog.recency(fact.serial) for fact in members), default=0.0)
            fact_rows = []
            for fact in members:
                row = asdict(fact)
                if mode != "chunk-recency":
                    score = relevance[fact.serial]
                    eligible = (mode == "fact-recency" or
                                (mode == "conflict-recency" and has_conflict and
                                 fact.slot == target and score >= min_relevance))
                    bonus = weight * self.catalog.recency(fact.serial) if eligible else 0.0
                    row.update(relevance=score, bonus=bonus, score=score + bonus)
                fact_rows.append(row)

            if mode == "chunk-recency":
                final_score = dense_relevance + weight * chunk_recency
            else:
                final_score = max((row["score"] for row in fact_rows), default=None)
            ranked.append((text, {
                "chunk_id": hashlib.sha256(text.encode()).hexdigest()[:16],
                "initial_rank": initial_rank, "dense_relevance": dense_relevance,
                "chunk_recency": chunk_recency, "score": final_score, "facts": fact_rows,
            }))

        ranked.sort(key=lambda item: (item[1]["score"] is None, -(item[1]["score"] or 0)))
        for position, (_, row) in enumerate(ranked, 1):
            row["reranked_position"] = position
            row["sent_to_generator"] = position <= top_k
        return [text for text, _ in ranked[:top_k]], {
            "question": question, "mode": mode, "weight": weight if mode != "fact-relevance" else 0,
            "min_relevance": min_relevance, "question_slot": target, "conflict_detected": has_conflict,
            "matching_fact_ids": [fact.serial for fact in matching],
            "parsed_facts": len(facts), "recognized_facts": sum(f.slot is not None for f in facts.values()),
            "chunks": [row for _, row in ranked],
        }


def load_sh_sample(source):
    from datasets import load_dataset

    if not source.startswith("factconsolidation_sh_"):
        raise ValueError("This relation parser is designed for FactConsolidation-SH")
    dataset = load_dataset("ai-hyz/MemoryAgentBench", split="Conflict_Resolution")
    matching = [row for row in dataset if row["metadata"]["source"] == source]
    if len(matching) != 1:
        raise ValueError(f"Expected one benchmark context for {source}, found {len(matching)}")
    return matching[0]


def retrieve_ranked(retriever, ranker, query, *, candidate_k, top_k, **ranking_options):
    found = retriever.vectorstore.similarity_search_with_score(query, k=max(candidate_k, top_k))
    candidates = [(document.page_content, distance) for document, distance in found]
    result, trace = ranker.rank(query, candidates, top_k=top_k, **ranking_options)
    trace.update(requested_candidate_k=candidate_k, returned_candidates=len(candidates), top_k=top_k)
    return result, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--agent-config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="New output directory")
    parser.add_argument("--mode", choices=MODES, default="conflict-recency")
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--lambda-weight", type=float, default=0.10)
    parser.add_argument("--min-relevance", type=float, default=0.50)
    parser.add_argument("--max-queries", type=int, default=0, help="Zero runs all questions")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    args = parser.parse_args()
    if (args.candidate_k < 1 or args.max_queries < 0 or not 0 <= args.min_relevance <= 1 or
            not math.isfinite(args.lambda_weight) or args.lambda_weight < 0):
        parser.error("Invalid candidate count, relevance threshold, query limit or recency weight")

    import yaml

    repo = args.repo.resolve()
    run_dir = args.run_dir.resolve()
    agent_path = args.agent_config.resolve()
    dataset_path = args.dataset_config.resolve()
    if not (repo / "main.py").is_file():
        parser.error("--repo must point to the MemoryAgentBench checkout")
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    agent_config = yaml.safe_load(agent_path.read_text())
    dataset_config = yaml.safe_load(dataset_path.read_text())
    if "rag_contriever" not in agent_config["agent_name"].casefold():
        parser.error("Use the Contriever baseline agent configuration")
    if "recency_instruction" in (repo / "methods/embedding_retriever.py").read_text():
        parser.error("Use the baseline checkout without the query-concatenation edit")

    import main as benchmark
    from methods.embedding_retriever import TextRetriever

    sample = load_sh_sample(dataset_config["sub_dataset"])
    ranker = RecencyRanker(FactCatalog(sample["context"]), CrossEncoderScorer(device=args.device))
    ids_by_question = defaultdict(list)
    for question, qa_id in zip(sample["questions"], sample["metadata"]["qa_pair_ids"], strict=True):
        ids_by_question[normalize(question_text(question))].append(qa_id)

    run_dir.mkdir(parents=True, exist_ok=False)
    agent_config["output_dir"] = str(run_dir)
    options = dict(mode=args.mode, weight=args.lambda_weight, min_relevance=args.min_relevance)
    (run_dir / "ranking_settings.json").write_text(json.dumps({
        **options, "candidate_k": args.candidate_k, "max_queries": args.max_queries,
        "scorer": MODEL_NAME if args.mode != "chunk-recency" else None,
        "agent_config": str(agent_path), "dataset_config": str(dataset_path),
    }, indent=2))

    def research_retrieve(self, query, top_k=3):
        result, trace = retrieve_ranked(self, ranker, query, candidate_k=args.candidate_k,
                                        top_k=top_k, **options)
        trace["qa_pair_ids"] = ids_by_question[normalize(trace["question"])]
        with (run_dir / "retrieval_trace.jsonl").open("a") as log:
            print(json.dumps(trace, ensure_ascii=False), file=log)
        return result

    original_retrieve = TextRetriever.retrieve
    original_argv = sys.argv
    try:
        TextRetriever.retrieve = research_retrieve
        with TemporaryDirectory() as temporary_dir:
            config = Path(temporary_dir) / "research_agent.yaml"
            config.write_text(yaml.safe_dump(agent_config))
            sys.argv = [str(repo / "main.py"), "--agent_config", str(config),
                        "--dataset_config", str(dataset_path), "--chunk_size_ablation", "512"]
            if args.max_queries:
                sys.argv.extend(["--max_test_queries_ablation", str(args.max_queries)])
            print(f"Ranking mode: {args.mode}; results and traces: {run_dir}", flush=True)
            benchmark.main()
    finally:
        TextRetriever.retrieve = original_retrieve
        sys.argv = original_argv


if __name__ == "__main__":
    main()
