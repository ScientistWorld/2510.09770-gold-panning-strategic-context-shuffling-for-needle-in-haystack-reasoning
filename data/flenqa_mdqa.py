"""FLenQA-derived multi-document QA instances for real LLM evaluation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq


@dataclass(frozen=True)
class MDQAInstance:
    query_id: int
    dataset: str
    question: str
    documents: tuple[str, ...]
    relevant_id: int


def _stringify_fact(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(x) for x in value if x is not None)
    return str(value)


def load_flenqa_rows(path: Path, *, dataset: str = "PIR") -> list[dict]:
    table = pq.read_table(path)
    rows = table.to_pylist()
    selected = []
    for row in rows:
        if str(row.get("dataset")) != dataset:
            continue
        facts = row.get("facts") or []
        fact_text = _stringify_fact(facts).strip()
        question = str(row.get("assertion/question") or "").strip()
        if fact_text and question:
            selected.append(
                {
                    "global_sample_id": int(row.get("global_sample_id", len(selected))),
                    "dataset": str(row.get("dataset")),
                    "question": question,
                    "fact_text": fact_text,
                }
            )
    return selected


def make_mdqa_instances(
    rows: list[dict],
    *,
    n_instances: int,
    n_documents: int,
    seed: int,
    offset: int = 0,
) -> list[MDQAInstance]:
    """Create one-relevant-document MDQA instances from FLenQA rows."""

    if n_documents < 2:
        raise ValueError("n_documents must be at least 2")
    required = max(n_documents, n_instances) + offset
    if len(rows) < required:
        raise ValueError(f"need at least {required} rows, found {len(rows)}")

    rng = random.Random(seed)
    usable_gold = rows[offset : offset + n_instances]
    instances: list[MDQAInstance] = []
    for query_id, gold in enumerate(usable_gold):
        distractor_pool = [row for row in rows if row["global_sample_id"] != gold["global_sample_id"]]
        distractors = rng.sample(distractor_pool, n_documents - 1)
        relevant_id = rng.randrange(n_documents)
        docs = [_truncate_doc(row["fact_text"]) for row in distractors]
        docs.insert(relevant_id, _truncate_doc(gold["fact_text"]))
        instances.append(
            MDQAInstance(
                query_id=query_id,
                dataset=gold["dataset"],
                question=gold["question"],
                documents=tuple(docs),
                relevant_id=relevant_id,
            )
        )
    return instances


def _truncate_doc(text: str, max_chars: int = 800) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def labels_for_instances(instances: list[MDQAInstance]) -> dict[int, list[int]]:
    return {inst.query_id: [inst.relevant_id] for inst in instances}
