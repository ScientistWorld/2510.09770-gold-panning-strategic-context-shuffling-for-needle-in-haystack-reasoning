"""Synthetic MDQA/needle task and citation observations.

The simulator follows the paper's observation model:
P(cite document i at position j | relevant) = TPR_j and
P(cite document i at position j | irrelevant) = FPR_j.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data.position_profiles import PositionProfile


@dataclass(frozen=True)
class NeedleInstance:
    query_id: int
    n_documents: int
    relevant_ids: tuple[int, ...]
    k: int


def make_instances(n_instances: int, n_documents: int, k: int, seed: int) -> list[NeedleInstance]:
    rng = np.random.default_rng(seed)
    instances: list[NeedleInstance] = []
    for query_id in range(n_instances):
        relevant = tuple(sorted(rng.choice(n_documents, size=k, replace=False).astype(int).tolist()))
        instances.append(NeedleInstance(query_id=query_id, n_documents=n_documents, relevant_ids=relevant, k=k))
    return instances


def sample_citations(
    relevant_ids: tuple[int, ...],
    doc_to_pos: np.ndarray,
    profile: PositionProfile,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample binary citation indicators for all documents."""

    relevant = np.zeros(len(doc_to_pos), dtype=bool)
    relevant[list(relevant_ids)] = True
    probs = np.where(relevant, profile.tpr[doc_to_pos], profile.fpr[doc_to_pos])
    return rng.random(len(doc_to_pos)) < probs
