"""Reciprocal rank fusion: merge ranked lists using rank positions only."""

from collections.abc import Hashable
from typing import TypeVar

RRF_CONSTANT = 60
T = TypeVar("T", bound=Hashable)


def reciprocal_rank_fusion(rankings: list[list[T]], constant: int = RRF_CONSTANT) -> list[tuple[T, float]]:
    """Merge ranked lists (best first) into one list of (item, score), best first."""
    scores: dict[T, float] = {}
    for ranked_ids in rankings:
        for place, item in enumerate(ranked_ids, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (constant + place)
    return sorted(scores.items(), key=lambda pair: -pair[1])
