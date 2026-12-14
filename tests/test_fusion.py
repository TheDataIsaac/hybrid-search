"""Tests for reciprocal rank fusion, which merges the keyword and meaning rankings."""

import pytest

from hybrid_search.retrieval.fusion import reciprocal_rank_fusion


def test_score_is_one_over_constant_plus_place_added_across_lists():
    merged = dict(reciprocal_rank_fusion([[7, 8], [8]]))
    assert merged[7] == pytest.approx(1 / 61)
    assert merged[8] == pytest.approx(1 / 62 + 1 / 61)


def test_an_item_both_lists_like_beats_the_top_of_one_list():
    keyword = [1, 2, 3]
    meaning = [4, 2, 5]
    merged = [item for item, _score in reciprocal_rank_fusion([keyword, meaning])]
    assert merged[0] == 2  # second in both lists beats first in only one


def test_results_are_sorted_best_first():
    scores = [score for _item, score in reciprocal_rank_fusion([[1, 2, 3], [3, 1]])]
    assert scores == sorted(scores, reverse=True)


def test_one_empty_list_leaves_the_other_order_unchanged():
    # This is what happens when keyword search finds nothing: hybrid falls back to meaning search alone.
    merged = [item for item, _score in reciprocal_rank_fusion([[5, 3, 9], []])]
    assert merged == [5, 3, 9]


def test_no_lists_gives_no_results():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_the_constant_decides_how_much_first_place_is_worth():
    # Items 1 and 9 are each first in one list. Item 2 is fourth in both lists.
    lists = [[1, 7, 8, 2], [9, 5, 6, 2]]
    # With the usual constant of 60, places are close in value, so agreement wins: 2/64 beats 1/61.
    assert reciprocal_rank_fusion(lists)[0][0] == 2
    # With a constant of 1, first place is worth much more: 1/2 beats 2/5, so item 2 drops to third.
    merged = [item for item, _score in reciprocal_rank_fusion(lists, constant=1)]
    assert set(merged[:2]) == {1, 9}
    assert merged[2] == 2
