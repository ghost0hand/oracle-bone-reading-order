"""Metric unit tests on hand-computed examples."""
from __future__ import annotations

import pytest

from src.utils import metrics as M


def test_edges_to_chains_builds_forest():
    edges = {(0, 1), (1, 2), (3, 4)}
    assert M.edges_to_chains(edges, 5) == [[0, 1, 2], [3, 4]]


def test_perfect_forest_scores_one():
    gt = {(0, 1), (1, 2), (3, 4)}
    coverage, prefix, stats = M.chain_coverage_and_prefix(gt, gt, 5)
    assert coverage == 1.0
    assert prefix == 1.0
    assert stats == {"gt_count": 2, "pred_count": 2, "correct_count": 2}
    assert M.link_f1(gt, gt) == pytest.approx(1.0, abs=1e-5)
    assert M.ade_stats(gt, gt, 5) == (0.0, 5)


def test_swapped_order_loses_links_but_keeps_coverage():
    gt = {(0, 1), (1, 2)}
    pred = {(0, 2), (2, 1)}  # same nodes, wrong order
    coverage, prefix, stats = M.chain_coverage_and_prefix(gt, pred, 3)
    assert stats["gt_count"] == 1
    assert stats["correct_count"] == 0
    assert coverage == 1.0  # all nodes covered, order ignored by the block-cover fallback
    assert abs(prefix - 1 / 3) < 1e-9  # only the first node is on the correct prefix
    assert M.link_f1(pred, gt) == 0.0


def test_chain_precision_recall_are_pooled():
    p, r, f1 = M.sentence_prf(3, 4, 2)
    assert p == pytest.approx(0.75, abs=1e-5)
    assert r == pytest.approx(1.5, abs=1e-5)
    assert f1 == pytest.approx(1.0, abs=1e-5)


def test_valid_forest_check():
    ok, reason = M.check_chain_validity({(0, 1), (1, 2), (3, 4)}, {0, 3}, 5)
    assert ok and reason == "valid"

    ok, reason = M.check_chain_validity({(0, 1), (1, 0)}, {0}, 2)
    assert not ok and reason == "no_head"
