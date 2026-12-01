
from search import HybridSearch

def test_rrf():
    search = HybridSearch.__new__(HybridSearch)

    results = [
        [(0, 0.9), (1, 0.8)],
        [(1, 0.9), (2, 0.7)]
    ]

    ranked = search.reciprocal_rank_fusion(results)

    assert ranked[0][0] == 1
    assert len(ranked) == 3
