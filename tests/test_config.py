
import config

def test_config():
    assert isinstance(config.USE_BM25, bool)
    assert isinstance(config.USE_RERANKER, bool)
    assert isinstance(config.TOP_K, int)
    assert config.TOP_K > 0

def test_top_k():
    assert config.TOP_K == 5
