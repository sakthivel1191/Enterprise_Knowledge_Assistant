
from search import HybridSearch
from reranker import Reranker

search_engine = HybridSearch()
reranker = Reranker()

query = "What is the company leave policy?"

results = search_engine.search(query)

final_results = reranker.rerank(query, results)

for result in final_results:
    print("File:", result["file"])
    print("Page:", result["page"])
    print("Text:", result["text"])
    print("----------------")
