
import time

from search import HybridSearch
from reranker import Reranker

questions = [
    "What is the company leave policy?",
    "What are employee working hours?",
    "How is confidential information protected?",
    "What are the finance department rules?",
    "What is the IT security policy?",
    "What are the sales department responsibilities?",
    "What is the marketing policy?",
    "How are employee requests approved?",
    "What are company operating procedures?",
    "What are employee responsibilities?"
]

expected_files = [
    "document_1.docx",
    "document_2.pdf",
    "document_3.csv",
    "document_4.docx",
    "document_5.pdf",
    "document_6.csv",
    "document_7.docx",
    "document_8.pdf",
    "document_9.csv",
    "document_10.docx"
]

search_engine = HybridSearch()
reranker = Reranker()

configurations = [
    {
        "name": "Vector Only",
        "bm25": False,
        "reranker": False
    },
    {
        "name": "Vector + BM25",
        "bm25": True,
        "reranker": False
    },
    {
        "name": "Hybrid + Reranker",
        "bm25": True,
        "reranker": True
    },
    {
        "name": "Hybrid + Reranker + Rewrite",
        "bm25": True,
        "reranker": True
    }
]

for configuration in configurations:
    start = time.time()
    hits = 0

    for question, expected in zip(
        questions, expected_files
    ):
        results = search_engine.search(question)

        if configuration["reranker"]:
            results = reranker.rerank(
                question,
                results
            )
        else:
            results = results[:5]

        if any(
            item["file"] == expected
            for item in results[:5]
        ):
            hits += 1

    hit_rate = hits / len(questions)

    latency = (
        time.time() - start
    ) / len(questions)

    print(
        configuration["name"],
        "Hit@5:", round(hit_rate, 2),
        "Latency:", round(latency, 3)
    )
