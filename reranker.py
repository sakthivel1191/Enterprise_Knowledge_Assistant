
from sentence_transformers import CrossEncoder

from config import USE_RERANKER, TOP_K

class Reranker:

    def __init__(self):
        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def rerank(self, query, documents):
        if not USE_RERANKER:
            return documents[:TOP_K]

        pairs = [
            (query, document["text"])
            for document in documents
        ]

        scores = self.model.predict(pairs)

        ranked = sorted(
            zip(documents, scores),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            document
            for document, score in ranked[:TOP_K]
        ]
