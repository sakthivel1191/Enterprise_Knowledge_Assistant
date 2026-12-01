
import json
import numpy as np

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from config import USE_BM25, TOP_K, CANDIDATE_K

class HybridSearch:

    def __init__(self):
        with open("index/documents.json", "r") as file:
            self.documents = json.load(file)

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.texts = [
            item["text"] for item in self.documents
        ]

        self.embeddings = self.model.encode(
            self.texts,
            normalize_embeddings=True
        )

        self.bm25 = BM25Okapi([
            text.lower().split() for text in self.texts
        ])

    def vector_search(self, query):
        query_vector = self.model.encode(
            query,
            normalize_embeddings=True
        )

        scores = np.dot(self.embeddings, query_vector)

        indices = np.argsort(scores)[::-1][:CANDIDATE_K]

        return [
            (int(index), float(scores[index]))
            for index in indices
        ]

    def keyword_search(self, query):
        scores = self.bm25.get_scores(query.lower().split())

        indices = np.argsort(scores)[::-1][:CANDIDATE_K]

        return [
            (int(index), float(scores[index]))
            for index in indices
        ]

    def reciprocal_rank_fusion(self, result_lists, k=60):
        scores = {}

        for results in result_lists:
            for rank, (index, score) in enumerate(results, 1):
                scores[index] = scores.get(index, 0) + 1 / (
                    k + rank
                )

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return ranked

    def search(self, query):
        vector_results = self.vector_search(query)

        if USE_BM25:
            keyword_results = self.keyword_search(query)

            results = self.reciprocal_rank_fusion([
                vector_results,
                keyword_results
            ])
        else:
            results = [
                (index, score)
                for index, score in vector_results
            ]

        return [
            self.documents[index]
            for index, score in results[:CANDIDATE_K]
        ]
