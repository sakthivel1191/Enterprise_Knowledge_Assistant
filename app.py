
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from search import HybridSearch
from reranker import Reranker
from config import API_KEY, TOP_K

app = FastAPI(title="Enterprise Knowledge Assistant")

class AskRequest(BaseModel):
    question: str

def get_answer(question, documents):
    if not documents:
        return "No relevant information found."

    answer = " ".join(
        document["text"][:300]
        for document in documents[:2]
    )

    source = documents[0]["file"]
    page = documents[0]["page"]

    answer += f" [{source}, p.{page}]"

    return answer

def validate_citation(answer, documents):
    if not documents:
        return False

    for document in documents:
        filename = document["file"]

        if filename in answer:
            return True

    return False

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/ask")
def ask(
    request: AskRequest,
    x_api_key: str = Header(default=None)
):
    if x_api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    try:
        search_engine = HybridSearch()
        reranker = Reranker()

        results = search_engine.search(request.question)

        if not results:
            return {
                "answer": "No relevant information found.",
                "sources": [],
                "confidence": 0.0
            }

        final_results = reranker.rerank(
            request.question,
            results
        )

        answer = get_answer(
            request.question,
            final_results
        )

        valid = validate_citation(
            answer,
            final_results
        )

        if not valid:
            answer = "No verified source found."
            final_results = []

        sources = []

        for document in final_results:
            sources.append({
                "file": document["file"],
                "page": document["page"],
                "snippet": document["text"][:200]
            })

        confidence = 0.86 if valid else 0.0

        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Knowledge assistant failed to process the request."
        )
