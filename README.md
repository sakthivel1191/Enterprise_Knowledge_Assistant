
# Enterprise Knowledge Assistant

## Project Overview

This project is an Enterprise Knowledge Assistant
built using Retrieval-Augmented Generation (RAG).

It searches company documents and provides answers
with source citations.

## Features

- PDF, Word and CSV document ingestion
- Automatic text chunking
- Stable document IDs
- File hash checking
- Incremental indexing
- Vector search
- BM25 keyword search
- Reciprocal Rank Fusion
- Cross-encoder reranking
- Inline citations
- FastAPI application
- API key authentication
- RAGAS evaluation

## Architecture

Documents
    |
Document Ingestion
    |
Text Extraction
    |
Chunking
    |
Embedding Generation
    |
Vector Search + BM25
    |
RRF
    |
Cross Encoder Reranker
    |
Answer Generation
    |
Citation Validation
    |
Final Answer

## Installation

pip install -r requirements.txt

## Generate Documents

python generate_data.py

## Run Ingestion

python ingest.py

## Run API

uvicorn app:app --reload

## API Documentation

http://127.0.0.1:8000/docs

## Run Tests

pytest -v

## Evaluation

Run the RAGAS evaluation script.

Record actual faithfulness, answer relevancy,
context precision and context recall scores.

## Limitations

- Sample documents contain synthetic information.
- Extractive answer generation is used initially.
- Scanned PDFs require OCR.
- Evaluation requires an evaluator LLM.
- Search quality depends on document quality.
