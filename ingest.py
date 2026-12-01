
import os
import json
import hashlib
import time
import pandas as pd

from pypdf import PdfReader
from docx import Document

DATA_FOLDER = "data"
INDEX_FOLDER = "index"

os.makedirs(INDEX_FOLDER, exist_ok=True)

INDEX_FILE = os.path.join(INDEX_FOLDER, "documents.json")

def get_hash(file_path):
    with open(file_path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()

def read_file(file_path):
    extension = file_path.split(".")[-1].lower()

    if extension == "pdf":
        reader = PdfReader(file_path)
        pages = []

        for page_number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            pages.append({
                "text": text,
                "page": page_number
            })

        return pages

    elif extension == "docx":
        doc = Document(file_path)
        text = "\n".join(
            paragraph.text for paragraph in doc.paragraphs
        )

        return [{"text": text, "page": None}]

    elif extension == "csv":
        df = pd.read_csv(file_path)
        rows = []

        for index, row in df.iterrows():
            text = " | ".join(
                f"{column}: {row[column]}"
                for column in df.columns
            )

            rows.append({
                "text": text,
                "page": index + 1
            })

        return rows

    return []

def split_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])

        if chunk:
            chunks.append(chunk)

    return chunks

def load_old_index():
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "r") as file:
            return json.load(file)

    return []

def ingest():
    start_time = time.time()

    old_data = load_old_index()

    old_hashes = {}

    for item in old_data:
        old_hashes[item["file"]] = item["file_hash"]

    new_data = []
    unchanged = 0
    reindexed = 0
    skipped = 0

    files = os.listdir(DATA_FOLDER)

    for filename in files:
        file_path = os.path.join(DATA_FOLDER, filename)

        if not os.path.isfile(file_path):
            continue

        file_hash = get_hash(file_path)

        if old_hashes.get(filename) == file_hash:
            unchanged += 1

            for item in old_data:
                if item["file"] == filename:
                    new_data.append(item)

            continue

        try:
            pages = read_file(file_path)

            if not pages:
                skipped += 1
                continue

            chunk_number = 0

            for page_data in pages:
                chunks = split_text(page_data["text"])

                for chunk in chunks:
                    chunk_id = hashlib.sha256(
                        f"{filename}_{file_hash}_{chunk_number}".encode()
                    ).hexdigest()

                    new_data.append({
                        "id": chunk_id,
                        "file": filename,
                        "file_hash": file_hash,
                        "page": page_data["page"],
                        "chunk": chunk_number,
                        "text": chunk
                    })

                    chunk_number += 1

            reindexed += 1

        except Exception as error:
            skipped += 1
            print(f"Skipped {filename}: {error}")

    with open(INDEX_FILE, "w") as file:
        json.dump(new_data, file, indent=4)

    elapsed = round(time.time() - start_time, 2)

    print("INGESTION SUMMARY")
    print("Files:", len(files))
    print("Chunks:", len(new_data))
    print("Unchanged:", unchanged)
    print("Re-indexed:", reindexed)
    print("Skipped:", skipped)
    print("Time:", elapsed, "seconds")

if __name__ == "__main__":
    ingest()
