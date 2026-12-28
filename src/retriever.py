"""
src/retriever.py -- load the drug labels, chunk them, embed them, store them.

    from src.retriever import load_store
    docs = load_store().similarity_search("metformin starting dose", k=5)
"""

import hashlib
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config

DB_ROOT = Path("chroma_store")


# 1. LOAD ---- one Document per label section
def load_labels() -> list[Document]:
    docs = []
    for path in sorted(Path(config.LABELS_DIR).glob("*.json")):
        label = json.loads(path.read_text(encoding="utf-8"))
        for section, text in label["sections"].items():
            docs.append(
                Document(
                    page_content=text,
                    metadata={"drug": label["drug"], "section": section, "set_id": label["set_id"]},
                )
            )
    if not docs:
        raise FileNotFoundError(
            f"No labels in {config.LABELS_DIR}/. Run: uv run python -m scripts.fetch_labels"
        )
    return docs


# 2. CHUNK ---- every chunk starts with its drug and section
# Labels repeat each other ("Hypersensitivity to any component"), so a bare chunk
# often does not say which drug it is about. Without this header the retriever can
# return the right sentence from the wrong drug, and the generator cannot tell.
def build_chunks() -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(load_labels())
    for chunk in chunks:
        header = f"[{chunk.metadata['drug'].capitalize()} | {chunk.metadata['section']}]"
        chunk.page_content = f"{header}\n{chunk.page_content}"
    return chunks


# 3. BUILD ---- embed once and keep it on disk
# The folder name is a fingerprint of the chunks and the embedding model. Change
# either one and you get a new store, never a stale one.
def store_dir(chunks: list[Document]) -> Path:
    digest = hashlib.sha256(config.EMBEDDING_MODEL.encode())
    for chunk in chunks:
        digest.update(chunk.page_content.encode())
    return DB_ROOT / digest.hexdigest()[:12]


def load_store() -> Chroma:
    embeddings = OpenAIEmbeddings(model=config.EMBEDDING_MODEL)
    chunks = build_chunks()
    path = store_dir(chunks)
    done = path / "COMPLETE"               # written last, so a failed build is not reused

    if done.exists():
        return Chroma(persist_directory=str(path), embedding_function=embeddings)

    store = Chroma(persist_directory=str(path), embedding_function=embeddings)
    store.reset_collection()
    print(f"Embedding {len(chunks)} chunks into {path} (one time)...")
    store.add_documents(chunks, ids=[f"chunk-{i:04d}" for i in range(len(chunks))])
    done.touch()
    return store


# 4. TRY IT ---- python -m src.retriever
if __name__ == "__main__":
    for r in load_store().similarity_search("What is the starting dose of metformin for adults?", k=5):
        print(r.page_content[:200].replace("\n", " "), "...\n")
