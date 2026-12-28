"""
src/embeddings.py -- turn text into vectors, locally or with OpenAI.

The default runs on your own machine: no key and no cost. The model (~130 MB) is
downloaded from Hugging Face on first use.
"""

from langchain_core.embeddings import Embeddings

from src import config

# bge models are trained with this instruction in front of the QUESTION only
BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.query_prompt = BGE_QUERY_PROMPT if "bge-" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([self.query_prompt + text], normalize_embeddings=True)[0].tolist()


def get_embeddings() -> Embeddings:
    if config.EMBEDDING_PROVIDER == "local":
        return LocalEmbeddings(config.EMBEDDING_MODEL)
    if config.EMBEDDING_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=config.EMBEDDING_MODEL)
    raise ValueError(f"EMBEDDING_PROVIDER must be 'local' or 'openai', got {config.EMBEDDING_PROVIDER!r}")
