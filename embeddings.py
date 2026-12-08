"""Embeddings through Ollama (no PyTorch needed, so no Windows DLL problems).
One-time setup:  ollama pull nomic-embed-text"""
from langchain_ollama import OllamaEmbeddings

EMBED_MODEL = "nomic-embed-text"


def get_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL)
