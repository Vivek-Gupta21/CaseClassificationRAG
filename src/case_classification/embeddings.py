# Embedding the text data using FastEmbeddings
import os

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse

os.environ["TQDM_DISABLE"] = "1"

# Module-level singleton caches — loaded once on first use
_fast_embed: FastEmbedEmbeddings | None = None
_sentence_embed: HuggingFaceEmbeddings | None = None
_dense_embed: HuggingFaceEmbeddings | None = None
_sparse_embed: FastEmbedSparse | None = None


def get_fast_embeddings():
    global _fast_embed
    if _fast_embed is None:
        _fast_embed = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return _fast_embed


def get_sentence_embedding():
    global _sentence_embed
    if _sentence_embed is None:
        _sentence_embed = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return _sentence_embed


def qdrant_embedding():
    global _dense_embed, _sparse_embed
    if _dense_embed is None or _sparse_embed is None:
        if _dense_embed is None:
            _dense_embed = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
        if _sparse_embed is None:
            _sparse_embed = FastEmbedSparse(model_name="Qdrant/bm25")
    return _dense_embed, _sparse_embed
