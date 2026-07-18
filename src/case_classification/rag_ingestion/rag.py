import os

from case_classification.rag_ingestion.chunking import chunk_documents
from case_classification.rag_ingestion.document_processor import (
    convert_to_documents,
)
from case_classification.embeddings import qdrant_embedding
from case_classification.rag_ingestion.vector_db import create_vector_store


def build_rag_pipeline():
    # Embeddings loaded lazily on first call (cached in embeddings module)
    dense_embeddings, sparse_embeddings = qdrant_embedding()

    documents = convert_to_documents(os.path.join("data", "retrieval_index.csv"))
    chunks = chunk_documents(documents, chunk_size=512, chunk_overlap=150)
    vector_db = create_vector_store(chunks, dense_embeddings, sparse_embeddings)

    return vector_db


vectordb = build_rag_pipeline()
