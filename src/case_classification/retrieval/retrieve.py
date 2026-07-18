from case_classification.embeddings import qdrant_embedding
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient

from case_classification.config import QDRANT_DB_DIR
from case_classification.retrieval.reranking import rerank

# Number of documents to retrieve before reranking
RETRIEVE_K = 20


def get_retriever(k: int = RETRIEVE_K):
    # Embeddings loaded lazily on first call (cached in embeddings module)
    dense_embeddings, sparse_embeddings = qdrant_embedding()

    QDRANT_DB_DIR.mkdir(parents=True, exist_ok=True)
    # client = QdrantClient(path=QDRANT_DB_DIR)
    # client = QdrantClient(url="http://localhost:6333")
    client = QdrantClient(url="http://127.0.0.1:6333")

    vector_store = QdrantVectorStore(
        client=client,
        collection_name="case_classification",
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": k})

    return retriever


def retrieve_and_rerank(query: str, top_k: int = 5):
    """Retrieve documents using hybrid search, then rerank with a cross-encoder.

    Flow:
        1. Hybrid retrieval (dense + sparse/BM25) → fetch top-{RETRIEVE_K} candidates
        2. Cross-encoder reranking → return top-{top_k} by relevance score

    Args:
        query: The user query.
        top_k: Final number of documents to return after reranking.

    Returns:
        List of reranked LangChain Document objects.
    """
    retriever = get_retriever(k=RETRIEVE_K)
    docs = retriever.invoke(query)

    # Rerank and return top-k documents
    ranked_docs = rerank(query, docs, top_k=top_k)
    return [doc for doc, _ in ranked_docs]
