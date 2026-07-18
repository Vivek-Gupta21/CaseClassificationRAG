# Reranking retrieved documents using a cross-encoder model
from sentence_transformers import CrossEncoder

# Module-level singleton — loaded once on first use
_reranker: CrossEncoder | None = None


def get_reranker(model_name: str = "BAAI/bge-reranker-base") -> CrossEncoder:
    """Return a cached cross-encoder reranker (loaded once on first call).

    Cross-encoders (also called attention-encoders) score the relevance of
    a query-document pair more accurately than bi-encoders (embeddings) because
    they model interactions between every token in the query and document.

    Args:
        model_name: HuggingFace model ID. Defaults to BGE reranker which is
                    fast and effective for English.

    Returns:
        CrossEncoder model instance (cached after first load).
    """
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(model_name)
    return _reranker


def rerank(query: str, documents: list, top_k: int = 5):
    """Rerank a list of retrieved documents by relevance to the query.

    Args:
        query: The user query.
        documents: List of LangChain Document objects (or strings) to rerank.
        top_k: Number of top documents to return after reranking.

    Returns:
        List of (document, score) tuples sorted by descending relevance score.
    """
    reranker = get_reranker()

    # Extract text from LangChain Document objects if needed
    doc_texts = [
        doc.page_content if hasattr(doc, "page_content") else doc for doc in documents
    ]

    # Score all (query, document) pairs
    pairs = [(query, text) for text in doc_texts]
    scores = reranker.predict(pairs)

    # Pair documents with scores and sort by score descending
    ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)

    return ranked[:top_k]
