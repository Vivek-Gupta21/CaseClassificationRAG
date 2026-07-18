# import hashlib
import uuid

# import qdrant_client
# import langchain_qdrant
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, SparseVectorParams, VectorParams
from case_classification.config import QDRANT_DB_DIR


def create_vector_store(chunked_documents, dense_embeddings, sparse_embeddings):
    try:
        QDRANT_DB_DIR.mkdir(parents=True, exist_ok=True)

        # client = QdrantClient(
        #     path=QDRANT_DB_DIR  # Local persistent storage
        #     # url="http://localhost:6333"   # Use this for Docker/server
        # )

        client = QdrantClient(url="http://127.0.0.1:6333")

        if not client.collection_exists("case_classification"):
            client.create_collection(
                collection_name="case_classification",
                vectors_config=VectorParams(
                    size=768,  # Change according to your embedding model
                    distance=Distance.COSINE,
                ),
                sparse_vectors_config={"langchain-sparse": SparseVectorParams()},
            )

        vector_store = QdrantVectorStore(
            client=client,
            collection_name="case_classification",
            embedding=dense_embeddings,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
        )

        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_DNS, doc.page_content))
            for doc in chunked_documents
        ]

        count = client.count(collection_name="case_classification").count
        print(f"Documents before adding to vector store: {count}")

        vector_store.add_documents(
            documents=chunked_documents,
            ids=ids,
        )

        count = client.count(collection_name="case_classification").count
        print(f"Documents after adding to vector store: {count}")
        client.close()

    except Exception as e:
        print(f"Error creating Qdrant vector store: {e}")
        client.close()


def ingest_documents():
    pass
