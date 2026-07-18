import os
import shutil

import streamlit as st

from case_classification.llm import get_class_label
import uuid

# Page config
st.set_page_config(page_title="Case Classification RAG", layout="centered")

# Session state initialization
if "search_history" not in st.session_state:
    st.session_state.search_history = []
if "predicted_label" not in st.session_state:
    st.session_state.predicted_label = ""


def reset_vector_store():
    """Reset the Qdrant vector store by deleting the persistent database."""
    persist_dir = os.path.join(
        os.path.dirname(__file__), "src", "retrieval", "qdrant_db"
    )
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        st.success("Vector store reset successfully! Please re-ingest your data.")
        st.rerun()


def clear_search_history():
    """Clear the search history."""
    st.session_state.search_history = []
    st.success("Search history cleared!")
    st.rerun()


def main():

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())

    session_id = st.session_state.session_id

    st.title("🔍 Case Classification RAG")
    st.markdown(
        "Search your document corpus using hybrid retrieval (dense + sparse embeddings)."
    )

    # Query input
    query = st.text_area(
        "Enter your query:",
        key="query",
        placeholder="Type your search query...",
        height=200,
    )

    col1, col2 = st.columns([0.8, 0.2])
    with col1:
        search_clicked = st.button("🔎 Search", type="primary", disabled=not query)
    with col2:
        st.button("🗑️ Reset")

    # Handle search
    if search_clicked and query:
        try:
            with st.spinner("Searching documents and classifying the case..."):
                # docs = retrieve_documents(query)
                graph_state = get_class_label(query, session_id=session_id)
                docs = graph_state.get("retrieved_context", "")

                st.session_state.predicted_label = (
                    graph_state["prediction"].prediction_label or "No label predicted"
                )

            # Add to search history
            st.session_state.search_history.append(
                {"query": query, "results_count": len(docs)}
            )

            st.markdown("### 🏷️ Predicted Label")
            st.info(st.session_state.predicted_label)

            # Display results
            # st.subheader(f"Results for: '{query[:100]}'")
            if docs:
                st.success(f"Found {len(docs)} relevant documents.")
                for i, doc in enumerate(docs, 1):
                    with st.expander(f"📄 Document {i}"):
                        st.markdown("**Content:**")
                        st.text(doc.page_content[:200])
                        if doc.metadata:
                            st.markdown("**Metadata:**")
                            st.json(doc.metadata)
            else:
                st.warning("No relevant documents found.")

        except Exception as e:
            st.error(f"Error during search: {str(e)}")

    # Display search history
    if st.session_state.search_history:
        st.divider()
        st.subheader("📜 Search History")
        for i, item in enumerate(reversed(st.session_state.search_history)):
            cols = st.columns([0.7, 0.3])
            with cols[0]:
                st.text(f"❝ {item['query'][:200]} ❞")
            with cols[1]:
                st.caption(f"{item['results_count']} results")


if __name__ == "__main__":
    main()
