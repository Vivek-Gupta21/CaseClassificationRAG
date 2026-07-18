from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents, chunk_size=512, chunk_overlap=100):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", ", ", " ", ""],
    )

    chunks = []
    for doc in documents:
        # create_documents returns Document objects, not plain strings
        split_docs = text_splitter.create_documents([doc.page_content], [doc.metadata])
        chunks.extend(split_docs)

    return chunks
