from langchain_community.document_loaders import CSVLoader


# Convert data to LangChain Documents
def convert_to_documents(case_data_path):
    loader = CSVLoader(
        file_path=case_data_path,
        metadata_columns=["category", "id"],
    )
    # Load rows as LangChain Documents
    documents = loader.load()
    # Look at the first processed row
    print(documents[0])
    return documents
