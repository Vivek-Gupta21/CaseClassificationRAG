from case_classification.retrieval import get_retriever


def test_get_retriever_is_importable():
    assert callable(get_retriever)
