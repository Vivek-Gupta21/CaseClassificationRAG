"""
Model utilities for AssessMate v2

This module provides utilities for configuring and accessing LLM models.
"""

import os
from typing import Optional

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

load_dotenv()


def get_chat_model(
    model_name: Optional[str] = None, provider: Optional[str] = None
) -> ChatGroq | ChatOllama:
    """
    Get a configured chat model instance.

    Args:
        model_name: Name of the model to use. Defaults to env var or 'llama3-70b-8192'.
        provider: Model provider ('groq' or 'ollama'). Defaults to env var or 'groq'.

    Returns:
        Configured chat model instance.
    """
    # Get configuration from environment variables
    selected_provider = provider or os.getenv("LLM_PROVIDER", "groq").lower()
    selected_model = model_name or os.getenv(
        "LLM_MODEL_NAME", "meta-llama/llama-4-scout-17b-16e-instruct"
    )

    if selected_provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable is required for Groq provider."
            )
        return ChatGroq(model=selected_model, temperature=0.7, api_key=api_key)
    elif selected_provider == "ollama":
        return ChatOllama(model=selected_model, temperature=0.7)
    else:
        raise ValueError(f"Unsupported LLM provider: {selected_provider}")
