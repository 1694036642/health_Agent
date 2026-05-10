"""
Embedding model factory.

Supports multiple embedding models for different retrieval strategies:
- bge-small-zh-v1.5: Lightweight, good for Chinese (default)
- bge-large-zh-v1.5: Higher accuracy, slower
- m3e-base: Good Chinese embedding
- text2vec-base-chinese: Chinese-optimized

Model download timeouts and mirrors are configured via env vars:
- HF_ENDPOINT: HuggingFace mirror (e.g. https://hf-mirror.com)
- HF_HUB_DOWNLOAD_TIMEOUT: Download timeout in seconds (default: 120)
"""

import logging
import os
from typing import Protocol

logger = logging.getLogger(__name__)

# Set timeout for HuggingFace downloads
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

# If HF_ENDPOINT is set in .env, use it
_hf_endpoint = os.getenv("HF_ENDPOINT")
if _hf_endpoint:
    os.environ["HF_ENDPOINT"] = _hf_endpoint
    logger.info("Using HuggingFace endpoint: %s", _hf_endpoint)

EMBEDDING_MODELS = {
    "bge-small-zh": {
        "model": "BAAI/bge-small-zh-v1.5",
        "dim": 512,
        "description": "Lightweight Chinese embedding",
    },
    "bge-large-zh": {
        "model": "BAAI/bge-large-zh-v1.5",
        "dim": 1024,
        "description": "High-accuracy Chinese embedding",
    },
    "m3e-base": {
        "model": "moka-ai/m3e-base",
        "dim": 768,
        "description": "General Chinese embedding (test.py proven)",
    },
    "text2vec-base": {
        "model": "shibing624/text2vec-base-chinese",
        "dim": 768,
        "description": "Chinese-optimized embedding",
    },
}


class EmbeddingFunction(Protocol):
    def embed_query(self, text: str) -> list[float]: ...
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


def _is_model_cached(model_name: str) -> bool:
    """Check if a HuggingFace model is already downloaded in cache.

    Returns True if the model is cached locally, False otherwise.
    """
    import os

    cache_dir = os.environ.get(
        "HF_HOME",
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
    )
    # huggingface_hub uses a subfolder "hub" inside HF_HOME
    hub_dir = os.path.join(cache_dir, "hub")
    if not os.path.isdir(hub_dir):
        return False

    # Model repo folders look like "models--org--name"
    model_dir_name = "models--" + model_name.replace("/", "--")
    model_cache = os.path.join(hub_dir, model_dir_name)
    return os.path.isdir(model_cache)


def create_embeddings(
    model_key: str = "m3e-base",
    **kwargs,
):
    """Create embedding model instance.

    Args:
        model_key: Key from EMBEDDING_MODELS or a full HuggingFace model name.
        **kwargs: Additional args passed to HuggingFaceEmbeddings.

    Returns:
        HuggingFaceEmbeddings instance.

    Raises:
        RuntimeError: If the model cannot be loaded (not cached and download fails).
    """
    # Patch: if langchain_huggingface is available, use it (avoids deprecation + memory issues)
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings

    if model_key in EMBEDDING_MODELS:
        model_name = EMBEDDING_MODELS[model_key]["model"]
    else:
        model_name = model_key

    # If model is not cached, load in a thread with timeout to avoid hanging
    if not _is_model_cached(model_name):
        logger.info(
            "Embedding model '%s' not cached — will attempt download "
            "(set HF_ENDPOINT=https://hf-mirror.com if in China).",
            model_name,
        )

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor() as executor:
        future = executor.submit(
            HuggingFaceEmbeddings,
            model_name=model_name,
            model_kwargs={"device": kwargs.get("device", "cpu")},
            encode_kwargs={"normalize_embeddings": kwargs.get("normalize", True)},
        )
        try:
            return future.result(timeout=300)  # 5-minute total timeout
        except concurrent.futures.TimeoutError:
            raise RuntimeError(
                f"Timeout loading embedding model '{model_name}' after 5 minutes. "
                "Network issue or model too large. "
                "Set HF_ENDPOINT=https://hf-mirror.com if you're in China, "
                "or download the model manually."
            )


class EmbeddingPool:
    """Cache multiple embedding models by key."""

    def __init__(self):
        self._instances: dict[str, EmbeddingFunction] = {}

    def get(self, model_key: str = "m3e-base", **kwargs) -> EmbeddingFunction:
        if model_key not in self._instances:
            self._instances[model_key] = create_embeddings(model_key, **kwargs)
        return self._instances[model_key]


# Singleton
embedding_pool = EmbeddingPool()
