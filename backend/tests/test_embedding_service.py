import math
import pytest
from unittest.mock import MagicMock, patch
from app.services.embedding_service import (
    EmbeddingService,
    EmbeddingError,
    DEFAULT_MODEL_NAME,
    REQUIRED_DIMENSION,
    embedding_service,
)


def test_embedding_service_singleton_and_model_name():
    """Test that EmbeddingService acts as a singleton and uses the default model name."""
    service1 = EmbeddingService()
    service2 = EmbeddingService()
    assert service1 is service2
    assert service1._model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert DEFAULT_MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"
    assert REQUIRED_DIMENSION == 384
    assert isinstance(embedding_service, EmbeddingService)


def test_embedding_service_empty_input():
    """Test that providing an empty text list raises EmbeddingError."""
    service = EmbeddingService()
    with pytest.raises(EmbeddingError, match="No text inputs provided"):
        service.generate_embeddings([])


def test_embedding_service_whitespace_input():
    """Test that whitespace-only strings raise EmbeddingError."""
    service = EmbeddingService()
    with pytest.raises(EmbeddingError, match="All provided text chunks were empty or whitespace-only"):
        service.generate_embeddings(["   ", "\n\t", "  "])


def test_embedding_service_dimension():
    """Test retrieving model embedding dimension (must be 384)."""
    service = EmbeddingService()
    dim = service.get_embedding_dimension()
    assert dim == 384


def test_1_successful_embedding_mocked():
    """Test 1 — Successful embedding: Service calls local SentenceTransformer model and returns valid 384-d vectors."""
    service = EmbeddingService()
    mock_model = MagicMock()
    # Create fake 384-dimensional vector list for 2 texts
    fake_vectors = [[0.1] * 384, [0.2] * 384]
    mock_model.encode.return_value = fake_vectors

    original_model = service._model
    service._model = mock_model
    try:
        texts = ["Retrieval-Augmented Generation", "Artificial Intelligence"]
        embeddings, dim = service.generate_embeddings(texts)

        assert dim == 384
        assert len(embeddings) == 2
        assert len(embeddings[0]) == 384
        assert len(embeddings[1]) == 384
        assert isinstance(embeddings[0][0], float)

        # Verify L2 normalization
        norm0 = math.sqrt(sum(x * x for x in embeddings[0]))
        assert abs(norm0 - 1.0) < 1e-5

        mock_model.encode.assert_called_once_with(
            texts,
            convert_to_numpy=True
        )
    finally:
        service._model = original_model


def test_2_dimension_validation():
    """Test 2 — Dimension validation: Verify that a valid embedding contains exactly 384 values."""
    service = EmbeddingService()
    mock_model = MagicMock()
    fake_vector = [[0.05] * 384]
    mock_model.encode.return_value = fake_vector

    original_model = service._model
    service._model = mock_model
    try:
        embeddings, dim = service.generate_embeddings(["Test sentence for dimension check"])
        assert dim == 384
        assert len(embeddings) == 1
        assert len(embeddings[0]) == 384
    finally:
        service._model = original_model


def test_3_invalid_dimension_rejection():
    """Test 3 — Invalid dimension: Verify that an embedding with wrong dimension (e.g. 512) is rejected."""
    service = EmbeddingService()
    mock_model = MagicMock()
    # Return 512 dimensions instead of expected 384
    invalid_vector = [[0.1] * 512]
    mock_model.encode.return_value = invalid_vector

    original_model = service._model
    service._model = mock_model
    try:
        with pytest.raises(EmbeddingError, match="Invalid embedding dimension: expected 384, got 512"):
            service.generate_embeddings(["Sample text with bad dimension"])
    finally:
        service._model = original_model


def test_4_model_loading_failure():
    """Test 4 — Model loading failure: Verify model init failure raises clear EmbeddingError."""
    service = EmbeddingService()
    original_model = service._model
    service._model = None
    try:
        with patch("sentence_transformers.SentenceTransformer", side_effect=RuntimeError("Model file corrupted")):
            with pytest.raises(EmbeddingError, match="Failed to load local embedding model"):
                service.generate_embeddings(["Sample text during load failure"])
    finally:
        service._model = original_model


def test_5_embedding_generation_failure():
    """Test 5 — Embedding generation failure: Verify runtime encode failure raises EmbeddingError."""
    service = EmbeddingService()
    mock_model = MagicMock()
    mock_model.encode.side_effect = RuntimeError("Out of memory during inference")

    original_model = service._model
    service._model = mock_model
    try:
        with pytest.raises(EmbeddingError, match="Embedding generation error"):
            service.generate_embeddings(["Sample text during error"])
    finally:
        service._model = original_model


def test_embedding_filters_empty_strings_among_valid():
    """Test that empty or whitespace strings among valid texts are cleanly filtered out."""
    service = EmbeddingService()
    mock_model = MagicMock()
    mock_model.encode.return_value = [[0.1] * 384, [0.2] * 384]

    original_model = service._model
    service._model = mock_model
    try:
        texts = ["Valid text one", "", "   ", "Valid text two"]
        embeddings, dim = service.generate_embeddings(texts)

        assert dim == 384
        assert len(embeddings) == 2
        mock_model.encode.assert_called_once_with(
            ["Valid text one", "Valid text two"],
            convert_to_numpy=True
        )
    finally:
        service._model = original_model


def test_real_local_embedding_generation():
    """Test 7 — Real local inference: Verify that real SentenceTransformer produces normalized 384-d vector."""
    service = EmbeddingService()
    service._model = None  # Ensure fresh lazy load
    embeddings, dim = service.generate_embeddings(["Local embedding inference test"])

    assert dim == 384
    assert len(embeddings) == 1
    assert len(embeddings[0]) == 384
    assert all(math.isfinite(x) for x in embeddings[0])
    norm = math.sqrt(sum(x * x for x in embeddings[0]))
    assert abs(norm - 1.0) < 1e-5
