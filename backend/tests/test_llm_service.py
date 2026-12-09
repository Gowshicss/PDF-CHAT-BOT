import pytest
from unittest.mock import MagicMock, patch
from google.genai.errors import APIError
from app.services.llm_service import (
    LLMService,
    LLMError,
    DEFAULT_MODEL,
    llm_service,
)


def test_llm_service_initialization():
    """Test LLM service default model name and instance creation."""
    service = LLMService()
    assert service.model_name == "gemini-3-flash-preview"
    assert DEFAULT_MODEL == "gemini-3-flash-preview"
    assert isinstance(llm_service, LLMService)


def test_llm_service_model_override(monkeypatch):
    """Test GEMINI_MODEL env override."""
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.0-flash")
    service = LLMService()
    assert service.model_name == "gemini-2.0-flash"


def test_llm_service_api_key_resolution(monkeypatch):
    """Test API key resolution from GEMINI_API_KEY."""
    service = LLMService()
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTestGeminiKey123")
    assert service._get_api_key() == "AIzaSyTestGeminiKey123"
    # Also verify backward compatible alias _get_token()
    assert service._get_token() == "AIzaSyTestGeminiKey123"


def test_llm_service_missing_or_placeholder_key(monkeypatch):
    """Test that missing or placeholder GEMINI_API_KEY raises LLMError."""
    service = LLMService()

    # Missing
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="Gemini API key is missing or unconfigured"):
        service._get_api_key()

    # Empty string
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    with pytest.raises(LLMError, match="Gemini API key is missing or unconfigured"):
        service._get_api_key()

    # Placeholder string
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    with pytest.raises(LLMError, match="Gemini API key is missing or unconfigured"):
        service._get_api_key()


def test_get_client_initialization_and_failure(monkeypatch):
    """Test client initialization and failure handling."""
    monkeypatch.setenv("GEMINI_API_KEY", "valid_key")
    service = LLMService()
    service._client = None

    with patch("app.services.llm_service.genai.Client", side_effect=Exception("Initialization failed")):
        with pytest.raises(LLMError, match="Failed to initialize Google GenAI Client"):
            service._get_client()


def test_build_prompt_context_empty():
    """Test prompt context creation when no chunks are retrieved."""
    service = LLMService()
    context = service.build_prompt_context([])
    assert context == "No relevant document context found."


def test_build_prompt_context_with_multiple_chunks_and_metadata():
    """Test formatting multiple retrieved chunks into structured context with page numbers and sources."""
    service = LLMService()
    chunks = [
        {"source": "ml_guide.pdf", "page_number": 3, "text": "Supervised learning requires labeled data."},
        {"source": "ai_book.pdf", "page_number": 12, "text": "Neural networks use backpropagation."},
        {"text": "Anonymous chunk with missing metadata."}
    ]
    context = service.build_prompt_context(chunks)

    assert "[Source: ml_guide.pdf | Page: 3]" in context
    assert "Supervised learning requires labeled data." in context
    assert "[Source: ai_book.pdf | Page: 12]" in context
    assert "Neural networks use backpropagation." in context
    assert "[Source: unknown | Page: N/A]" in context
    assert "Anonymous chunk with missing metadata." in context


def test_llm_service_empty_question():
    """Test empty and whitespace-only question validation."""
    service = LLMService()
    with pytest.raises(LLMError, match="Question cannot be empty or whitespace-only"):
        service.generate_answer("", [])

    with pytest.raises(LLMError, match="Question cannot be empty or whitespace-only"):
        service.generate_answer("   \n\t  ", [])


def test_llm_service_generate_answer_gemini_call():
    """Test prompt structure, contents format, system instruction, and parameters with google-genai SDK."""
    service = LLMService()
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "Grounded answer from context."
    mock_client.models.generate_content.return_value = mock_response

    service._client = mock_client

    chunks = [{"source": "paper.pdf", "page_number": 1, "text": "Quantum computing uses qubits."}]
    question = "What does quantum computing use?"
    chat_history = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hello! How can I help with your PDF?"}
    ]

    answer = service.generate_answer(question, chunks, chat_history=chat_history)

    assert answer == "Grounded answer from context."
    mock_client.models.generate_content.assert_called_once()
    call_kwargs = mock_client.models.generate_content.call_args[1]

    assert call_kwargs["model"] == "gemini-3-flash-preview"

    # Check config
    config = call_kwargs["config"]
    assert "You are a PDF question-answering assistant." in config.system_instruction
    assert config.temperature == 0.2
    assert config.max_output_tokens == 1024

    # Check contents: turn 1 user, turn 1 assistant mapped to model, turn 2 user
    contents = call_kwargs["contents"]
    assert len(contents) == 3
    assert contents[0].role == "user"
    assert contents[0].parts[0].text == "Hello!"
    assert contents[1].role == "model"
    assert contents[1].parts[0].text == "Hello! How can I help with your PDF?"
    assert contents[2].role == "user"
    assert "[Source: paper.pdf | Page: 1]" in contents[2].parts[0].text
    assert "What does quantum computing use?" in contents[2].parts[0].text


def test_llm_service_generate_answer_empty_response():
    """Test error handling when Gemini API returns empty text."""
    service = LLMService()
    mock_client = MagicMock()
    mock_response = MagicMock(text=None, candidates=[])
    mock_client.models.generate_content.return_value = mock_response
    service._client = mock_client

    with pytest.raises(LLMError, match="Received empty response content from Gemini API"):
        service.generate_answer("Any question", [{"source": "doc.pdf", "page_number": 1, "text": "Context"}])


def test_llm_service_generate_answer_safety_block():
    """Test error handling when response is blocked by safety filters."""
    service = LLMService()
    mock_client = MagicMock()
    candidate = MagicMock()
    candidate.finish_reason = "SAFETY"
    mock_response = MagicMock(text="", candidates=[candidate])
    mock_client.models.generate_content.return_value = mock_response
    service._client = mock_client

    with pytest.raises(LLMError, match="Gemini API response blocked by safety filters"):
        service.generate_answer("Dangerous prompt", [])


def test_llm_service_authentication_error():
    """Test handling of authentication / API key invalid errors."""
    service = LLMService()
    mock_client = MagicMock()
    api_error = APIError(403, {"error": {"message": "API key not valid", "status": "PERMISSION_DENIED"}})
    mock_client.models.generate_content.side_effect = api_error
    service._client = mock_client

    with pytest.raises(LLMError, match="Gemini API authentication failed"):
        service.generate_answer("Question", [])


def test_llm_service_quota_limit_error():
    """Test handling of quota / rate limit errors."""
    service = LLMService()
    mock_client = MagicMock()
    api_error = APIError(429, {"error": {"message": "Resource has been exhausted", "status": "RESOURCE_EXHAUSTED"}})
    mock_client.models.generate_content.side_effect = api_error
    service._client = mock_client

    with pytest.raises(LLMError, match="Gemini API quota or rate limit exceeded"):
        service.generate_answer("Question", [])


def test_llm_service_model_unavailable_error():
    """Test handling of 404 / NOT_FOUND unavailable model errors."""
    service = LLMService()
    mock_client = MagicMock()
    api_error = APIError(404, {"error": {"message": "models/non-existent-model is not found", "status": "NOT_FOUND"}})
    mock_client.models.generate_content.side_effect = api_error
    service._client = mock_client

    with pytest.raises(LLMError, match="Gemini model 'gemini-3-flash-preview' is unavailable or not found"):
        service.generate_answer("Question", [])


def test_llm_service_service_unavailable_error():
    """Test handling of 503 service unavailable errors."""
    service = LLMService()
    mock_client = MagicMock()
    api_error = APIError(503, {"error": {"message": "Service unavailable", "status": "UNAVAILABLE"}})
    mock_client.models.generate_content.side_effect = api_error
    service._client = mock_client

    with pytest.raises(LLMError, match="Gemini API service temporarily unavailable"):
        service.generate_answer("Question", [])
