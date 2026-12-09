import fitz
import numpy as np
import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from main import app
from app.services.vector_store_service import vector_store_service
from app.services.llm_service import llm_service
from app.services.conversation_service import conversation_service

client = TestClient(app)


def generate_sample_pdf_bytes() -> bytes:
    """Creates an in-memory 2-page PDF document about Machine Learning."""
    doc = fitz.open()

    page1 = doc.new_page()
    page1.insert_text(
        (50, 50),
        "Machine Learning Overview.\n\n"
        "Supervised learning is an approach where models are trained using labeled datasets.\n"
        "Its main types are classification and regression algorithms.\n"
        "Classification predicts discrete categories, while regression predicts continuous numbers."
    )

    page2 = doc.new_page()
    page2.insert_text(
        (50, 50),
        "Unsupervised and Reinforcement Learning.\n\n"
        "Unsupervised learning deals with unlabeled data to discover hidden patterns and clusters.\n"
        "Reinforcement learning trains agents via rewards and penalties in interactive environments."
    )

    pdf_bytes = doc.write()
    doc.close()
    return pdf_bytes


class InMemoryChromaCollection:
    """
    Lightweight in-memory vector collection to test end-to-end vector storage
    and cosine similarity retrieval without external network calls.
    """

    def __init__(self):
        self.store = {}

    def upsert(self, ids, documents, embeddings, metadatas):
        for i, doc_id in enumerate(ids):
            self.store[doc_id] = {
                "document": documents[i],
                "embedding": np.array(embeddings[i], dtype=np.float32),
                "metadata": metadatas[i],
            }

    def query(self, query_embeddings, n_results, include, where=None):
        if not self.store:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        q_vec = np.array(query_embeddings[0], dtype=np.float32)
        scored = []

        for doc_id, entry in self.store.items():
            doc_vec = entry["embedding"]
            cosine_dist = float(max(0.0, 1.0 - np.dot(q_vec, doc_vec)))
            scored.append((cosine_dist, doc_id, entry["document"], entry["metadata"]))

        scored.sort(key=lambda x: x[0])
        top_matches = scored[:n_results]

        return {
            "ids": [[m[1] for m in top_matches]],
            "documents": [[m[2] for m in top_matches]],
            "metadatas": [[m[3] for m in top_matches]],
            "distances": [[m[0] for m in top_matches]],
        }

    def count(self):
        return len(self.store)


@pytest.fixture(autouse=True)
def setup_in_memory_vector_store():
    """Sets up an in-memory vector store on vector_store_service before each test."""
    in_memory_col = InMemoryChromaCollection()
    original_client = vector_store_service._client
    original_collection = vector_store_service._collection

    vector_store_service._client = MagicMock()
    vector_store_service._collection = in_memory_col

    yield in_memory_col

    vector_store_service._client = original_client
    vector_store_service._collection = original_collection


def test_full_e2e_rag_pipeline_upload_to_chat(setup_in_memory_vector_store):
    """
    End-to-End Test: Upload PDF -> Semantic Search -> Grounded RAG Chat.
    """
    pdf_bytes = generate_sample_pdf_bytes()
    upload_response = client.post(
        "/api/documents/upload",
        files={"file": ("ml_handbook.pdf", pdf_bytes, "application/pdf")}
    )

    assert upload_response.status_code == 200
    upload_data = upload_response.json()
    assert upload_data["filename"] == "ml_handbook.pdf"
    assert upload_data["total_pages"] == 2
    assert upload_data["vectors_stored"] >= 2

    # Semantic Search
    search_response = client.post(
        "/api/search",
        json={"query": "What is supervised learning?", "top_k": 2}
    )
    assert search_response.status_code == 200
    assert len(search_response.json()["results"]) == 2

    # RAG Chat with mocked Gemini SDK
    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.return_value = MagicMock(
        text="Supervised learning uses labeled datasets.",
        candidates=[]
    )

    original_llm_client = llm_service._client
    llm_service._client = mock_gemini_client

    try:
        chat_response = client.post(
            "/api/chat",
            json={"question": "What is supervised learning?", "top_k": 2, "document_filename": "ml_handbook.pdf"}
        )
        assert chat_response.status_code == 200
        chat_data = chat_response.json()

        assert chat_data["answer"] == "Supervised learning uses labeled datasets."
        assert len(chat_data["sources"]) >= 1
        assert chat_data["sources"][0]["source"] == "ml_handbook.pdf"
        assert chat_data["sources"][0]["page_number"] == 1
        assert "conversation_id" in chat_data
    finally:
        llm_service._client = original_llm_client


def test_phase7_test1_basic_conversation_followup(setup_in_memory_vector_store):
    """
    TEST 1 — Basic multi-turn conversation:
    Turn 1: 'What is supervised learning?'
    Turn 2: 'What are its types?'
    Verify second question passes previous conversation history to Gemini.
    """
    pdf_bytes = generate_sample_pdf_bytes()
    client.post("/api/documents/upload", files={"file": ("ml.pdf", pdf_bytes, "application/pdf")})

    mock_gemini_client = MagicMock()
    original_llm_client = llm_service._client
    llm_service._client = mock_gemini_client

    try:
        # Turn 1
        mock_gemini_client.models.generate_content.return_value = MagicMock(
            text="Supervised learning trains models on labeled data.",
            candidates=[]
        )

        resp1 = client.post("/api/chat", json={"question": "What is supervised learning?", "document_filename": "ml.pdf"})
        assert resp1.status_code == 200
        cid = resp1.json()["conversation_id"]

        # Turn 2 (Follow-up using the same conversation_id)
        mock_gemini_client.models.generate_content.return_value = MagicMock(
            text="Its main types are classification and regression.",
            candidates=[]
        )

        resp2 = client.post("/api/chat", json={"conversation_id": cid, "question": "What are its types?", "document_filename": "ml.pdf"})
        assert resp2.status_code == 200
        assert resp2.json()["conversation_id"] == cid
        assert resp2.json()["answer"] == "Its main types are classification and regression."

        # Verify that Turn 2's prompt passed the conversation history to Gemini
        call_contents = mock_gemini_client.models.generate_content.call_args[1]["contents"]

        roles = [c.role for c in call_contents]
        assert "user" in roles
        assert "model" in roles

        # Check history injection
        assert call_contents[0].role == "user"
        assert call_contents[0].parts[0].text == "What is supervised learning?"
        assert call_contents[1].role == "model"
        assert call_contents[1].parts[0].text == "Supervised learning trains models on labeled data."

        # Check current turn with retrieved context
        assert call_contents[2].role == "user"
        assert "What are its types?" in call_contents[2].parts[0].text

    finally:
        llm_service._client = original_llm_client


def test_phase7_test2_three_turn_conversation(setup_in_memory_vector_store):
    """
    TEST 2 — Three-turn conversation maintaining continuous dialogue history:
    Turn 1: 'What is machine learning?'
    Turn 2: 'What are its types?'
    Turn 3: 'Which one uses labeled data?'
    """
    pdf_bytes = generate_sample_pdf_bytes()
    client.post("/api/documents/upload", files={"file": ("ml.pdf", pdf_bytes, "application/pdf")})

    mock_gemini_client = MagicMock()
    original_llm_client = llm_service._client
    llm_service._client = mock_gemini_client

    try:
        # Turn 1
        mock_gemini_client.models.generate_content.return_value = MagicMock(
            text="Machine learning is a field of AI.",
            candidates=[]
        )
        r1 = client.post("/api/chat", json={"question": "What is machine learning?", "document_filename": "ml.pdf"})
        cid = r1.json()["conversation_id"]

        # Turn 2
        mock_gemini_client.models.generate_content.return_value = MagicMock(
            text="Types include supervised, unsupervised, and reinforcement.",
            candidates=[]
        )
        r2 = client.post("/api/chat", json={"conversation_id": cid, "question": "What are its types?", "document_filename": "ml.pdf"})

        # Turn 3
        mock_gemini_client.models.generate_content.return_value = MagicMock(
            text="Supervised learning uses labeled data.",
            candidates=[]
        )
        r3 = client.post("/api/chat", json={"conversation_id": cid, "question": "Which one uses labeled data?", "document_filename": "ml.pdf"})

        assert r3.status_code == 200
        assert r3.json()["answer"] == "Supervised learning uses labeled data."

        # Verify all previous turns exist in the Turn 3 prompt
        turn3_contents = mock_gemini_client.models.generate_content.call_args[1]["contents"]
        # Turn 1 (user+model) + Turn 2 (user+model) + Turn 3 (user) = 5 contents
        assert len(turn3_contents) == 5
        assert turn3_contents[0].parts[0].text == "What is machine learning?"
        assert turn3_contents[1].parts[0].text == "Machine learning is a field of AI."
        assert turn3_contents[2].parts[0].text == "What are its types?"
        assert turn3_contents[3].parts[0].text == "Types include supervised, unsupervised, and reinforcement."
        assert "Which one uses labeled data?" in turn3_contents[4].parts[0].text

    finally:
        llm_service._client = original_llm_client


def test_phase7_test3_new_conversation_isolation(setup_in_memory_vector_store):
    """
    TEST 3 — New conversation does NOT use history from a previous conversation ID.
    """
    pdf_bytes = generate_sample_pdf_bytes()
    client.post("/api/documents/upload", files={"file": ("ml.pdf", pdf_bytes, "application/pdf")})

    mock_gemini_client = MagicMock()
    original_llm_client = llm_service._client
    llm_service._client = mock_gemini_client

    try:
        # Session A
        mock_gemini_client.models.generate_content.return_value = MagicMock(
            text="Quantum computing details.",
            candidates=[]
        )
        r_a = client.post("/api/chat", json={"question": "Tell me about quantum computing.", "document_filename": "ml.pdf"})
        cid_a = r_a.json()["conversation_id"]

        # Session B (new conversation without conversation_id)
        mock_gemini_client.models.generate_content.return_value = MagicMock(
            text="Classification and regression.",
            candidates=[]
        )
        r_b = client.post("/api/chat", json={"question": "What are its types?", "document_filename": "ml.pdf"})
        cid_b = r_b.json()["conversation_id"]

        assert cid_a != cid_b

        # Verify Session B did NOT receive Session A's messages in prompt
        session_b_contents = mock_gemini_client.models.generate_content.call_args[1]["contents"]
        # Current Turn only = 1 Content
        assert len(session_b_contents) == 1
        assert "quantum computing" not in session_b_contents[0].parts[0].text.lower()

    finally:
        llm_service._client = original_llm_client


def test_phase7_test4_pdf_grounding_and_sources(setup_in_memory_vector_store):
    """
    TEST 4 — PDF grounding: Question answered by PDF returns answer + source + page.
    """
    pdf_bytes = generate_sample_pdf_bytes()
    client.post("/api/documents/upload", files={"file": ("textbook.pdf", pdf_bytes, "application/pdf")})

    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.return_value = MagicMock(
        text="Regression predicts continuous numbers.",
        candidates=[]
    )

    original_llm_client = llm_service._client
    llm_service._client = mock_gemini_client

    try:
        resp = client.post("/api/chat", json={"question": "What does regression predict?", "document_filename": "textbook.pdf"})
        assert resp.status_code == 200
        data = resp.json()

        assert data["answer"] == "Regression predicts continuous numbers."
        assert len(data["sources"]) >= 1
        assert data["sources"][0]["source"] == "textbook.pdf"
        assert data["sources"][0]["page_number"] == 1
    finally:
        llm_service._client = original_llm_client


def test_phase7_test5_unanswerable_question_no_hallucination(setup_in_memory_vector_store):
    """
    TEST 5 — Unanswerable question: Model correctly reports information is not found in PDF.
    """
    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.return_value = MagicMock(
        text="The requested information was not found in the uploaded document.",
        candidates=[]
    )

    original_llm_client = llm_service._client
    llm_service._client = mock_gemini_client

    try:
        resp = client.post("/api/chat", json={"question": "What is the secret recipe for chocolate cake?", "document_filename": "ml.pdf"})
        assert resp.status_code == 200
        data = resp.json()

        assert data["answer"] == "The requested information was not found in the uploaded document."
        assert data["sources"] == []
    finally:
        llm_service._client = original_llm_client


def test_phase7_test6_history_limit(setup_in_memory_vector_store):
    """
    TEST 6 — History limit: Adding many turns caps the history passed to LLM.
    """
    pdf_bytes = generate_sample_pdf_bytes()
    client.post("/api/documents/upload", files={"file": ("ml.pdf", pdf_bytes, "application/pdf")})

    mock_gemini_client = MagicMock()
    mock_gemini_client.models.generate_content.return_value = MagicMock(
        text="Answer content.",
        candidates=[]
    )

    original_llm_client = llm_service._client
    llm_service._client = mock_gemini_client

    try:
        cid = "capped_session"
        # Run 8 questions in the same session
        for i in range(1, 9):
            client.post("/api/chat", json={"conversation_id": cid, "question": f"Question {i}", "document_filename": "ml.pdf"})

        # Check prompt for the 8th turn: should have max 6 history messages + current user message (1) = 7 contents total
        last_call_contents = mock_gemini_client.models.generate_content.call_args[1]["contents"]
        assert len(last_call_contents) <= 7

    finally:
        llm_service._client = original_llm_client
