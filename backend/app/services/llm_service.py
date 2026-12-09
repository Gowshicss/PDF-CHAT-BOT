import os
import logging
from typing import List, Dict, Any, Optional
from google import genai
from google.genai import types
from google.genai.errors import APIError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3-flash-preview"


class LLMError(Exception):
    """Custom exception raised when LLM answer generation fails."""
    pass


class LLMService:
    """
    Service for generating natural language answers using Google's official
    google-genai SDK with Gemini models (default: gemini-2.5-flash), with
    support for multi-turn conversation history and grounded document context.
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self._client: Optional[genai.Client] = None

    def _get_api_key(self) -> str:
        """
        Loads Gemini API key from environment variables (GEMINI_API_KEY).
        """
        key = os.getenv("GEMINI_API_KEY")
        if key:
            key = key.strip()

        if not key or key == "your_gemini_api_key_here":
            raise LLMError(
                "Gemini API key is missing or unconfigured. "
                "Please set a valid GEMINI_API_KEY in backend/.env"
            )
        return key

    def _get_token(self) -> str:
        """Backward compatibility alias for _get_api_key."""
        return self._get_api_key()

    def _get_client(self) -> genai.Client:
        """Lazily initializes the Google GenAI Client."""
        if self._client is None:
            api_key = self._get_api_key()
            try:
                self._client = genai.Client(api_key=api_key)
            except Exception as e:
                raise LLMError(f"Failed to initialize Google GenAI Client: {str(e)}")
        return self._client

    def build_prompt_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Formats retrieved vector store chunks into a clean, structured context string.

        Format:
        [Source: <source> | Page: <page_number>]

        <chunk text>
        """
        if not chunks:
            return "No relevant document context found."

        context_parts = []
        for chunk in chunks:
            source = chunk.get("source", "unknown")
            page_num = chunk.get("page_number", "N/A")
            text = chunk.get("text", "").strip()
            context_parts.append(f"[Source: {source} | Page: {page_num}]\n\n{text}")

        return "\n\n".join(context_parts)

    def generate_answer(
        self,
        question: str,
        chunks: List[Dict[str, Any]],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """
        Generates a grounded natural language answer based on retrieved context chunks
        and previous conversation history using Google Gemini.

        :param question: The user's question string.
        :param chunks: List of retrieved context chunk dictionaries from Chroma Cloud.
        :param chat_history: Optional list of past conversation message dicts [{"role": "user"|"assistant", "content": "..."}].
        :return: Natural language answer string.
        :raises LLMError: On API authentication failure, quota limits, model errors, or timeout.
        """
        if not question or not question.strip():
            raise LLMError("Question cannot be empty or whitespace-only.")

        resolved_model = os.getenv("GEMINI_MODEL") or self.model_name or DEFAULT_MODEL
        context_str = self.build_prompt_context(chunks)

        system_instruction = (
            "You are a PDF question-answering assistant.\n"
            "Answer the user's question using only the supplied document context and conversation history.\n"
            "Conversation history provides dialogue context for follow-up questions, while document context provides factual evidence from the uploaded PDF.\n"
            "If the answer is not present in the supplied document context, clearly state that the information was not found in the uploaded document.\n"
            "Do not invent information or use unrelated outside knowledge.\n"
            "Give a concise and understandable answer.\n"
            "Do not mention internal implementation details."
        )

        current_turn_content = f"CONTEXT:\n\n{context_str}\n\nQUESTION:\n\n{question.strip()}"

        client = self._get_client()

        # Handle legacy test mocks (if client was mocked with chat_completion)
        if hasattr(client, "chat_completion") and not (
            hasattr(client, "models") and hasattr(client.models, "generate_content")
        ):
            legacy_messages = [{"role": "system", "content": system_instruction}]
            if chat_history:
                for msg in chat_history:
                    role = msg.get("role", "user")
                    content = msg.get("content", "").strip()
                    if content and role in ("user", "assistant"):
                        legacy_messages.append({"role": role, "content": content})
            legacy_messages.append({"role": "user", "content": current_turn_content})
            try:
                resp = client.chat_completion(
                    messages=legacy_messages,
                    model=resolved_model,
                    max_tokens=512,
                    temperature=0.2,
                )
                if not resp or not resp.choices:
                    raise LLMError("No response choices returned by API.")
                ans = resp.choices[0].message.content
                if not ans:
                    raise LLMError("Received empty response content from API.")
                return ans.strip()
            except LLMError:
                raise
            except Exception as e:
                raise LLMError(f"LLM API error: {str(e)}")

        # Build official google-genai Content structures
        contents: List[types.Content] = []
        if chat_history:
            for msg in chat_history:
                raw_role = msg.get("role", "user")
                content = msg.get("content", "").strip()
                if content and raw_role in ("user", "assistant", "model"):
                    gemini_role = "model" if raw_role == "assistant" else raw_role
                    contents.append(
                        types.Content(
                            role=gemini_role,
                            parts=[types.Part.from_text(text=content)],
                        )
                    )

        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=current_turn_content)],
            )
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            max_output_tokens=1024,
        )

        try:
            history_count = len(chat_history) if chat_history else 0
            logger.info(
                f"Calling Gemini API with model '{resolved_model}' "
                f"({len(chunks)} chunk(s), {history_count} previous message(s))..."
            )
            response = client.models.generate_content(
                model=resolved_model,
                contents=contents,
                config=config,
            )

            if not response or not response.text:
                if response and response.candidates and response.candidates[0].finish_reason:
                    reason = str(response.candidates[0].finish_reason)
                    if "SAFETY" in reason:
                        raise LLMError(f"Gemini API response blocked by safety filters ({reason}).")
                raise LLMError("Received empty response content from Gemini API.")

            return response.text.strip()
        except APIError as e:
            code = getattr(e, "code", None)
            err_str = str(e)
            logger.error(f"Gemini API error (HTTP {code}): {err_str}")
            if code in (400, 401, 403) or "API_KEY_INVALID" in err_str or "PERMISSION_DENIED" in err_str:
                raise LLMError(
                    f"Gemini API authentication failed: Invalid or unauthorized GEMINI_API_KEY. (HTTP {code})"
                )
            elif code == 429 or "RESOURCE_EXHAUSTED" in err_str:
                raise LLMError(
                    f"Gemini API quota or rate limit exceeded. Please check your Gemini API quota or billing status in Google AI Studio. (HTTP {code})"
                )
            elif code == 404 or "NOT_FOUND" in err_str:
                raise LLMError(
                    f"Gemini model '{resolved_model}' is unavailable or not found. Please verify GEMINI_MODEL in backend/.env. (HTTP {code})"
                )
            elif code in (500, 502, 503, 504):
                raise LLMError(f"Gemini API service temporarily unavailable. (HTTP {code})")
            else:
                raise LLMError(f"Gemini API error (HTTP {code}): {err_str}")
        except LLMError:
            raise
        except Exception as e:
            logger.error(f"Error calling Gemini model '{resolved_model}': {str(e)}")
            raise LLMError(f"Gemini generation error: {str(e)}")


# Singleton instance export
llm_service = LLMService()
