"""Unit tests for file_qa.py multi-turn Q&A and prompt construction."""

import os
import unittest
from unittest.mock import patch

import file_qa


class _FakeLLMClient:
    """Deterministic LLM stub capturing prompts and kwargs."""

    def __init__(self, response: str = "Mocked answer [doc1.pdf]."):
        self.provider = "ollama"
        self.model_name = "test-model"
        self.response = response
        self.calls = []

    def generate(self, prompt: str, **kwargs) -> str:
        self.calls.append((prompt, kwargs))
        return self.response

    def get_info(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model_name,
            "base_url": "http://localhost:11434",
        }


class TestFileQA(unittest.TestCase):
    """Tests for conversation formatting, URL parsing, and ask_question."""

    def test_format_conversation_history_strips_borders_and_caps_turns(self):
        border = "─" * 80
        history = [
            {"question": f"Q{i}", "answer": f"\n{border}\nAnswer {i}\n{border}"}
            for i in range(1, 6)
        ]

        formatted = file_qa.format_conversation_history(history, max_turns=2)
        self.assertNotIn("Q1", formatted)
        self.assertNotIn("Q3", formatted)
        self.assertIn("User: Q4", formatted)
        self.assertIn("Assistant: Answer 4", formatted)
        self.assertIn("User: Q5", formatted)
        self.assertNotIn("─" * 10, formatted)

    def test_format_conversation_history_empty(self):
        self.assertEqual(file_qa.format_conversation_history([]), "")
        self.assertEqual(file_qa.format_conversation_history(None), "")

    def test_ask_question_injects_conversation_history(self):
        llm = _FakeLLMClient("OAuth2 uses bearer tokens [security.pdf].")
        context_data = {
            "files": {"security.pdf": "Authentication uses OAuth2 bearer tokens."},
            "spaces": {},
            "hierarchy": {},
        }
        history = [{"question": "How is auth handled?", "answer": "Using OAuth2."}]

        result = file_qa.ask_question(
            context_data,
            "What token type does it use?",
            llm_client=llm,
            conversation_history=history,
        )

        self.assertIn("OAuth2 uses bearer tokens", result)
        self.assertEqual(len(llm.calls), 1)
        prompt_sent = llm.calls[0][0]
        self.assertIn("Conversation History", prompt_sent)
        self.assertIn("How is auth handled?", prompt_sent)
        self.assertIn("What token type does it use?", prompt_sent)

    def test_ask_question_supports_legacy_string_context(self):
        llm = _FakeLLMClient("Summary response.")
        result = file_qa.ask_question(
            "Simple plain text document.", "Summarize this", llm_client=llm
        )
        self.assertIn("Summary response.", result)
        self.assertIn("Simple plain text document.", llm.calls[0][0])

    def test_ask_question_space_filter_falls_back_to_all_docs(self):
        llm = _FakeLLMClient("Fallback response.")
        context_data = {
            "files": {"guide.pdf": "Deployment steps for Docker."},
            "spaces": {"ENG": ["guide.pdf"]},
            "hierarchy": {},
        }
        file_qa.ask_question(
            context_data, "What is in space UNKNOWN?", llm_client=llm
        )
        self.assertIn("Deployment steps for Docker.", llm.calls[0][0])

    def test_parse_url_config(self):
        url, children, space = file_qa._parse_url_config(
            "https://wiki.example.com/page|children=false,space=true"
        )
        self.assertEqual(url, "https://wiki.example.com/page")
        self.assertFalse(children)
        self.assertTrue(space)

    def test_llm_client_ollama_override(self):
        with patch.dict(os.environ, {"FILE_QA_LLM_PROVIDER": "ollama"}, clear=False):
            client = file_qa.LLMClient(provider="ollama", model_name="custom-llm:latest")
            info = client.get_info()
            self.assertEqual(info["provider"], "ollama")
            self.assertEqual(info["model"], "custom-llm:latest")


if __name__ == "__main__":
    unittest.main()
