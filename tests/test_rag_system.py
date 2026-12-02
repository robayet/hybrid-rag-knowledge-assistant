"""Unit tests for rag_system.py multi-turn retrieval and answer generation."""

import logging
import unittest

import rag_system


class _FakeDoc:
    """Minimal LangChain Document-compatible stub."""

    def __init__(self, page_content: str, source: str):
        self.page_content = page_content
        self.metadata = {"source": source}


class _FakeLLMClient:
    """Deterministic LLM stub capturing prompts and model overrides."""

    def __init__(self):
        self.provider = "ollama"
        self.model_name = "test-rag-model"
        self.calls = []

    def generate(self, prompt: str, **kwargs) -> str:
        self.calls.append((prompt, kwargs))
        return "RAG grounded answer [architecture.md]."


class TestRAGSystem(unittest.TestCase):
    """Tests for RAGSystem multi-turn memory, retrieval augmentation, and clearing."""

    def _build_stub_rag(self):
        rag = object.__new__(rag_system.RAGSystem)
        rag.logger = logging.getLogger("test_rag")
        rag.llm_client = _FakeLLMClient()
        rag.llm_provider = "ollama"
        rag.generation_model = "test-rag-model"
        rag.embedding_model = "all-minilm"
        rag.default_k = 3
        rag.default_similarity_threshold = 0.01
        rag.max_context_length = 8000
        rag.doc_chunk_limit = 3000
        rag.temperature = 0.1
        rag.top_p = 0.9
        rag.top_k = 40
        rag.conversation_history = []
        rag.max_history_turns = 5

        rag._retrieval_queries = []
        rag.embed_query = lambda q: [0.1, 0.2, 0.3]

        def fake_hybrid(query_text, k=None, score_threshold=None):
            rag._retrieval_queries.append(query_text)
            return [
                (
                    _FakeDoc(
                        "PROJ-101 describes the hybrid retrieval architecture.",
                        "/docs/architecture.md",
                    ),
                    0.96,
                )
            ]

        rag.hybrid_search_documents = fake_hybrid
        return rag

    def test_multi_turn_rag_query_updates_memory_and_retrieval_query(self):
        rag = self._build_stub_rag()

        first = rag.rag_query("Explain PROJ-101", remember=True)
        self.assertEqual(len(rag.conversation_history), 1)
        self.assertEqual(first["metadata"]["history_turns_used"], 0)
        self.assertEqual(first["sources"][0]["source"], "architecture.md")

        second = rag.rag_query("What are its main layers?", remember=True)
        self.assertEqual(len(rag.conversation_history), 2)
        self.assertEqual(second["metadata"]["history_turns_used"], 1)
        self.assertIn("Explain PROJ-101", rag._retrieval_queries[-1])
        self.assertIn("Explain PROJ-101", rag.llm_client.calls[-1][0])

    def test_clear_history_resets_memory(self):
        rag = self._build_stub_rag()
        rag.rag_query("Initial question", remember=True)
        self.assertEqual(len(rag.conversation_history), 1)

        rag.clear_history()
        self.assertEqual(len(rag.conversation_history), 0)

    def test_model_override_forwarded_to_llm_client(self):
        rag = self._build_stub_rag()
        rag.rag_query("Question", model="custom-override:latest")
        self.assertEqual(rag.llm_client.calls[-1][1]["model"], "custom-override:latest")


if __name__ == "__main__":
    unittest.main()
