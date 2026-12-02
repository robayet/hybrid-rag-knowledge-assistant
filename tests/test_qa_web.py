"""Unit tests for qa_web.py Flask API, session isolation, and security checks."""

import io
import unittest
from pathlib import Path
from unittest.mock import patch

import qa_web


class _FakeLLM:
    provider = "ollama"
    model_name = "test-model"

    def __init__(self):
        self.prompts = []

    def generate(self, prompt: str, **kwargs) -> str:
        self.prompts.append(prompt)
        return "Web AI response [sample.md]."


class _FakeRAG:
    def __init__(self):
        self.calls = []

    def rag_query(self, query_text, model=None, conversation_history=None, remember=False):
        self.calls.append((query_text, list(conversation_history or [])))
        return {
            "answer": "RAG web answer [sample.md].",
            "sources": [{"source": "sample.md", "similarity": 0.94}],
            "metadata": {"retrieved_count": 1},
        }


class TestQAWeb(unittest.TestCase):
    """Tests for production endpoints, upload validation, RAG mode, and session isolation."""

    def setUp(self):
        qa_web.app.config["TESTING"] = True
        with qa_web._state_lock:
            qa_web._sessions.clear()
        self.client = qa_web.app.test_client()

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("uptime_seconds", data)
        self.assertIn("provider", data)

    def test_index_renders_template(self):
        self.assertTrue(Path("templates/index.html").is_file())
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Hybrid RAG", resp.data)

    def test_config_endpoint(self):
        resp = self.client.get("/api/config")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["success"])
        self.assertIn("default_model", data)
        self.assertIn("max_history_turns", data)

    def test_upload_rejects_disallowed_extension(self):
        resp = self.client.post(
            "/api/upload",
            data={"files": (io.BytesIO(b"#!/bin/sh"), "evil.sh")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertFalse(data["success"])
        self.assertIn("Unsupported file type", data["error"])

    def test_rag_mode_multi_turn_and_session_isolation(self):
        fake_rag = _FakeRAG()
        client_a = qa_web.app.test_client()
        client_b = qa_web.app.test_client()

        with patch.object(qa_web, "_get_rag_system", return_value=fake_rag):
            r1 = client_a.post(
                "/api/ask", json={"question": "First from A", "mode": "rag"}
            )
            self.assertEqual(r1.status_code, 200)
            d1 = r1.get_json()
            self.assertTrue(d1["success"])
            self.assertEqual(d1["turns_in_memory"], 1)
            self.assertEqual(d1["sources"][0]["source"], "sample.md")

            r2 = client_a.post(
                "/api/ask", json={"question": "Follow-up from A", "mode": "rag"}
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.get_json()["turns_in_memory"], 2)
            # Second call for client A received 1 prior turn
            self.assertEqual(len(fake_rag.calls[-1][1]), 1)

            # Separate browser session B starts with clean memory
            rb = client_b.post(
                "/api/ask", json={"question": "Hello from B", "mode": "rag"}
            )
            self.assertEqual(rb.status_code, 200)
            self.assertEqual(rb.get_json()["turns_in_memory"], 1)
            self.assertEqual(len(fake_rag.calls[-1][1]), 0)

    def test_direct_file_mode_multi_turn_and_clear(self):
        fake_llm = _FakeLLM()
        with patch.object(qa_web, "_get_llm_client", return_value=fake_llm):
            # Seed session state via /api/config to establish cookie
            self.client.get("/api/config")
            with qa_web._state_lock:
                state = next(iter(qa_web._sessions.values()))
                state["context_data"] = {
                    "files": {"sample.md": "Sample document content."},
                    "spaces": {},
                    "hierarchy": {},
                }

            r1 = self.client.post(
                "/api/ask", json={"question": "Q1", "mode": "file"}
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.get_json()["turns_in_memory"], 1)

            r2 = self.client.post(
                "/api/ask", json={"question": "Q2", "mode": "file"}
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.get_json()["turns_in_memory"], 2)
            self.assertIn("Q1", fake_llm.prompts[-1])

            clr = self.client.post("/api/clear-conversation")
            self.assertEqual(clr.status_code, 200)
            self.assertEqual(clr.get_json()["turns_in_memory"], 0)


if __name__ == "__main__":
    unittest.main()
