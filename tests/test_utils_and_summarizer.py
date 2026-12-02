"""Unit tests for utils.py and summarizer.py."""

import unittest
from unittest.mock import patch

import summarizer
import utils


class TestUtilsAndSummarizer(unittest.TestCase):
    """Tests for utility helpers and Ollama Summarizer without live network calls."""

    def test_sanitize_filename(self):
        self.assertEqual(utils.sanitize_filename('report: <2026>?.pdf'), "report_ _2026__.pdf")
        self.assertEqual(len(utils.sanitize_filename("a" * 250)), 200)

    def test_extract_page_title_from_url(self):
        url = "https://wiki.example.com/display/ENG/pages/Architecture+Guide"
        self.assertEqual(utils.extract_page_title_from_url(url), "Architecture Guide")

    def test_format_file_size(self):
        self.assertEqual(utils.format_file_size(0), "0B")
        self.assertEqual(utils.format_file_size(1024), "1.0KB")
        self.assertEqual(utils.format_file_size(1024 * 1024), "1.0MB")

    def test_summarizer_text_and_sentiment(self):
        s = summarizer.Summarizer(model="llama2")
        with patch.object(
            summarizer.ollama,
            "generate",
            return_value={"response": "Concise summary output."},
        ):
            out = s.summarize_text("Long technical document text.", max_length=100)
            self.assertEqual(out, "Concise summary output.")

        with patch.object(
            summarizer.ollama,
            "generate",
            return_value={
                "response": '{"sentiment": "positive", "tone": "technical", "confidence": 0.9, "reasoning": "Clear"}'
            },
        ):
            sentiment = s.analyze_sentiment("Clean architecture with strong tests.")
            self.assertEqual(sentiment["sentiment"], "positive")
            self.assertEqual(sentiment["tone"], "technical")


if __name__ == "__main__":
    unittest.main()
