import json
import logging
from typing import Any, Dict, List, Optional

import ollama
import requests


class Summarizer:
    """Handles text summarization using Ollama."""

    def __init__(self, model: str = "llama2", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
        self.logger = logging.getLogger(__name__)

        # Configure Ollama client
        # ollama.set_host(base_url)

    def check_model_availability(self) -> bool:
        """Check if the specified model is available."""
        try:
            models = ollama.list()
            available_models = [
                f"{model['model']}:{model['tag']}" if "tag" in model else model["model"]
                for model in models.get("models", [])
            ]

            if self.model in available_models:
                self.logger.info(f"Model '{self.model}' is available")
                return True
            else:
                self.logger.error(
                    f"Model '{self.model}' not found. Available models: {available_models}"
                )
                return False

        except Exception as e:
            self.logger.error(f"Error checking model availability: {e}")
            return False

    def summarize_text(
        self, text: str, max_length: int = 300, style: str = "concise"
    ) -> Optional[str]:
        """Summarize text using Ollama."""
        if not text or not text.strip():
            self.logger.warning("Empty text provided for summarization")
            return None

        try:
            # Create prompt based on style
            if style == "concise":
                prompt = f"""Please provide a concise summary of the following text in approximately {max_length} words or less. Focus on the key points and main ideas:

{text}

Summary:"""
            elif style == "detailed":
                prompt = f"""Please provide a detailed summary of the following text in approximately {max_length} words. Include important details, examples, and context:

{text}

Summary:"""
            elif style == "bullet_points":
                prompt = f"""Please provide a summary of the following text in bullet points format, focusing on the key points and main ideas:

{text}

Key Points:"""
            else:
                prompt = f"""Please summarize the following text in approximately {max_length} words:

{text}

Summary:"""

            self.logger.info(
                f"Generating summary using model '{self.model}' (style: {style})"
            )

            # Generate response using Ollama
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={
                    "temperature": 0.3,  # Lower temperature for more focused summaries
                    "top_p": 0.9,
                    "num_predict": max_length
                    * 2,  # Allow for longer responses if needed
                },
            )

            if response and "response" in response:
                summary = response["response"].strip()
                self.logger.info(f"Generated summary: {len(summary)} characters")
                return summary
            else:
                self.logger.error("No response received from Ollama")
                return None

        except Exception as e:
            self.logger.error(f"Error generating summary: {e}")
            return None

    def summarize_chunks(
        self, chunks: List[str], max_length: int = 300, style: str = "concise"
    ) -> Optional[str]:
        """Summarize multiple text chunks and combine them."""
        if not chunks:
            return None

        if len(chunks) == 1:
            return self.summarize_text(chunks[0], max_length, style)

        # Summarize each chunk
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            self.logger.info(f"Summarizing chunk {i+1}/{len(chunks)}")
            summary = self.summarize_text(chunk, max_length // len(chunks), style)
            if summary:
                chunk_summaries.append(summary)

        if not chunk_summaries:
            return None

        # If we have multiple summaries, combine them
        if len(chunk_summaries) > 1:
            combined_text = "\n\n".join(chunk_summaries)
            self.logger.info("Combining chunk summaries into final summary")
            return self.summarize_text(combined_text, max_length, style)
        else:
            return chunk_summaries[0]

    def extract_key_points(self, text: str, num_points: int = 5) -> Optional[List[str]]:
        """Extract key points from text."""
        if not text or not text.strip():
            return None

        try:
            prompt = f"""Please extract the {num_points} most important key points from the following text. Present them as a numbered list:

{text}

Key Points:"""

            self.logger.info(
                f"Extracting {num_points} key points using model '{self.model}'"
            )

            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.2, "top_p": 0.9, "num_predict": 500},
            )

            if response and "response" in response:
                key_points_text = response["response"].strip()

                # Parse the response into a list of key points
                lines = key_points_text.split("\n")
                key_points = []

                for line in lines:
                    line = line.strip()
                    if line and (
                        line[0].isdigit()
                        or line.startswith("-")
                        or line.startswith("•")
                    ):
                        # Remove numbering and bullet points
                        point = line.lstrip("0123456789.-• ").strip()
                        if point:
                            key_points.append(point)

                if key_points:
                    self.logger.info(f"Extracted {len(key_points)} key points")
                    return key_points[:num_points]  # Limit to requested number

            return None

        except Exception as e:
            self.logger.error(f"Error extracting key points: {e}")
            return None

    def analyze_sentiment(self, text: str) -> Optional[Dict[str, Any]]:
        """Analyze the sentiment and tone of the text."""
        if not text or not text.strip():
            return None

        try:
            prompt = f"""Please analyze the sentiment and tone of the following text. Provide your analysis in JSON format with the following fields:
- sentiment: positive, negative, or neutral
- tone: formal, informal, technical, conversational, etc.
- confidence: a number between 0 and 1 indicating your confidence in the analysis
- reasoning: brief explanation of your analysis

Text to analyze:
{text}

Analysis:"""

            self.logger.info(f"Analyzing sentiment using model '{self.model}'")

            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": 0.1, "top_p": 0.9, "num_predict": 200},
            )

            if response and "response" in response:
                try:
                    # Try to parse JSON response
                    analysis_text = response["response"].strip()
                    # Find JSON in the response
                    start = analysis_text.find("{")
                    end = analysis_text.rfind("}") + 1
                    if start != -1 and end != 0:
                        json_str = analysis_text[start:end]
                        analysis = json.loads(json_str)
                        return analysis
                except json.JSONDecodeError:
                    self.logger.warning(
                        "Could not parse JSON response for sentiment analysis"
                    )
                    return None

            return None

        except Exception as e:
            self.logger.error(f"Error analyzing sentiment: {e}")
            return None
