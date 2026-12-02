"""
RAG (Retrieval-Augmented Generation) System

This module provides a complete RAG implementation that:
1. Embeds queries using the same embedding model as document ingestion
2. Retrieves relevant documents from ChromaDB vector store
3. Generates answers using Ollama LLM with retrieved context

Environment Variables:
- RAG_COLLECTION_NAME: Specific collection name for RAG operations (optional)
- COLLECTION_NAME: Fallback collection name (shared with document_ingestion.py)

Generation Model Configuration:
- RAG_LLM_PROVIDER: LLM provider for generation 'ollama'/'gemini' (required, independent from file_qa)
- RAG_GENERATION_MODEL_OLLAMA: Specific Ollama model for RAG generation
- RAG_GENERATION_MODEL_GEMINI: Specific Gemini model for RAG generation
- OLLAMA_GENERATION_MODEL: Fallback Ollama model (backward compatibility)

Embedding Model Configuration:
- EMBEDDING_MODEL_PROVIDER: Provider for embeddings 'ollama'/'gemini' (default: ollama)
- EMBEDDING_MODEL_OLLAMA: Ollama model for embeddings (default: all-minilm)
- EMBEDDING_MODEL_GEMINI: Gemini model for embeddings (default: text-embedding-004)
- OLLAMA_MODEL_NAME: Legacy fallback for embedding model

Other Configuration:
- PERSIST_DIRECTORY: Vector database location (default: db)
- GOOGLE_API_KEY: Required for Gemini provider

RAG Tuning Parameters:
- RAG_DEFAULT_DOCS: Number of documents to retrieve (default: 5)
- RAG_SIMILARITY_THRESHOLD: Minimum similarity score (default: 0.01)
- RAG_MAX_CONTEXT_LENGTH: Maximum context length for LLM (default: 8000)
- RAG_DOC_CHUNK_LIMIT: Maximum characters per document (default: 3000)
- RAG_TEMPERATURE: Generation temperature 0.0-1.0 (default: 0.1)
- RAG_TOP_P: Top-p sampling 0.0-1.0 (default: 0.9)
- RAG_TOP_K: Top-k sampling integer (default: 40)

Integrates with:
- document_ingestion.py for vector database access
- file_qa.py for question processing and formatting
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import ollama
from dotenv import load_dotenv

# LLM providers
try:
    import google.generativeai as genai

    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

# Import existing modules
from document_ingestion import DocumentIngestion
from file_qa import (
    PDFProcessor,
    _strip_answer_borders,
    format_answer,
    format_conversation_history,
    organize_qa_context,
)

# Load environment variables
load_dotenv()


class LLMClient:
    """Configurable LLM client supporting Ollama and Gemini for RAG generation."""

    def __init__(self):
        """Initialize LLM client based on environment configuration."""
        # Use RAG-specific provider (independent configuration)
        self.provider = os.getenv("RAG_LLM_PROVIDER", "ollama").lower()

        if self.provider == "gemini":
            if not HAS_GEMINI:
                raise ImportError(
                    "google-generativeai package not installed. Run: pip install google-generativeai"
                )

            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not found in environment variables")

            genai.configure(api_key=api_key)
            # Use RAG-specific model or fall back to general Gemini model
            self.model_name = os.getenv("RAG_GENERATION_MODEL_GEMINI") or os.getenv(
                "GEMINI_MODEL", "gemini-1.5-flash"
            )
            self.model = genai.GenerativeModel(self.model_name)

        elif self.provider == "ollama":
            # Use RAG-specific model or fall back to general Ollama model
            self.model_name = (
                os.getenv("RAG_GENERATION_MODEL_OLLAMA")
                or os.getenv("OLLAMA_GENERATION_MODEL")
                or os.getenv("OLLAMA_MODEL", "deepseek-r1:latest")
            )
            self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text using the configured LLM provider."""
        try:
            target_model = kwargs.get("model") or self.model_name

            if self.provider == "gemini":
                # Configure generation parameters for Gemini
                generation_config = {
                    "temperature": kwargs.get("temperature", 0.1),
                    "top_p": kwargs.get("top_p", 0.9),
                    "top_k": kwargs.get("top_k", 40),
                    "max_output_tokens": kwargs.get("max_tokens", 4096),
                }

                model_instance = (
                    self.model
                    if target_model == self.model_name
                    else genai.GenerativeModel(target_model)
                )
                response = model_instance.generate_content(
                    prompt, generation_config=generation_config
                )
                return response.text

            elif self.provider == "ollama":
                client = (
                    ollama.Client(host=self.base_url)
                    if hasattr(ollama, "Client")
                    else ollama
                )
                response = client.generate(
                    model=target_model,
                    prompt=prompt,
                    stream=False,
                    options={
                        "temperature": kwargs.get("temperature", 0.1),
                        "top_p": kwargs.get("top_p", 0.9),
                        "top_k": kwargs.get("top_k", 40),
                    },
                )
                return response["response"]

        except Exception as e:
            raise Exception(f"Error generating response with {self.provider}: {str(e)}")

        # This should never be reached, but included for completeness
        return ""

    def get_info(self) -> dict:
        """Get information about the current LLM configuration."""
        return {
            "provider": self.provider,
            "model": self.model_name,
            "base_url": getattr(self, "base_url", None),
        }


class RAGSystem:
    """
    Complete RAG (Retrieval-Augmented Generation) System

    Provides three main functions:
    1. Embed Query: Convert user questions to vectors
    2. Search: Find similar documents in vector database
    3. Generate: Create answers using LLM with retrieved context
    """

    def __init__(
        self,
        persist_directory: str = None,
        collection_name: str = None,
        generation_model: str = None,
    ):
        """
        Initialize RAG System

        Args:
            persist_directory: Path to ChromaDB storage (default: from env)
            collection_name: Vector DB collection name (default: from env)
            generation_model: Ollama model for text generation (default: from env)
        """
        # Setup logging
        self.logger = logging.getLogger(__name__)

        # Core Configuration
        # Separate embedding model configuration
        self.embedding_provider = os.getenv(
            "EMBEDDING_MODEL_PROVIDER", "ollama"
        ).lower()
        if self.embedding_provider == "ollama":
            self.embedding_model = os.getenv("EMBEDDING_MODEL_OLLAMA") or os.getenv(
                "OLLAMA_MODEL_NAME", "all-minilm"
            )
        elif self.embedding_provider == "gemini":
            self.embedding_model = os.getenv(
                "EMBEDDING_MODEL_GEMINI", "text-embedding-004"
            )
        else:
            self.embedding_model = os.getenv(
                "OLLAMA_MODEL_NAME", "all-minilm"
            )  # fallback

        # Use RAG-specific collection name with fallback to general COLLECTION_NAME for backward compatibility
        self.collection_name = (
            collection_name
            or os.getenv("RAG_COLLECTION_NAME")
            or os.getenv("COLLECTION_NAME", "document_collection")
        )

        # Initialize configurable LLM client
        try:
            self.llm_client = LLMClient()
            if generation_model:
                self.llm_client.model_name = generation_model
            self.generation_model = self.llm_client.model_name
            self.llm_provider = self.llm_client.provider
        except Exception as e:
            self.logger.error(f"Failed to initialize LLM client: {e}")
            raise

        # Conversation memory for multi-turn chat sessions
        self.conversation_history: List[Dict[str, str]] = []
        self.max_history_turns = int(os.getenv("RAG_MAX_HISTORY_TURNS", "10"))

        # RAG Tuning Parameters from Environment
        self.default_k = int(
            os.getenv("RAG_DEFAULT_DOCS", "5")
        )  # Number of documents to retrieve
        self.default_similarity_threshold = float(
            os.getenv("RAG_SIMILARITY_THRESHOLD", "0.01")
        )  # Minimum similarity score
        self.max_context_length = int(
            os.getenv("RAG_MAX_CONTEXT_LENGTH", "8000")
        )  # Maximum context length for LLM
        self.doc_chunk_limit = int(
            os.getenv("RAG_DOC_CHUNK_LIMIT", "3000")
        )  # Maximum characters per document chunk

        # Generation Parameters
        self.temperature = float(
            os.getenv("RAG_TEMPERATURE", "0.1")
        )  # Generation temperature
        self.top_p = float(os.getenv("RAG_TOP_P", "0.9"))  # Top-p sampling
        self.top_k = int(os.getenv("RAG_TOP_K", "40"))  # Top-k sampling

        # Initialize document ingestion system (for vector DB access)
        self.doc_ingestion = DocumentIngestion(
            persist_directory=persist_directory or os.getenv("PERSIST_DIRECTORY", "db")
        )

        # Initialize embeddings (same as document ingestion)
        self.embeddings = self.doc_ingestion.embeddings

        self.logger.info(f"RAG System initialized with:")
        self.logger.info(f"  • Generation Provider: {self.llm_provider.upper()}")
        self.logger.info(f"  • Generation Model: {self.generation_model}")
        self.logger.info(f"  • Embedding Provider: {self.embedding_provider.upper()}")
        self.logger.info(f"  • Embedding Model: {self.embedding_model}")
        self.logger.info(f"  • Collection Name: {self.collection_name}")
        self.logger.info(f"  • Vector DB: {self.doc_ingestion.persist_directory}")
        self.logger.info(f"  • Default Docs Retrieved: {self.default_k}")
        self.logger.info(
            f"  • Similarity Threshold: {self.default_similarity_threshold}"
        )
        self.logger.info(f"  • Max Context Length: {self.max_context_length}")
        self.logger.info(
            f"  • Generation Params: temp={self.temperature}, top_p={self.top_p}, top_k={self.top_k}"
        )

    def embed_query(self, query_text: str) -> List[float]:
        """
        Step 1: Embed Query
        Convert user's question into a vector using the same embedding model

        Args:
            query_text: The user's question/query

        Returns:
            List[float]: Query vector embedding
        """
        try:
            self.logger.info(f"Embedding query: {query_text[:100]}...")
            query_embedding = self.embeddings.embed_query(query_text)
            self.logger.debug(
                f"Generated embedding vector of length: {len(query_embedding)}"
            )
            return query_embedding
        except Exception as e:
            self.logger.error(f"Error embedding query: {str(e)}")
            return []

    def search_similar_documents(
        self, query_text: str, k: int = None, score_threshold: float = None
    ) -> List[Tuple[Any, float]]:
        """
        Step 2: Search (Retrieval)
        Use the query vector to search Vector DB for most similar text chunks

        Args:
            query_text: The user's question
            k: Number of top similar documents to retrieve
            score_threshold: Minimum similarity score (0-1, higher = more similar)

        Returns:
            List[Tuple[Document, float]]: List of (document, similarity_score) pairs
        """
        try:
            # Use configured defaults if not provided
            k = k if k is not None else self.default_k
            score_threshold = (
                score_threshold
                if score_threshold is not None
                else self.default_similarity_threshold
            )

            self.logger.info(
                f"Searching for top {k} similar documents with threshold {score_threshold}..."
            )

            # Use the existing query_documents method from DocumentIngestion
            results = self.doc_ingestion.query_documents(query_text, k=k)

            if not results:
                self.logger.warning("No documents found in vector database")
                return []

            # Convert distance scores to similarity scores and filter
            filtered_results = []
            for doc, distance_score in results:
                # Convert distance to similarity (ChromaDB uses distance, lower = more similar)
                similarity = 1 / (1 + distance_score) if distance_score > 0 else 1.0

                if similarity >= score_threshold:
                    filtered_results.append((doc, similarity))

                    # Log for debugging
                    source = doc.metadata.get("source", "unknown")
                    self.logger.debug(
                        f"Retrieved: {source} (similarity: {similarity:.3f})"
                    )

            self.logger.info(
                f"Found {len(filtered_results)} documents above threshold {score_threshold}"
            )
            return filtered_results

        except Exception as e:
            self.logger.error(f"Error searching documents: {str(e)}")
            return []

    def clear_history(self):
        """Clear stored multi-turn conversation history."""
        self.conversation_history.clear()

    def _build_retrieval_query(
        self,
        query_text: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Augment follow-up queries with recent user turns to improve vector retrieval."""
        if not conversation_history:
            return query_text

        recent_questions = [
            str(turn.get("question", "")).strip()[:200]
            for turn in conversation_history[-2:]
            if turn.get("question")
        ]
        if not recent_questions:
            return query_text

        context_prefix = " ".join(recent_questions)
        return f"{context_prefix}\n{query_text}"

    def generate_answer(
        self,
        query_text: str,
        retrieved_documents: List[Tuple[Any, float]],
        model: str = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """
        Step 3: Augment & Generate
        Pass the question, optional conversation history, and retrieved context to LLM for answer generation

        Args:
            query_text: The original user question
            retrieved_documents: List of (document, similarity_score) tuples
            model: Model override to use (default: self.generation_model)
            conversation_history: Previous Q&A turns for multi-turn chat memory

        Returns:
            str: Generated answer based on retrieved context
        """
        try:
            model = model or self.generation_model
            self.logger.info(f"Generating answer using model: {model}")

            if not retrieved_documents:
                return "I couldn't find any relevant documents to answer your question. Please ensure documents have been ingested into the vector database."

            # Prepare context from retrieved documents using configured limits
            context_parts = []
            total_context_length = 0

            for i, (doc, similarity) in enumerate(retrieved_documents):
                source = doc.metadata.get("source", f"Document {i+1}")
                # Clean up source path for better readability
                if "/" in source:
                    source = os.path.basename(source)

                content = doc.page_content

                # Limit individual document chunk size using configured parameter
                if len(content) > self.doc_chunk_limit:
                    content = (
                        content[: self.doc_chunk_limit] + "\n[Content truncated...]"
                    )

                # Create document section with metadata
                doc_section = (
                    f"=== Source: {source} (Relevance: {similarity:.3f}) ===\n{content}"
                )

                # Check context length limits using configured parameter
                if total_context_length + len(doc_section) > self.max_context_length:
                    remaining_length = (
                        self.max_context_length - total_context_length - 200
                    )
                    if remaining_length > 100:  # Only add if meaningful content fits
                        truncated_content = (
                            content[:remaining_length] + "\n[Content truncated...]"
                        )
                        doc_section = f"=== Source: {source} (Relevance: {similarity:.3f}) ===\n{truncated_content}"
                        context_parts.append(doc_section)
                    break

                context_parts.append(doc_section)
                total_context_length += len(doc_section)

            full_context = "\n\n".join(context_parts)

            # Format optional conversation history
            history_text = format_conversation_history(
                conversation_history,
                max_turns=self.max_history_turns,
                max_chars=3000,
            )
            history_section = (
                f"\nConversation History (use this to resolve follow-up questions and references):\n{history_text}\n"
                if history_text
                else ""
            )

            # Create optimized prompt (similar to file_qa.py style)
            prompt = f"""Answer this question based on the provided documents: {query_text}

Context is provided below with clear document boundaries. Each document starts with "=== Source: filename ===".

IMPORTANT INSTRUCTIONS:
1. Structure your answer in a clear, readable format
2. Use markdown formatting:
   - Use bullet points (•) for listing multiple items
   - Use **bold text** for important points
   - Use proper paragraphs with line breaks
3. When citing sources:
   - Use [filename] format
   - Place the citation right after the relevant information
4. Organize your answer with clear sections if needed
5. If information is not in the documents, clearly state that
6. Keep the answer focused and relevant to the question
7. If multiple sources provide similar information, mention all relevant sources
8. If Conversation History is provided, use it to understand follow-up questions while staying grounded in the retrieved documents

Context:
{full_context}
{history_section}
Question: {query_text}

Answer:"""

            # Generate response using configurable LLM client
            self.logger.debug(
                f"Sending prompt to {self.llm_provider}/{model} (length: {len(prompt)} chars)"
            )

            answer = self.llm_client.generate(
                prompt=prompt,
                model=model,
                temperature=self.temperature,  # Configurable temperature
                top_p=self.top_p,  # Configurable top_p
                top_k=self.top_k,  # Configurable top_k
                max_tokens=4096,
            ).strip()

            # Use file_qa formatting for consistency
            formatted_answer = format_answer(answer)

            self.logger.info("Successfully generated and formatted answer")
            return formatted_answer

        except Exception as e:
            self.logger.error(f"Error generating answer: {str(e)}")
            return f"Error generating answer: {str(e)}"

    def hybrid_search_documents(
        self, query_text: str, k: int = None, score_threshold: float = None
    ) -> List[Tuple[Any, float]]:
        """
        Hybrid search combining exact text matching with semantic search.
        First tries exact text match, then falls back to semantic search.

        Args:
            query_text: The user's question
            k: Number of documents to retrieve
            score_threshold: Minimum similarity threshold

        Returns:
            List[Tuple[Document, float]]: List of (document, similarity_score) pairs
        """
        try:
            # Use configured defaults if not provided
            k = k if k is not None else self.default_k
            score_threshold = (
                score_threshold
                if score_threshold is not None
                else self.default_similarity_threshold
            )

            # Check if query looks like a Jira ID pattern (e.g., PROJ-101, ENG-204)
            import re

            jira_id_pattern = r"\b[A-Z]{2,}-\d+\b"
            jira_ids = re.findall(jira_id_pattern, query_text)

            if jira_ids:
                self.logger.info(
                    f"Detected Jira ID(s): {jira_ids}. Trying exact text search first..."
                )

                # Try exact text search in document metadata and content
                exact_matches = []
                try:
                    collection = self.doc_ingestion.client.get_collection(
                        self.collection_name
                    )
                    all_docs = collection.get(include=["documents", "metadatas"])

                    if all_docs and "documents" in all_docs:
                        for i, doc_content in enumerate(all_docs["documents"]):
                            metadata = (
                                all_docs["metadatas"][i]
                                if "metadatas" in all_docs
                                else {}
                            )

                            # Check if any Jira ID appears in content or source filename
                            source = metadata.get("source", "")
                            content_match = any(
                                jira_id in doc_content for jira_id in jira_ids
                            )
                            source_match = any(
                                jira_id in source for jira_id in jira_ids
                            )

                            if content_match or source_match:
                                # Create document-like object for consistency
                                class ExactMatchDoc:
                                    def __init__(self, content, metadata):
                                        self.page_content = content
                                        self.metadata = metadata

                                doc_obj = ExactMatchDoc(doc_content, metadata)
                                # High similarity score for exact matches
                                exact_matches.append((doc_obj, 0.99))

                                self.logger.info(f"Exact match found in: {source}")

                except Exception as e:
                    self.logger.warning(f"Exact text search failed: {e}")

                # If we found exact matches, return them (but still try semantic search if not enough)
                if exact_matches:
                    self.logger.info(
                        f"Found {len(exact_matches)} exact matches for Jira IDs"
                    )
                    if len(exact_matches) >= k:
                        return exact_matches[:k]
                    else:
                        # Combine exact matches with semantic search for remaining slots
                        remaining_k = k - len(exact_matches)
                        semantic_results = self.search_similar_documents(
                            query_text, remaining_k, score_threshold
                        )
                        # Remove duplicates and combine
                        combined_results = exact_matches.copy()
                        for sem_doc, sem_score in semantic_results:
                            # Check if this document is already in exact matches
                            is_duplicate = False
                            for exact_doc, _ in exact_matches:
                                if exact_doc.metadata.get(
                                    "source"
                                ) == sem_doc.metadata.get("source"):
                                    is_duplicate = True
                                    break
                            if not is_duplicate:
                                combined_results.append((sem_doc, sem_score))
                        return combined_results[:k]

            # Fall back to regular semantic search
            self.logger.info("Using semantic search...")
            return self.search_similar_documents(query_text, k, score_threshold)

        except Exception as e:
            self.logger.error(f"Error in hybrid search: {str(e)}")
            # Fall back to semantic search on error
            return self.search_similar_documents(query_text, k, score_threshold)

    def rag_query(
        self,
        query_text: str,
        k: int = None,
        score_threshold: float = None,
        model: str = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        remember: bool = False,
    ) -> Dict[str, Any]:
        """
        Complete RAG Pipeline: Embed Query → Search → Generate Answer

        Args:
            query_text: User's question
            k: Number of documents to retrieve
            score_threshold: Minimum similarity threshold (0-1)
            model: Model override for generation
            conversation_history: Explicit history list (overrides stored history)
            remember: If True, uses and appends to self.conversation_history

        Returns:
            Dict: Complete RAG response with answer, sources, and metadata
        """
        try:
            # Use configured defaults if not provided
            k = k if k is not None else self.default_k
            score_threshold = (
                score_threshold
                if score_threshold is not None
                else self.default_similarity_threshold
            )

            active_history = (
                list(conversation_history)
                if conversation_history is not None
                else (list(self.conversation_history) if remember else None)
            )
            retrieval_query = self._build_retrieval_query(query_text, active_history)

            self.logger.info(
                f"Starting RAG query: {query_text} (k={k}, threshold={score_threshold})"
            )

            # Step 1: Embed Query
            query_embedding = self.embed_query(retrieval_query)
            if not query_embedding:
                return {
                    "answer": "Error: Could not embed the query",
                    "sources": [],
                    "metadata": {"error": "embedding_failed"},
                }

            # Step 2: Search (Retrieval)
            retrieved_docs = self.hybrid_search_documents(
                retrieval_query, k=k, score_threshold=score_threshold
            )

            if not retrieved_docs:
                return {
                    "answer": f"No relevant documents found for your question. Try:\n• Lowering the similarity threshold (current: {score_threshold})\n• Using different keywords\n• Checking if documents are in the vector database",
                    "sources": [],
                    "metadata": {
                        "query_embedding_length": len(query_embedding),
                        "retrieved_count": 0,
                        "threshold_used": score_threshold,
                    },
                }

            # Step 3: Generate Answer
            answer = self.generate_answer(
                query_text,
                retrieved_docs,
                model=model,
                conversation_history=active_history,
            )

            if remember and not answer.startswith("Error generating answer:"):
                self.conversation_history.append(
                    {"question": query_text, "answer": answer}
                )

            # Prepare sources metadata
            sources = []
            for doc, similarity in retrieved_docs:
                source_path = doc.metadata.get("source", "unknown")
                source_name = (
                    os.path.basename(source_path) if "/" in source_path else source_path
                )

                sources.append(
                    {
                        "source": source_name,
                        "full_path": source_path,
                        "similarity": similarity,
                        "content_preview": (
                            doc.page_content[:200] + "..."
                            if len(doc.page_content) > 200
                            else doc.page_content
                        ),
                        "metadata": doc.metadata,
                    }
                )

            # Complete response
            response = {
                "answer": answer,
                "sources": sources,
                "metadata": {
                    "query": query_text,
                    "query_embedding_length": len(query_embedding),
                    "retrieved_count": len(retrieved_docs),
                    "threshold_used": score_threshold,
                    "generation_model": model or self.generation_model,
                    "embedding_model": self.embedding_model,
                    "history_turns_used": len(active_history) if active_history else 0,
                },
            }

            self.logger.info("RAG query completed successfully")
            return response

        except Exception as e:
            self.logger.error(f"Error in RAG query: {str(e)}")
            return {
                "answer": f"Error processing your question: {str(e)}",
                "sources": [],
                "metadata": {"error": str(e)},
            }

    def enhanced_file_qa(
        self,
        query_text: str,
        use_vector_search: bool = True,
        file_paths: List[str] = None,
        k: int = None,
        score_threshold: float = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        remember: bool = False,
    ) -> str:
        """
        Enhanced Q&A that combines file_qa.py functionality with RAG

        Args:
            query_text: User's question
            use_vector_search: Whether to use vector search or file-based search
            file_paths: Specific files to search (if not using vector search)
            k: Number of documents to retrieve from vector DB
            score_threshold: Similarity threshold for vector search
            conversation_history: Explicit history list (overrides stored history)
            remember: If True, uses and appends to self.conversation_history

        Returns:
            str: Formatted answer
        """
        try:
            # Use configured defaults if not provided
            k = k if k is not None else self.default_k
            score_threshold = (
                score_threshold
                if score_threshold is not None
                else self.default_similarity_threshold
            )

            if use_vector_search:
                # Use RAG approach
                self.logger.info("Using RAG vector search approach")
                result = self.rag_query(
                    query_text,
                    k=k,
                    score_threshold=score_threshold,
                    conversation_history=conversation_history,
                    remember=remember,
                )
                return result["answer"]

            else:
                # Use traditional file_qa approach
                self.logger.info("Using traditional file-based search approach")

                if not file_paths:
                    # Get files from input directory
                    input_folder = os.path.join(
                        os.path.dirname(__file__), "input_files"
                    )
                    file_paths = []
                    for root, _, files in os.walk(input_folder):
                        for file in files:
                            file_paths.append(os.path.join(root, file))

                # Use file_qa functionality
                pdf_processor = PDFProcessor()
                context_data = organize_qa_context(file_paths, pdf_processor)

                # Import and use ask_question from file_qa
                from file_qa import ask_question

                active_history = (
                    list(conversation_history)
                    if conversation_history is not None
                    else (list(self.conversation_history) if remember else None)
                )
                answer = ask_question(
                    context_data,
                    query_text,
                    llm_client=self.llm_client,
                    conversation_history=active_history,
                    max_history_turns=self.max_history_turns,
                )
                if remember and not answer.startswith("Error asking question:"):
                    self.conversation_history.append(
                        {"question": query_text, "answer": answer}
                    )
                return answer

        except Exception as e:
            self.logger.error(f"Error in enhanced file QA: {str(e)}")
            return f"Error processing question: {str(e)}"

    def interactive_rag_session(self):
        """
        Interactive multi-turn RAG chat session with enhanced commands
        """
        print("\n" + "═" * 80)
        print("🤖 Enhanced RAG-Powered Document Q&A Chat".center(80))
        print("═" * 80)
        print(f"🧠 Generation Provider: {self.llm_provider.upper()}")
        print(f"🤖 Generation Model: {self.generation_model}")
        print(f"📊 Embedding Provider: {self.embedding_provider.upper()}")
        print(f"🔗 Embedding Model: {self.embedding_model}")
        print(f"💾 Vector Database: {self.doc_ingestion.persist_directory}")
        print(f"💬 Chat Memory: Enabled (last {self.max_history_turns} turns)")
        print("\nCommands:")
        print("  • Ask any question (including follow-ups!) about your documents")
        print("  • 'rag <question>' - Use RAG vector search")
        print("  • 'file <question>' - Use traditional file search")
        print("  • 'history' - Show conversation history")
        print("  • 'clear' - Clear conversation memory")
        print("  • 'stats' - Show database statistics")
        print("  • 'sources' - List available document sources")
        print("  • 'help' - Show example questions")
        print("  • 'exit' - End session")
        print("─" * 80)

        while True:
            try:
                user_input = input("\n💭 Your Question: ").strip()

                if user_input.lower() in ["exit", "quit", "q"]:
                    print("\nThank you for using Enhanced RAG Q&A! 👋")
                    break

                elif user_input.lower() == "help":
                    self._show_help()
                    continue

                elif user_input.lower() == "history":
                    self._show_history()
                    continue

                elif user_input.lower() in ["clear", "reset"]:
                    self.clear_history()
                    print("\n🧹 Conversation memory cleared.")
                    continue

                elif user_input.lower() == "stats":
                    self._show_stats()
                    continue

                elif user_input.lower() == "sources":
                    self._show_sources()
                    continue

                elif user_input.lower().startswith("rag "):
                    # Force RAG approach
                    query = user_input[4:].strip()
                    if query:
                        print("\n🔍 Using RAG vector search...")
                        answer = self.enhanced_file_qa(
                            query, use_vector_search=True, remember=True
                        )
                        print(f"\n📝 **Answer:**\n{answer}")
                    continue

                elif user_input.lower().startswith("file "):
                    # Force file-based approach
                    query = user_input[5:].strip()
                    if query:
                        print(
                            "\n⚠️  WARNING: Traditional file search processes all PDFs from scratch"
                        )
                        print(
                            "   This may take 30-60 seconds with 18 large PDFs in input_files/"
                        )
                        proceed = input("   Continue? (y/N): ").strip().lower()
                        if proceed == "y":
                            print("\n📁 Using traditional file search...")
                            answer = self.enhanced_file_qa(
                                query, use_vector_search=False, remember=True
                            )
                            print(f"\n📝 **Answer:**\n{answer}")
                        else:
                            print("   Using fast vector search instead...")
                            answer = self.enhanced_file_qa(
                                query, use_vector_search=True, remember=True
                            )
                            print(f"\n📝 **Answer:**\n{answer}")
                    continue

                elif not user_input:
                    continue

                # Default: use RAG approach with conversation memory
                print("\n🔍 Processing your question with RAG...")
                result = self.rag_query(user_input, remember=True)

                # Display results
                print(f"\n📝 **Answer:**")
                print(result["answer"])

                if result["sources"]:
                    print(f"\n📚 **Sources Used:** ({len(result['sources'])} documents)")
                    for i, source in enumerate(result["sources"], 1):
                        print(
                            f"  {i}. {source['source']} (similarity: {source['similarity']:.3f})"
                        )

                print(
                    f"\n📊 **Query Info:** Retrieved {result['metadata']['retrieved_count']} documents"
                    f" | Chat turns in memory: {len(self.conversation_history)}"
                )

            except KeyboardInterrupt:
                print("\n\nThank you for using Enhanced RAG Q&A! 👋")
                break
            except Exception as e:
                print(f"\n❌ Error: {str(e)}")

    def _show_history(self):
        """Show stored multi-turn conversation history"""
        if not self.conversation_history:
            print("\n💬 Conversation history is empty.")
            return

        print(
            f"\n💬 **Conversation History:** ({len(self.conversation_history)} turn(s))"
        )
        for i, turn in enumerate(self.conversation_history, 1):
            preview = _strip_answer_borders(turn["answer"])
            if len(preview) > 160:
                preview = preview[:160] + "..."
            print(f"\n  [{i}] You: {turn['question']}")
            print(f"      AI:  {preview}")

    def _show_help(self):
        """Show help with example questions"""
        print("\n📋 **Example Questions:**")
        print("  • What are the main topics discussed in the documents?")
        print("  • Summarize the key security requirements")
        print("  • Compare the different approaches mentioned")
        print("  • What dependencies are listed?")
        print("  • Find all references to authentication")
        print("  • Follow-up example: 'Can you expand on the second point?'")
        print("\n🔧 **Commands:**")
        print("  • 'rag <question>' - Force vector search approach")
        print("  • 'file <question>' - Force traditional file search")
        print("  • 'history' - Show conversation history")
        print("  • 'clear' - Clear conversation memory")
        print("  • 'stats' - Database statistics")
        print("  • 'sources' - Available documents")

    def _show_stats(self):
        """Show vector database statistics"""
        try:
            collection = self.doc_ingestion.client.get_collection(self.collection_name)
            count = collection.count()

            print(f"\n📊 **Vector Database Statistics:**")
            print(f"  • Total document chunks: {count}")
            print(f"  • Collection name: {self.collection_name}")
            print(f"  • Embedding model: {self.embedding_model}")
            print(f"  • Generation model: {self.generation_model}")
            print(f"  • Database path: {self.doc_ingestion.persist_directory}")

        except Exception as e:
            print(f"\n❌ Error getting stats: {str(e)}")
            print(f"  • Trying to access collection: {self.collection_name}")
            print(f"  • Database path: {self.doc_ingestion.persist_directory}")

    def _show_sources(self):
        """Show available document sources"""
        try:
            collection = self.doc_ingestion.client.get_collection(self.collection_name)
            all_docs = collection.get()

            sources = {}
            if all_docs and "metadatas" in all_docs:
                for metadata in all_docs["metadatas"]:
                    if metadata and "source" in metadata:
                        source = os.path.basename(metadata["source"])
                        sources[source] = sources.get(source, 0) + 1

            print(f"\n📁 **Available Sources:** ({len(sources)} files)")
            for source, count in sorted(sources.items()):
                print(f"  • {source} ({count} chunks)")

        except Exception as e:
            print(f"\n❌ Error getting sources: {str(e)}")
            print(f"  • Trying to access collection: {self.collection_name}")
            print(f"  • Database path: {self.doc_ingestion.persist_directory}")


def main():
    """Main function for standalone RAG system usage"""
    import sys

    # Configure logging
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    try:
        # Initialize RAG system
        rag = RAGSystem()

        if len(sys.argv) > 1:
            if sys.argv[1] == "interactive":
                # Interactive mode
                rag.interactive_rag_session()

            elif sys.argv[1] == "query" and len(sys.argv) > 2:
                # Single query mode
                query = " ".join(sys.argv[2:])
                print(f"\n🤖 **Question:** {query}")

                result = rag.rag_query(query)
                print(f"\n📝 **Answer:**")
                print(result["answer"])

                if result["sources"]:
                    print(f"\n📚 **Sources:**")
                    for source in result["sources"]:
                        print(
                            f"  • {source['source']} (similarity: {source['similarity']:.3f})"
                        )

            else:
                print("Usage:")
                print("  python rag_system.py interactive")
                print("  python rag_system.py query 'Your question here'")

        else:
            # Default to interactive mode
            rag.interactive_rag_session()

    except Exception as e:
        print(f"❌ Error: {str(e)}")


if __name__ == "__main__":
    main()
