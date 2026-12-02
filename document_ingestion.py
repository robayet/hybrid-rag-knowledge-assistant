import os
from typing import List

import chromadb
import requests
from chromadb.config import Settings
from dotenv import load_dotenv
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredFileLoader,
)
from langchain_community.vectorstores import Chroma

# Import our unified PDF processor
from pdf_processor import PDFProcessor

# Load environment variables
load_dotenv()

# Ollama Configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_NAME = os.getenv("OLLAMA_MODEL_NAME", "all-minilm")

# Input/Output Configuration
DEFAULT_INPUT_FOLDER = "input_files"
DEFAULT_DB_FOLDER = "db"
DEFAULT_COLLECTION_NAME = "document_collection"
INPUT_FOLDER = os.getenv("INPUT_FOLDER", DEFAULT_INPUT_FOLDER)
PERSIST_DIRECTORY = os.getenv("PERSIST_DIRECTORY", DEFAULT_DB_FOLDER)
COLLECTION_NAME = os.getenv("COLLECTION_NAME", DEFAULT_COLLECTION_NAME)

# File type configurations
SUPPORTED_EXTENSIONS = {
    # Documents
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
    ".doc": UnstructuredFileLoader,
    ".docx": Docx2txtLoader,
    ".rtf": UnstructuredFileLoader,
    # Text files
    ".json": TextLoader,
    ".csv": TextLoader,
    ".yml": TextLoader,
    ".yaml": TextLoader,
    # Code files
    ".py": TextLoader,
    ".js": TextLoader,
    ".java": TextLoader,
    ".cpp": TextLoader,
    ".c": TextLoader,
    ".h": TextLoader,
    ".css": TextLoader,
    ".html": TextLoader,
    # Other text-based files
    ".log": TextLoader,
    ".xml": TextLoader,
    ".ini": TextLoader,
    ".conf": TextLoader,
}


class OllamaEmbeddings:
    """Custom embeddings class for Ollama all-minilm model"""

    def __init__(self, base_url=OLLAMA_BASE_URL):
        self.base_url = base_url.rstrip("/")
        # Test the connection and model availability
        self._test_connection()

    def _test_connection(self):
        """Test the connection to Ollama and ensure model is available"""
        try:
            # Check if model exists
            response = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": MODEL_NAME, "prompt": "test"},
            )
            if response.status_code == 404:
                print(f"Model {MODEL_NAME} not found. Pulling the model...")
                # Pull the model
                pull_response = requests.post(
                    f"{self.base_url}/api/pull", json={"name": MODEL_NAME}
                )
                if pull_response.status_code != 200:
                    raise Exception(f"Failed to pull model: {pull_response.text}")
                print(f"Successfully pulled {MODEL_NAME} model")
        except requests.exceptions.ConnectionError:
            raise Exception(f"Could not connect to Ollama at {self.base_url}")

    def _get_embedding(self, text):
        """Get embedding for a single text"""
        try:
            response = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": MODEL_NAME, "prompt": text},
            )
            response.raise_for_status()
            return response.json()["embedding"]
        except Exception as e:
            print(f"Error getting embedding: {str(e)}")
            # Return zero vector as fallback
            return [0.0] * 384  # all-minilm uses 384-dimensional embeddings

    def embed_documents(self, texts):
        """Embed a list of texts."""
        try:
            # Ensure texts are strings and handle empty texts
            processed_texts = [str(text).strip() if text else " " for text in texts]
            embeddings = []

            for text in processed_texts:
                embedding = self._get_embedding(text)
                embeddings.append(embedding)

            return embeddings

        except Exception as e:
            print(f"Error in embed_documents: {str(e)}")
            return [[0.0] * 384] * len(texts)  # Return zero vectors as fallback

    def embed_query(self, text):
        """Embed a query text."""
        return self._get_embedding(text)


class DocumentIngestion:
    def __init__(
        self,
        input_folder: str = INPUT_FOLDER,
        persist_directory: str = PERSIST_DIRECTORY,
    ):
        """Initialize document ingestion with configurable paths.

        Args:
            input_folder: Directory containing input files (default: from INPUT_FOLDER env var)
            persist_directory: Directory for ChromaDB persistence (default: from PERSIST_DIRECTORY env var)
        """
        self.input_folder = os.path.join(os.path.dirname(__file__), input_folder)
        self.persist_directory = os.path.join(
            os.path.dirname(__file__), persist_directory
        )
        os.makedirs(self.input_folder, exist_ok=True)
        os.makedirs(self.persist_directory, exist_ok=True)

        # Initialize logger
        import logging

        self.logger = logging.getLogger(__name__)

        # Initialize unified PDF processor (LangChain-only)
        self.pdf_processor = PDFProcessor()

        # Initialize Ollama embeddings
        self.embeddings = OllamaEmbeddings()

        # Initialize ChromaDB with local persistence
        try:
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False, allow_reset=True),
            )
            print(
                f"Initialized ChromaDB with local persistence at {self.persist_directory}"
            )
        except Exception as e:
            raise Exception(f"Could not initialize ChromaDB: {str(e)}")

    def load_documents(self) -> List:
        """Load all supported documents from the input folder using unified processor."""
        documents = []

        for root, _, files in os.walk(self.input_folder):
            for file in files:
                file_path = os.path.join(root, file)

                try:
                    self.logger.info(f"Loading file: {file_path}")
                    # Use unified processor for all file types
                    file_documents = self.pdf_processor.process_file_for_ingestion(
                        file_path
                    )

                    if file_documents:
                        documents.extend(file_documents)
                        self.logger.debug(
                            f"Successfully loaded {len(file_documents)} chunks from {file_path}"
                        )
                    else:
                        self.logger.warning(f"No content extracted from {file_path}")

                except Exception as e:
                    self.logger.error(f"Error loading {file_path}: {str(e)}")

        if not documents:
            self.logger.warning(f"No supported documents found in {self.input_folder}")
        else:
            self.logger.info(f"Loaded {len(documents)} document chunks in total")

        return documents

    def split_documents(self, documents):
        """Split documents into chunks using unified processor."""
        try:
            # Use the unified processor's document splitting
            return self.pdf_processor.split_documents_into_chunks(
                documents,
                chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
                chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
            )
        except Exception as e:
            self.logger.error(f"Error splitting documents: {str(e)}")
            return []

    def _get_document_hash(self, text: str, source: str) -> str:
        """Generate a hash for a document chunk to identify duplicates."""
        import hashlib

        # Create hash from content and source
        content = (
            f"{source}::{text[:500]}"  # Use first 500 chars + source for uniqueness
        )
        return hashlib.md5(content.encode(), usedforsecurity=False).hexdigest()

    def _get_existing_document_hashes(self) -> set:
        """Get hashes of existing documents in the collection."""
        try:
            collection = self.client.get_collection(COLLECTION_NAME)
            # Get all existing documents
            existing_docs = collection.get()

            hashes = set()
            if existing_docs and "metadatas" in existing_docs:
                for metadata in existing_docs["metadatas"]:
                    if metadata and "doc_hash" in metadata:
                        hashes.add(metadata["doc_hash"])

            self.logger.info(f"Found {len(hashes)} existing document hashes")
            return hashes

        except Exception as e:
            self.logger.debug(
                f"Collection doesn't exist yet or error getting hashes: {e}"
            )
            return set()

    def _filter_duplicate_documents(self, texts):
        """Filter out documents that already exist in the collection."""
        if not texts:
            return []

        existing_hashes = self._get_existing_document_hashes()

        if not existing_hashes:
            # No existing documents, add hashes to metadata
            for text in texts:
                source = text.metadata.get("source", "unknown")
                doc_hash = self._get_document_hash(text.page_content, source)
                text.metadata["doc_hash"] = doc_hash
            return texts

        # Filter out duplicates
        unique_texts = []
        duplicate_count = 0

        for text in texts:
            source = text.metadata.get("source", "unknown")
            doc_hash = self._get_document_hash(text.page_content, source)

            if doc_hash not in existing_hashes:
                text.metadata["doc_hash"] = doc_hash
                unique_texts.append(text)
            else:
                duplicate_count += 1

        self.logger.info(f"Filtered out {duplicate_count} duplicate documents")
        self.logger.info(f"Adding {len(unique_texts)} new unique documents")

        return unique_texts

    def create_vector_store(self, texts):
        """Create and persist vector store, avoiding duplicates."""
        try:
            if not texts:
                raise ValueError("No texts to process")

            # Filter out duplicates
            unique_texts = self._filter_duplicate_documents(texts)

            if not unique_texts:
                self.logger.info("No new documents to add (all were duplicates)")
                # Return existing vector store
                return Chroma(
                    client=self.client,
                    collection_name=COLLECTION_NAME,
                    embedding_function=self.embeddings,
                )

            # Check if collection already exists
            try:
                existing_vectorstore = Chroma(
                    client=self.client,
                    collection_name=COLLECTION_NAME,
                    embedding_function=self.embeddings,
                )

                # Add new documents to existing collection
                self.logger.info(
                    f"Adding {len(unique_texts)} new documents to existing collection"
                )
                existing_vectorstore.add_documents(unique_texts)
                return existing_vectorstore

            except Exception:
                # Collection doesn't exist, create new one
                self.logger.info(
                    f"Creating new collection with {len(unique_texts)} documents"
                )
                return Chroma.from_documents(
                    documents=unique_texts,
                    embedding=self.embeddings,
                    client=self.client,
                    collection_name=COLLECTION_NAME,
                )

        except Exception as e:
            print(f"Error creating vector store: {str(e)}")
            return None

    def process_documents(self):
        """Main method to process all documents."""
        try:
            print("Loading documents...")
            documents = self.load_documents()

            if not documents:
                print("No documents to process")
                return None

            print(f"Loaded {len(documents)} documents")
            print("Splitting documents...")
            texts = self.split_documents(documents)

            if not texts:
                print("No text chunks created")
                return None

            print(f"Split into {len(texts)} chunks")
            print("Creating vector store with Ollama embeddings...")
            vectorstore = self.create_vector_store(texts)

            if vectorstore:
                print("Vector store created successfully!")
                return vectorstore
            else:
                print("Failed to create vector store")
                return None

        except Exception as e:
            print(f"Error in process_documents: {str(e)}")
            return None

    def query_documents(self, query_text: str, k: int = 3):
        """Query the vector store for similar documents."""
        try:
            # Load the existing vector store
            vectorstore = Chroma(
                client=self.client,
                collection_name=COLLECTION_NAME,
                embedding_function=self.embeddings,
            )

            # Search for similar documents
            results = vectorstore.similarity_search_with_score(query_text, k=k)
            return results
        except Exception as e:
            print(f"Error querying documents: {str(e)}")
            return []


if __name__ == "__main__":
    try:
        # Configure logging
        import logging

        logging.basicConfig(
            level=os.getenv("LOG_LEVEL", "INFO"),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
        logger = logging.getLogger(__name__)

        # Initialize and process
        ingestion = DocumentIngestion()
        vectorstore = ingestion.process_documents()

        if vectorstore:
            # Example query
            print("\nTesting a query...")
            results = ingestion.query_documents("What are the main topics?")
            if results:
                for doc, score in results:
                    print(f"\nScore: {score}")
                    print(f"Content: {doc.page_content[:200]}...")
            else:
                print("No results found")
    except Exception as e:
        print(f"Error in main: {str(e)}")
