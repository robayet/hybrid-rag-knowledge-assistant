import logging
import os
from pathlib import Path
from typing import List, Optional

# LangChain imports only - simplified approach
try:
    from langchain.schema import Document
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.document_loaders import (
        PyPDFLoader,
        TextLoader,
        UnstructuredFileLoader,
    )

    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    raise ImportError(
        "LangChain is required for PDFProcessor. Install with: pip install langchain langchain-community"
    )


class PDFProcessor:
    """Unified document processing using LangChain."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

        if not LANGCHAIN_AVAILABLE:
            raise ImportError(
                "LangChain is required. Install with: pip install langchain langchain-community"
            )

        # Single text splitter configuration
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
            length_function=len,
        )

    def extract_text_from_pdf(self, pdf_path: str) -> Optional[str]:
        """Extract text content from a PDF file using LangChain."""
        try:
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

            if not documents:
                self.logger.warning(f"No documents loaded from PDF: {pdf_path}")
                return None

            # Combine all pages
            full_text = "\n\n".join([doc.page_content for doc in documents])
            self.logger.info(
                f"Successfully extracted {len(full_text)} characters from PDF"
            )

            return full_text

        except Exception as e:
            self.logger.error(f"Error processing PDF {pdf_path}: {e}")
            return None

    def load_document_with_metadata(self, file_path: str) -> List[Document]:
        """Load document with metadata using LangChain."""
        try:
            file_ext = Path(file_path).suffix.lower()

            if file_ext == ".pdf":
                loader = PyPDFLoader(file_path)
            elif file_ext in [".txt", ".md"]:
                loader = TextLoader(file_path)
            else:
                loader = UnstructuredFileLoader(file_path)

            documents = loader.load()
            self.logger.info(
                f"Loaded {len(documents)} document chunks from {file_path}"
            )
            return documents

        except Exception as e:
            self.logger.error(f"Error loading document {file_path}: {e}")
            return []

    def clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        if not text:
            return ""

        import re

        # Remove excessive whitespace
        text = re.sub(r"\s+", " ", text)

        # Remove page numbers and headers/footers
        text = re.sub(r"\b\d+\s*of\s*\d+\b", "", text)  # "Page X of Y"
        text = re.sub(r"\bPage\s+\d+\b", "", text)  # "Page X"

        # Remove common PDF artifacts
        text = re.sub(r"[^\w\s\.\,\!\?\;\:\-\(\)\[\]\{\}]", " ", text)

        # Normalize line breaks
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Remove excessive line breaks
        text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)

        return text.strip()

    def split_text_into_chunks(self, text: str, **kwargs) -> List[str]:
        """Split text into chunks using LangChain's text splitter."""
        # Create custom splitter if parameters provided
        if kwargs:
            chunk_size = kwargs.get("chunk_size", 1000)
            chunk_overlap = kwargs.get("chunk_overlap", 200)

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
            )
        else:
            splitter = self.text_splitter

        chunks = splitter.split_text(text)
        self.logger.info(f"Split text into {len(chunks)} chunks")
        return chunks

    def split_documents_into_chunks(
        self, documents: List[Document], **kwargs
    ) -> List[Document]:
        """Split LangChain documents into smaller chunks while preserving metadata."""
        # Create custom splitter if parameters provided
        if kwargs:
            chunk_size = kwargs.get("chunk_size", 1000)
            chunk_overlap = kwargs.get("chunk_overlap", 200)

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
            )
        else:
            splitter = self.text_splitter

        split_docs = splitter.split_documents(documents)
        self.logger.info(
            f"Split {len(documents)} documents into {len(split_docs)} chunks"
        )
        return split_docs

    def process_file_for_qa(self, file_path: str) -> str:
        """Process a file for Q&A system."""
        text = self.extract_text_from_pdf(file_path)
        if text:
            return self.clean_text(text)
        return ""

    def process_file_for_ingestion(self, file_path: str) -> List[Document]:
        """Process a file for vector store ingestion."""
        documents = self.load_document_with_metadata(file_path)
        if documents:
            return self.split_documents_into_chunks(documents)
        return []
