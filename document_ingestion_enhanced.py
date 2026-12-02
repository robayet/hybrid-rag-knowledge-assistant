#!/usr/bin/env python3
"""
Enhanced Document Ingestion with Advanced Environment Configuration
=================================================================

This enhanced version demonstrates advanced environment variable usage
for document ingestion with multiple input sources and configuration options.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

# Import existing components
from document_ingestion import DocumentIngestion


class EnhancedDocumentIngestion(DocumentIngestion):
    """Enhanced document ingestion with flexible environment configuration."""

    def __init__(self, custom_config: Optional[Dict[str, str]] = None):
        """Initialize with custom configuration or environment variables.

        Args:
            custom_config: Optional dictionary to override environment variables
        """
        # Load environment variables
        load_dotenv()

        # Get configuration from environment or custom config
        self.config = self._load_configuration(custom_config)

        # Initialize with configured paths
        super().__init__(
            input_folder=self.config["input_folder"],
            persist_directory=self.config["persist_directory"],
        )

        # Set collection name
        self.collection_name = self.config["collection_name"]

        # Configure PDF processor
        self.pdf_processor.text_splitter.chunk_size = int(self.config["chunk_size"])
        self.pdf_processor.text_splitter.chunk_overlap = int(
            self.config["chunk_overlap"]
        )

        print(f"📁 Input folder: {self.input_folder}")
        print(f"💾 Database: {self.persist_directory}")
        print(f"📚 Collection: {self.collection_name}")

    def _load_configuration(
        self, custom_config: Optional[Dict[str, str]] = None
    ) -> Dict[str, str]:
        """Load configuration from environment variables with custom overrides."""
        # Default configuration
        config = {
            "input_folder": os.getenv("INPUT_FOLDER", "input_files"),
            "persist_directory": os.getenv("PERSIST_DIRECTORY", "db"),
            "collection_name": os.getenv("COLLECTION_NAME", "document_collection"),
            "chunk_size": os.getenv("CHUNK_SIZE", "1000"),
            "chunk_overlap": os.getenv("CHUNK_OVERLAP", "200"),
            "log_level": os.getenv("LOG_LEVEL", "INFO"),
            # Additional configuration options
            "max_files": os.getenv("MAX_FILES_TO_PROCESS", "0"),  # 0 = unlimited
            "file_extensions": os.getenv(
                "ALLOWED_EXTENSIONS", ""
            ),  # empty = all supported
            "exclude_patterns": os.getenv(
                "EXCLUDE_PATTERNS", ""
            ),  # patterns to exclude
            "recursive_scan": os.getenv(
                "RECURSIVE_SCAN", "true"
            ),  # scan subdirectories
        }

        # Override with custom config if provided
        if custom_config:
            config.update(custom_config)

        return config

    def load_documents_with_filters(self) -> List:
        """Load documents with advanced filtering based on configuration."""
        documents = []
        files_processed = 0
        max_files = int(self.config["max_files"])

        # Parse allowed extensions
        allowed_extensions = []
        if self.config["file_extensions"]:
            allowed_extensions = [
                ext.strip().lower() for ext in self.config["file_extensions"].split(",")
            ]

        # Parse exclude patterns
        exclude_patterns = []
        if self.config["exclude_patterns"]:
            exclude_patterns = [
                pattern.strip()
                for pattern in self.config["exclude_patterns"].split(",")
            ]

        # Scan directory
        scan_function = (
            os.walk
            if self.config["recursive_scan"].lower() == "true"
            else self._scan_single_directory
        )

        for root, _, files in scan_function(self.input_folder):
            for file in files:
                # Check max files limit
                if max_files > 0 and files_processed >= max_files:
                    self.logger.info(f"Reached maximum files limit: {max_files}")
                    break

                file_path = os.path.join(root, file)

                # Apply filters
                if not self._should_process_file(
                    file_path, allowed_extensions, exclude_patterns
                ):
                    continue

                try:
                    self.logger.info(f"Loading file: {file_path}")
                    file_documents = self.pdf_processor.process_file_for_ingestion(
                        file_path
                    )

                    if file_documents:
                        documents.extend(file_documents)
                        files_processed += 1
                        self.logger.debug(
                            f"Successfully loaded {len(file_documents)} chunks from {file_path}"
                        )
                    else:
                        self.logger.warning(f"No content extracted from {file_path}")

                except Exception as e:
                    self.logger.error(f"Error loading {file_path}: {str(e)}")

        self.logger.info(
            f"Processed {files_processed} files, loaded {len(documents)} document chunks"
        )
        return documents

    def _scan_single_directory(self, directory: str):
        """Scan only the specified directory (not recursive)."""
        try:
            files = os.listdir(directory)
            yield directory, [], files
        except OSError as e:
            self.logger.error(f"Error scanning directory {directory}: {e}")

    def _should_process_file(
        self, file_path: str, allowed_extensions: List[str], exclude_patterns: List[str]
    ) -> bool:
        """Check if a file should be processed based on filters."""
        filename = os.path.basename(file_path)
        file_ext = Path(file_path).suffix.lower()

        # Check allowed extensions
        if allowed_extensions and file_ext not in allowed_extensions:
            return False

        # Check exclude patterns
        for pattern in exclude_patterns:
            if pattern in filename:
                self.logger.debug(
                    f"Excluding file {filename} (matches pattern: {pattern})"
                )
                return False

        return True


def demonstrate_configurations():
    """Demonstrate different configuration scenarios."""
    print("🔧 Enhanced Document Ingestion Configuration Examples")
    print("=" * 60)

    # Example 1: Default configuration (from .env)
    print("\n1️⃣ Default Configuration (from .env file)")
    EnhancedDocumentIngestion()

    # Example 2: Custom input folder
    print("\n2️⃣ Custom Input Folder")
    custom_config = {"input_folder": "input_files/jira_output"}
    EnhancedDocumentIngestion(custom_config)

    # Example 3: Multiple configurations
    print("\n3️⃣ Advanced Filtering Configuration")
    advanced_config = {
        "input_folder": "input_files",
        "max_files": "50",
        "file_extensions": ".txt,.pdf,.md",
        "exclude_patterns": "temp,backup",
        "recursive_scan": "false",
    }
    EnhancedDocumentIngestion(advanced_config)


def main():
    """Main function with command line options."""
    parser = argparse.ArgumentParser(
        description="Enhanced Document Ingestion with Environment Configuration"
    )
    parser.add_argument(
        "--input-folder", help="Override INPUT_FOLDER environment variable"
    )
    parser.add_argument(
        "--db-folder", help="Override PERSIST_DIRECTORY environment variable"
    )
    parser.add_argument(
        "--collection", help="Override COLLECTION_NAME environment variable"
    )
    parser.add_argument("--max-files", type=int, help="Maximum files to process")
    parser.add_argument(
        "--extensions",
        help="Comma-separated list of allowed extensions (e.g., .txt,.pdf)",
    )
    parser.add_argument("--exclude", help="Comma-separated list of exclude patterns")
    parser.add_argument(
        "--no-recursive", action="store_true", help="Don't scan subdirectories"
    )
    parser.add_argument(
        "--demo", action="store_true", help="Show configuration examples"
    )

    args = parser.parse_args()

    if args.demo:
        demonstrate_configurations()
        return

    # Build custom configuration from command line args
    custom_config = {}
    if args.input_folder:
        custom_config["input_folder"] = args.input_folder
    if args.db_folder:
        custom_config["persist_directory"] = args.db_folder
    if args.collection:
        custom_config["collection_name"] = args.collection
    if args.max_files:
        custom_config["max_files"] = str(args.max_files)
    if args.extensions:
        custom_config["file_extensions"] = args.extensions
    if args.exclude:
        custom_config["exclude_patterns"] = args.exclude
    if args.no_recursive:
        custom_config["recursive_scan"] = "false"

    # Initialize and process
    print("🚀 Starting Enhanced Document Ingestion")
    print("=" * 50)

    ingestion = EnhancedDocumentIngestion(custom_config if custom_config else None)

    # Process documents with filters
    documents = ingestion.load_documents_with_filters()

    if documents:
        print(f"\n📄 Processing {len(documents)} document chunks...")
        vectorstore = ingestion.process_documents()

        if vectorstore:
            print("✅ Vector store created successfully!")

            # Test query
            test_query = input(
                "\n🔍 Enter a test query (or press Enter to skip): "
            ).strip()
            if test_query:
                results = ingestion.query_documents(test_query, k=3)
                if results:
                    print(f"\n📝 Found {len(results)} relevant documents:")
                    for i, (doc, score) in enumerate(results, 1):
                        print(f"\n{i}. Score: {score:.3f}")
                        print(f"   Source: {doc.metadata.get('source', 'Unknown')}")
                        print(f"   Content: {doc.page_content[:150]}...")
        else:
            print("❌ Failed to create vector store")
    else:
        print("❌ No documents found to process")


if __name__ == "__main__":
    main()
