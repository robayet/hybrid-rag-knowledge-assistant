import os
import pprint

import chromadb
from dotenv import load_dotenv

from document_ingestion import DocumentIngestion, OllamaEmbeddings

# Load environment variables
load_dotenv()

# Get collection name from env
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "document_collection")
PERSIST_DIRECTORY = os.getenv("PERSIST_DIRECTORY", "db")


def test_document_ingestion_chroma():
    """Test the document ingestion ChromaDB with comprehensive queries."""

    print("🔍 Testing Document Ingestion ChromaDB")
    print("=" * 50)

    try:
        # Initialize document ingestion
        ingestion = DocumentIngestion()

        # Test 1: Check if vector store exists and has data
        print("\n📊 1. Checking ChromaDB Collection Status")
        print("-" * 30)

        try:
            # Get collection info
            collection = ingestion.client.get_collection(COLLECTION_NAME)
            count = collection.count()
            print(f"✅ Collection exists with {count} documents")

            if count == 0:
                print("⚠️  No documents found. Run document ingestion first!")
                return

        except Exception as e:
            print(f"❌ Collection not found: {e}")
            print("💡 Run document_ingestion.py first to create the collection")
            return

        # Test 2: Sample queries with different topics
        test_queries = [
            "What are the main topics discussed?",
            "What is the documentation about?",
            "Are there any technical requirements?",
            "What are the key features mentioned?",
            "Is there any configuration information?",
            "What are the implementation details?",
        ]

        print(f"\n🔎 2. Testing {len(test_queries)} Sample Queries")
        print("-" * 40)

        for i, query in enumerate(test_queries, 1):
            print(f"\n📋 Query {i}: '{query}'")
            print("🔍 Results:")

            try:
                results = ingestion.query_documents(query, k=3)

                if results:
                    for j, (doc, score) in enumerate(results, 1):
                        print(f"  {j}. Score: {score:.4f}")
                        # Extract source file if available
                        source = getattr(doc, "metadata", {}).get("source", "Unknown")
                        if source:
                            source = os.path.basename(source)
                            print(f"     Source: {source}")

                        # Show content preview
                        content_preview = doc.page_content[:200].replace("\n", " ")
                        print(f"     Content: {content_preview}...")
                        print()
                else:
                    print("  ❌ No results found")

            except Exception as e:
                print(f"  ❌ Error querying: {e}")

        # Test 3: Collection statistics
        print("\n📈 3. Collection Statistics")
        print("-" * 25)

        try:
            # Get all documents to analyze
            all_results = collection.get()

            if all_results and "metadatas" in all_results:
                # Count documents by source
                sources = {}
                for metadata in all_results["metadatas"]:
                    if metadata and "source" in metadata:
                        source = os.path.basename(metadata["source"])
                        sources[source] = sources.get(source, 0) + 1

                print("📄 Documents by source file:")
                for source, count in sorted(sources.items()):
                    print(f"  • {source}: {count} chunks")

                print(f"\n📊 Total chunks: {len(all_results['ids'])}")
                print(f"📁 Total source files: {len(sources)}")

        except Exception as e:
            print(f"❌ Error getting statistics: {e}")

        # Test 4: Direct ChromaDB query test
        print("\n🔧 4. Direct ChromaDB Query Test")
        print("-" * 30)

        try:
            # Initialize embeddings for direct query
            embeddings = OllamaEmbeddings()
            test_embedding = embeddings.embed_query("test query")

            direct_results = collection.query(
                query_embeddings=[test_embedding], n_results=2
            )

            print(f"✅ Direct query successful")
            print(f"📊 Found {len(direct_results['ids'][0])} results")

        except Exception as e:
            print(f"❌ Direct query failed: {e}")

        print("\n✅ ChromaDB Testing Complete!")
        print("=" * 50)

    except Exception as e:
        print(f"❌ Fatal error during testing: {e}")


def test_basic_chroma():
    """Test basic ChromaDB functionality (original test)."""

    print("\n🧪 Testing Basic ChromaDB Functionality")
    print("=" * 40)

    try:
        chroma_client = chromadb.Client()

        # Create a test collection
        collection = chroma_client.create_collection(name="test_collection")

        collection.add(
            ids=["id1", "id2", "id3"],
            documents=[
                "This is a document about pineapple and tropical fruits",
                "This is a document about oranges and citrus fruits",
                "This document discusses apples and temperate climate fruits",
            ],
        )

        results = collection.query(
            query_texts=["Tell me about tropical fruits"], n_results=3
        )

        print("🔍 Query: 'Tell me about tropical fruits'")
        print("📋 Results:")
        pprint.pprint(results)

        # Clean up
        chroma_client.delete_collection(name="test_collection")
        print("✅ Basic ChromaDB test completed successfully!")

    except Exception as e:
        print(f"❌ Basic ChromaDB test failed: {e}")


def clear_collection():
    """Clear all documents from the collection without deleting the collection."""
    try:
        print(f"🗑️  Clearing collection: '{COLLECTION_NAME}'")
        print("-" * 40)

        # Initialize document ingestion to get client
        ingestion = DocumentIngestion()

        try:
            # Get the collection
            collection = ingestion.client.get_collection(COLLECTION_NAME)

            # Get current count
            current_count = collection.count()
            print(f"📊 Current documents in collection: {current_count}")

            if current_count == 0:
                print("✅ Collection is already empty!")
                return True

            # Get all document IDs
            all_docs = collection.get()
            if all_docs and "ids" in all_docs and all_docs["ids"]:
                # Delete all documents
                collection.delete(ids=all_docs["ids"])

                # Verify deletion
                new_count = collection.count()
                print(f"🧹 Cleared {current_count - new_count} documents")
                print(f"📊 Remaining documents: {new_count}")

                if new_count == 0:
                    print("✅ Collection cleared successfully!")
                    return True
                else:
                    print("⚠️  Some documents may still remain")
                    return False
            else:
                print("✅ Collection is empty!")
                return True

        except Exception as e:
            print(f"❌ Collection '{COLLECTION_NAME}' not found: {e}")
            return False

    except Exception as e:
        print(f"❌ Error clearing collection: {e}")
        return False


def remove_collection():
    """Completely remove/delete the collection."""
    try:
        print(f"🗂️  Removing collection: '{COLLECTION_NAME}'")
        print("-" * 40)

        # Initialize document ingestion to get client
        ingestion = DocumentIngestion()

        try:
            # Check if collection exists first
            collection = ingestion.client.get_collection(COLLECTION_NAME)
            current_count = collection.count()
            print(f"📊 Collection contains {current_count} documents")

            # Delete the entire collection
            ingestion.client.delete_collection(COLLECTION_NAME)
            print(f"🗑️  Collection '{COLLECTION_NAME}' has been completely removed")

            # Verify deletion
            try:
                ingestion.client.get_collection(COLLECTION_NAME)
                print("⚠️  Collection still exists after deletion attempt")
                return False
            except Exception:
                print("✅ Collection successfully removed!")
                return True

        except Exception as e:
            print(f"❌ Collection '{COLLECTION_NAME}' not found: {e}")
            return False

    except Exception as e:
        print(f"❌ Error removing collection: {e}")
        return False


def list_collections():
    """List all available collections."""
    try:
        print("📋 Listing all collections")
        print("-" * 30)

        # Initialize document ingestion to get client
        ingestion = DocumentIngestion()

        # List all collections
        collections = ingestion.client.list_collections()

        if collections:
            print(f"📁 Found {len(collections)} collection(s):")
            for i, collection in enumerate(collections, 1):
                print(f"  {i}. {collection.name}")
                try:
                    count = collection.count()
                    print(f"     📊 Documents: {count}")
                except Exception:
                    print("     📊 Documents: Unable to count")
        else:
            print("📭 No collections found")

        return collections

    except Exception as e:
        print(f"❌ Error listing collections: {e}")
        return []


def get_collection_info():
    """Get detailed information about the current collection."""
    try:
        print(f"ℹ️  Collection Info: '{COLLECTION_NAME}'")
        print("-" * 40)

        # Initialize document ingestion to get client
        ingestion = DocumentIngestion()

        try:
            # Get the collection
            collection = ingestion.client.get_collection(COLLECTION_NAME)

            # Get basic info
            count = collection.count()
            print(f"📊 Total documents: {count}")

            if count > 0:
                # Get sample of documents to analyze
                sample_docs = collection.get(limit=min(count, 10))

                if sample_docs and "metadatas" in sample_docs:
                    # Count documents by source
                    sources = {}
                    for metadata in sample_docs["metadatas"]:
                        if metadata and "source" in metadata:
                            source = os.path.basename(metadata["source"])
                            sources[source] = sources.get(source, 0) + 1

                    print("📄 Sample source files (showing up to 10):")
                    for source, count in sorted(sources.items()):
                        print(f"  • {source}: {count} chunks")

                print(f"🔗 Collection name: {collection.name}")
                print(f"💾 Storage location: {PERSIST_DIRECTORY}")
            else:
                print("📭 Collection is empty")

            return True

        except Exception as e:
            print(f"❌ Collection '{COLLECTION_NAME}' not found: {e}")
            return False

    except Exception as e:
        print(f"❌ Error getting collection info: {e}")
        return False


def interactive_menu():
    """Interactive menu for collection management."""
    while True:
        print("\n" + "=" * 50)
        print("🗂️  ChromaDB Collection Management")
        print("=" * 50)
        print("1. 📋 List all collections")
        print("2. ℹ️  Get collection info")
        print("3. 🧹 Clear collection (remove all documents)")
        print("4. 🗑️  Remove collection completely")
        print("5. 🚪 Exit")
        print("-" * 50)

        choice = input("Enter your choice (1-5): ").strip()

        if choice == "1":
            list_collections()
        elif choice == "2":
            get_collection_info()
        elif choice == "3":
            confirm = input(
                f"⚠️  Are you sure you want to clear all documents from '{COLLECTION_NAME}'? (y/N): "
            )
            if confirm.lower() == "y":
                clear_collection()
            else:
                print("❌ Operation cancelled")
        elif choice == "4":
            confirm = input(
                f"⚠️  Are you sure you want to completely remove collection '{COLLECTION_NAME}'? (y/N): "
            )
            if confirm.lower() == "y":
                remove_collection()
            else:
                print("❌ Operation cancelled")
        elif choice == "5":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1-5.")


if __name__ == "__main__":
    # Show current configuration
    print(f"🔧 Configuration:")
    print(f"   Collection: {COLLECTION_NAME}")
    print(f"   Storage: {PERSIST_DIRECTORY}")

    # Start interactive menu
    interactive_menu()
