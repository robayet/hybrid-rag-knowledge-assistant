#!/usr/bin/env python3
"""
File Q&A Script
Upload files to configurable LLM (Ollama/Gemini) and ask questions about their content.
This provides interactive question-answering capabilities for your documents.
Includes Confluence page downloading with configurable paths via environment variables.

Environment Variables:
- FILE_QA_INPUT_FOLDER: Input folder path (default: input_files)
- FILE_QA_TEMP_FOLDER: Temporary download folder (default: temp_download)
- FILE_QA_URLS_FILE: URLs file path (default: urls.txt)
- FILE_QA_LLM_PROVIDER: Choose 'ollama' or 'gemini' for file Q&A (required, independent from RAG)
- FILE_QA_MODEL_OLLAMA/FILE_QA_MODEL_GEMINI: Specific models for file Q&A
"""

import logging
import os
import re
import sys
from typing import Any, Dict, List, Optional

import ollama
import pytesseract
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from PIL import Image

from confluence_downloader import ConfluenceDownloader
from pdf_processor import PDFProcessor

# LLM providers
try:
    import google.generativeai as genai

    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False


def setup_logging():
    """Setup basic logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


class LLMClient:
    """Configurable LLM client supporting Ollama and Gemini."""

    def __init__(
        self, provider: Optional[str] = None, model_name: Optional[str] = None
    ):
        """Initialize LLM client based on environment configuration or explicit overrides."""
        load_dotenv()
        # Use explicit provider or FILE_QA specific provider (independent configuration)
        self.provider = (
            provider or os.getenv("FILE_QA_LLM_PROVIDER", "ollama")
        ).lower()

        if self.provider == "gemini":
            if not HAS_GEMINI:
                raise ImportError(
                    "google-generativeai package not installed. Run: pip install google-generativeai"
                )

            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not found in environment variables")

            genai.configure(api_key=api_key)
            # Use explicit model, specific File QA model, or fall back to general Gemini model
            self.model_name = (
                model_name
                or os.getenv("FILE_QA_MODEL_GEMINI")
                or os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
            )
            self.model = genai.GenerativeModel(self.model_name)

        elif self.provider == "ollama":
            # Use explicit model, specific File QA model, or fall back to general Ollama model
            self.model_name = (
                model_name
                or os.getenv("FILE_QA_MODEL_OLLAMA")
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


def get_local_file_paths(folder_path: str) -> list:
    """Return a list of all supported file paths in the given folder and its subdirectories recursively."""
    supported_exts = (".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".txt", ".md")
    file_paths = []

    if not os.path.isdir(folder_path):
        print(f"Error: {folder_path} is not a directory")
        return file_paths

    # Use os.walk to recursively traverse all subdirectories
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(supported_exts):
                full_path = os.path.join(root, file)
                file_paths.append(full_path)

    return file_paths


def download_confluence_content(
    urls: List[str], config: dict, input_folder: str
) -> List[str]:
    """Download Confluence content (pages, child pages, spaces) as PDFs to the input_files folder."""
    if not urls:
        return []

    print(f"\n📥 Downloading Confluence content to {input_folder}...")

    # Initialize downloader with a temporary output directory
    temp_output = config.get("temp_download_folder", "temp_download")
    # Convert relative path to absolute path
    if not os.path.isabs(temp_output):
        temp_output = os.path.join(os.path.dirname(__file__), temp_output)

    downloader = ConfluenceDownloader(
        confluence_url=config["confluence_url"],
        username=config["confluence_username"],
        api_token=config["confluence_api_token"],
        output_dir=temp_output,
    )

    downloaded_files = []

    for i, url in enumerate(urls, 1):
        try:
            print(f"\nProcessing URL {i}/{len(urls)}: {url}")

            # Parse URL configuration (reuse logic from confluence_downloader)
            base_url, include_children, download_space = _parse_url_config(url)

            print(f"  📄 Base URL: {base_url}")
            print(f"  👶 Include children: {include_children}")
            print(f"  🌐 Download space: {download_space}")

            # Download the content based on URL configuration
            if download_space:
                # Handle space download
                pdf_files = downloader.download_space(base_url)
            else:
                # Handle page download with proper children parameter
                # Use True as default if no explicit configuration is found
                final_include_children = (
                    include_children if include_children is not None else True
                )
                print(
                    f"  🔄 Downloading {'page + children' if final_include_children else 'single page'}"
                )
                pdf_files = downloader.download_page(
                    base_url, include_children=final_include_children
                )

            print(f"  📋 Downloaded {len(pdf_files) if pdf_files else 0} files")

            if pdf_files:
                import shutil

                for pdf_path in pdf_files:
                    try:
                        # Get just the filename from the path
                        if os.path.isfile(pdf_path):
                            filename = os.path.basename(pdf_path)
                            new_path = os.path.join(input_folder, filename)

                            # Copy the file to input_files (don't move, to preserve structure)
                            shutil.copy2(pdf_path, new_path)
                            downloaded_files.append(new_path)
                            print(f"    ✓ Copied: {filename}")
                        else:
                            print(f"    ⚠️  File not found: {pdf_path}")
                    except Exception as file_error:
                        print(f"    ✗ Error copying {pdf_path}: {file_error}")
            else:
                print(f"  ✗ No files downloaded from: {url}")

        except Exception as e:
            print(f"  ✗ Error processing {url}: {e}")
            import traceback

            print(f"  Details: {traceback.format_exc()}")

    # Cleanup temp directory
    try:
        import shutil

        if os.path.exists(temp_output):
            shutil.rmtree(temp_output)
    except:
        pass

    downloader.close()
    print(f"\n📁 Total files ready for Q&A: {len(downloaded_files)}")
    return downloaded_files


def _parse_url_config(url: str) -> tuple[str, Optional[bool], bool]:
    """Parse URL and extract configuration for child pages and space download.

    Reused from confluence_downloader.py for consistency.

    Args:
        url: URL with optional configuration (e.g., "url|children=true,space=false")

    Returns:
        tuple: (base_url, include_children, download_space)
    """
    parts = url.split("|")
    base_url = parts[0].strip()
    include_children = None  # None means no explicit config, use default
    download_space = False

    if len(parts) > 1:
        config = parts[1].strip().lower()
        configs = config.split(",")
        for cfg in configs:
            cfg = cfg.strip()
            if cfg == "children=true":
                include_children = True
            elif cfg == "children=false":
                include_children = False
            elif cfg == "space=true":
                download_space = True

    return base_url, include_children, download_space


def extract_text_from_file(file_path: str, pdf_processor: PDFProcessor) -> str:
    """Extract text from a file based on its extension using unified processor."""
    ext = file_path.lower().split(".")[-1]

    if ext == "pdf":
        # Use unified processor for PDF extraction and cleaning
        return pdf_processor.process_file_for_qa(file_path)

    elif ext in ["png", "jpg", "jpeg", "bmp", "tiff"]:
        try:
            img = Image.open(file_path)
            text = pytesseract.image_to_string(img)
            return pdf_processor.clean_text(text.strip())
        except Exception as e:
            print(f"OCR failed for {file_path}: {e}")
            return ""

    elif ext in ["txt", "md"]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read().strip()
                return pdf_processor.clean_text(text)
        except Exception as e:
            print(f"Text file read failed for {file_path}: {e}")
            return ""

    else:
        print(f"Unsupported file type: {file_path}")
        return ""


def create_context_from_files(
    file_paths: List[str], pdf_processor: PDFProcessor
) -> str:
    """Create context from multiple files for Q&A using unified processor."""
    if not file_paths:
        return ""

    context_parts = []

    for file_path in file_paths:
        text = extract_text_from_file(file_path, pdf_processor)
        if text:
            filename = os.path.basename(file_path)
            # Use unified processor for text chunking if text is very long
            if len(text) > 10000:  # Split very long documents
                chunks = pdf_processor.split_text_into_chunks(
                    text, max_chunk_size=5000, overlap=200
                )
                for i, chunk in enumerate(
                    chunks[:3]
                ):  # Limit to first 3 chunks to avoid context overflow
                    context_parts.append(f"=== {filename} (Part {i+1}) ===\n{chunk}")
            else:
                context_parts.append(f"=== {filename} ===\n{text}")

    return "\n\n".join(context_parts)


def organize_qa_context(
    file_paths: List[str], pdf_processor: PDFProcessor
) -> Dict[str, Any]:
    """Organize files into a structured context for better Q&A."""
    context_data = {
        "files": {},  # Store file contents
        "spaces": {},  # Group files by space
        "hierarchy": {},  # Track parent-child relationships
    }

    for file_path in file_paths:
        text = extract_text_from_file(file_path, pdf_processor)
        if not text:
            continue

        filename = os.path.basename(file_path)
        context_data["files"][filename] = text

        # Try to extract space and hierarchy information from filename
        # Example filename format: SPACE_ParentPage_ChildPage.pdf
        parts = filename.replace(".pdf", "").split("_")

        if len(parts) > 1:
            space_key = parts[0]
            if space_key not in context_data["spaces"]:
                context_data["spaces"][space_key] = []
            context_data["spaces"][space_key].append(filename)

            # Track hierarchy if it exists
            if len(parts) > 2:
                parent = f"{space_key}_{parts[1]}.pdf"
                if parent not in context_data["hierarchy"]:
                    context_data["hierarchy"][parent] = []
                context_data["hierarchy"][parent].append(filename)

    return context_data


def format_answer(answer: str) -> str:
    """Format the answer with proper markdown and styling."""
    # Add horizontal line before the answer
    formatted = "\n" + "─" * 80 + "\n"

    # Format document references to be bold and blue
    answer = re.sub(r"\[([^\]]+)\]", r"**[\1]**", answer)

    # Format bullet points for better readability
    lines = answer.split("\n")
    formatted_lines = []
    for line in lines:
        if line.strip().startswith("•") or line.strip().startswith("-"):
            # Ensure proper spacing for bullet points
            formatted_lines.append("\n" + line.strip())
        else:
            formatted_lines.append(line)

    formatted += "\n".join(formatted_lines)

    # Add horizontal line after the answer
    formatted += "\n" + "─" * 80

    return formatted


def _strip_answer_borders(text: str) -> str:
    """Remove decorative border lines from formatted answers before adding to prompt history."""
    lines = [
        line for line in text.splitlines() if set(line.strip()) != {"─"}
    ]
    return "\n".join(lines).strip()


def format_conversation_history(
    conversation_history: Optional[List[Dict[str, str]]],
    max_turns: int = 10,
    max_chars: int = 4000,
) -> str:
    """Format recent conversation turns into a compact prompt section."""
    if not conversation_history or max_turns <= 0:
        return ""

    recent_turns = conversation_history[-max_turns:]
    formatted_turns = []
    total_chars = 0

    # Walk newest-to-oldest so we prioritize the most recent turns within max_chars
    for turn in reversed(recent_turns):
        if "question" in turn and "answer" in turn:
            q_text = str(turn.get("question", "")).strip()
            a_text = _strip_answer_borders(str(turn.get("answer", "")))
            if len(a_text) > 1000:
                a_text = a_text[:1000] + "..."
            block = f"User: {q_text}\nAssistant: {a_text}"
        elif "role" in turn and "content" in turn:
            role = str(turn.get("role", "user")).capitalize()
            content = _strip_answer_borders(str(turn.get("content", "")))
            if len(content) > 1000:
                content = content[:1000] + "..."
            block = f"{role}: {content}"
        else:
            continue

        if total_chars + len(block) > max_chars and formatted_turns:
            break

        formatted_turns.append(block)
        total_chars += len(block) + 2

    formatted_turns.reverse()
    return "\n\n".join(formatted_turns)


def ask_question(
    context_data: Any,
    question: str,
    llm_client: Optional[LLMClient] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    max_history_turns: int = 10,
) -> str:
    """Ask a question about the document context using configurable LLM (Ollama or Gemini).

    Supports multi-turn conversations when conversation_history is provided.
    """
    try:
        # Prepare the context string (supports structured dict or legacy plain string)
        if isinstance(context_data, str):
            full_context = context_data
        else:
            question_lower = question.lower()
            documents_to_include = {}

            # Handle space-specific questions
            if "in space" in question_lower or "from space" in question_lower:
                for space_key in context_data.get("spaces", {}):
                    if space_key.lower() in question_lower:
                        for filename in context_data["spaces"][space_key]:
                            if filename in context_data.get("files", {}):
                                documents_to_include[filename] = context_data["files"][
                                    filename
                                ]

            # Handle hierarchy-specific questions
            elif "child pages" in question_lower or "parent page" in question_lower:
                for parent, children in context_data.get("hierarchy", {}).items():
                    if parent in context_data.get("files", {}):
                        documents_to_include[parent] = context_data["files"][parent]
                    for child in children:
                        if child in context_data.get("files", {}):
                            documents_to_include[child] = context_data["files"][child]

            # Default / fallback: include all documents
            if not documents_to_include:
                documents_to_include = context_data.get("files", {})

            # Prepare the context string with document boundaries
            context_parts = []
            for filename, content in documents_to_include.items():
                # Truncate very long documents to avoid context length issues
                if len(content) > 3000:
                    content = content[:3000] + "\n[Content truncated...]"
                context_parts.append(f"=== Document: {filename} ===\n{content}")

            full_context = "\n\n".join(context_parts)

        # Format optional multi-turn conversation history
        history_text = format_conversation_history(
            conversation_history, max_turns=max_history_turns
        )
        history_section = (
            f"\nConversation History (use this to resolve follow-up questions and references):\n{history_text}\n"
            if history_text
            else ""
        )

        # Create the prompt with clear instructions for formatting
        prompt = f"""Answer this question based on the provided documents: {question}

Context is provided below with clear document boundaries. Each document starts with "=== Document: filename ===".

IMPORTANT INSTRUCTIONS:
1. Structure your answer in a clear, readable format
2. Use markdown formatting:
   - Use bullet points (•) for listing multiple items
   - Use bold text for important points
   - Use proper paragraphs with line breaks
3. When citing sources:
   - Use [filename] format
   - Place the citation right after the relevant information
4. Organize your answer with clear sections if needed
5. If information is not in the documents, clearly state that
6. Keep the answer focused and relevant to the question
7. If Conversation History is provided, use it to understand follow-up questions while staying grounded in the documents

FORMAT YOUR ANSWER LIKE THIS EXAMPLE:

Based on the available documents:

• Main point 1 from [document1.pdf], supported by additional details from [document2.pdf]

• Key finding about X shows... [document3.pdf]

Additional context from [document1.pdf] indicates...

Context:
{full_context}
{history_section}
Question: {question}

Answer:"""

        # Initialize LLM client if not provided
        if llm_client is None:
            llm_client = LLMClient()

        # Make a single LLM call using the configurable client
        response_text = llm_client.generate(
            prompt=prompt, temperature=0.1, top_p=0.9, top_k=40
        )

        # Format the response
        return format_answer(response_text)

    except Exception as e:
        return f"Error asking question: {e}"


def interactive_qa_mode(
    context_data: Dict[str, Any], llm_client: Optional[LLMClient] = None
):
    """Run interactive multi-turn Q&A chat mode."""
    if llm_client is None:
        llm_client = LLMClient()

    llm_info = llm_client.get_info()
    conversation_history: List[Dict[str, str]] = []
    max_history_turns = int(os.getenv("FILE_QA_MAX_HISTORY_TURNS", "10"))

    print("\n" + "═" * 80)
    print("📚 Interactive Document Q&A Chat".center(80))
    print("═" * 80)
    print(f"🔧 LLM Provider: {llm_info['provider'].upper()}")
    print(f"🤖 Model: {llm_info['model']}")
    if llm_info["base_url"]:
        print(f"🌐 Base URL: {llm_info['base_url']}")
    print(f"💬 Chat Memory: Enabled (last {max_history_turns} turns)")
    print("\nAvailable commands:")
    print("  • help     - Show example questions")
    print("  • history  - Show conversation history")
    print("  • clear    - Clear conversation memory")
    print("  • spaces   - List available Confluence spaces")
    print("  • files    - Show all loaded documents")
    print("  • tree     - Show document hierarchy")
    print("  • exit     - End the session")
    print("─" * 80)

    while True:
        try:
            question = input("\n💭 Question: ").strip()

            if not question:
                continue

            if question.lower() in ["quit", "exit", "q"]:
                print("\nThank you for using Document Q&A! 👋\n")
                break

            elif question.lower() == "help":
                print("\n📋 Example Questions:")
                print("  • What are the main topics discussed in space XYZ?")
                print(
                    "  • Summarize the key points from all security-related documents"
                )
                print(
                    "  • Compare the approaches described in the architecture documents"
                )
                print("  • What are the dependencies mentioned in the technical specs?")
                print("  • Find all references to authentication across documents")
                print("  • Follow-up example: 'Can you elaborate on the second point?'")
                continue

            elif question.lower() == "history":
                if not conversation_history:
                    print("\n💬 Conversation history is empty.")
                else:
                    print(
                        f"\n💬 Conversation History ({len(conversation_history)} turn(s)):"
                    )
                    for i, turn in enumerate(conversation_history, 1):
                        preview = _strip_answer_borders(turn["answer"])
                        if len(preview) > 160:
                            preview = preview[:160] + "..."
                        print(f"\n  [{i}] You: {turn['question']}")
                        print(f"      AI:  {preview}")
                continue

            elif question.lower() in ["clear", "reset"]:
                conversation_history.clear()
                print("\n🧹 Conversation memory cleared.")
                continue

            elif question.lower() in ["spaces", "list spaces"]:
                print("\n🌐 Available Spaces:")
                for space in context_data["spaces"]:
                    print(
                        f"  • {space} ({len(context_data['spaces'][space])} documents)"
                    )
                continue

            elif question.lower() in ["files", "list files"]:
                print("\n📄 Loaded Documents:")
                for filename in context_data["files"]:
                    print(f"  • {filename}")
                continue

            elif question.lower() in ["tree", "show tree", "hierarchy"]:
                print("\n📑 Document Hierarchy:")
                for parent, children in context_data["hierarchy"].items():
                    print(f"\n📁 {parent}")
                    for child in children:
                        print(f"  └─ 📄 {child}")
                continue

            print("\n🤔 Processing your question...")
            answer = ask_question(
                context_data,
                question,
                llm_client,
                conversation_history=conversation_history,
                max_history_turns=max_history_turns,
            )
            print(answer)

            if not answer.startswith("Error asking question:"):
                conversation_history.append({"question": question, "answer": answer})

        except KeyboardInterrupt:
            print("\n\nThank you for using Document Q&A! 👋\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


def load_config() -> dict:
    """Load configuration from environment variables."""
    load_dotenv()

    config = {
        "confluence_url": os.getenv("CONFLUENCE_URL"),
        "confluence_username": os.getenv("CONFLUENCE_USERNAME"),
        "confluence_api_token": os.getenv("CONFLUENCE_API_TOKEN"),
        # File and folder paths
        "input_folder": os.getenv("FILE_QA_INPUT_FOLDER", "input_files"),
        "temp_download_folder": os.getenv("FILE_QA_TEMP_FOLDER", "temp_download"),
        "urls_file": os.getenv("FILE_QA_URLS_FILE", "urls.txt"),
    }

    return config


def main():
    """Main function."""
    setup_logging()

    load_dotenv()

    # Initialize LLM client and show configuration
    try:
        llm_client = LLMClient()
        llm_info = llm_client.get_info()

        print("🚀 File Q&A with Confluence Download")
        print("=" * 50)
        print(f"🔧 LLM Provider: {llm_info['provider'].upper()}")
        print(f"🤖 Model: {llm_info['model']}")
        if llm_info["base_url"]:
            print(f"🌐 Base URL: {llm_info['base_url']}")
        print()

    except Exception as e:
        print(f"❌ Error initializing LLM client: {e}")
        print("Please check your .env configuration")
        return

    # Load configuration
    config = load_config()
    if not config:
        sys.exit(1)

    # Setup folders from environment configuration
    input_folder = config.get("input_folder", "input_files")
    # Convert relative path to absolute path
    if not os.path.isabs(input_folder):
        input_folder = os.path.join(os.path.dirname(__file__), input_folder)

    os.makedirs(input_folder, exist_ok=True)
    print(f"📂 Input folder: {input_folder}")

    # Initialize PDF processor
    pdf_processor = PDFProcessor()
    pdf_processor.text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )

    # Check for Confluence URLs in configured URLs file
    urls_file = config.get("urls_file", "urls.txt")
    # Convert relative path to absolute path
    if not os.path.isabs(urls_file):
        urls_file = os.path.join(os.path.dirname(__file__), urls_file)

    confluence_urls = []

    if os.path.exists(urls_file):
        print(f"📋 Reading URLs from: {urls_file}")
        with open(urls_file, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    confluence_urls.append(line)
    else:
        print(f"📋 URLs file not found: {urls_file}")

    # Download Confluence content if URLs are provided
    if confluence_urls:
        print(f"🔗 Found {len(confluence_urls)} Confluence URLs to process")
        downloaded_files = download_confluence_content(
            confluence_urls, config, input_folder
        )
        if not downloaded_files:
            print("No files were downloaded from Confluence.")
        else:
            print(
                f"✅ Successfully downloaded {len(downloaded_files)} files from Confluence"
            )
    else:
        print("🔗 No Confluence URLs found to download")

    # Get all file paths
    file_paths = get_local_file_paths(input_folder)

    if not file_paths:
        print("No files found to process.")
        sys.exit(1)

    # Organize context data
    context_data = organize_qa_context(file_paths, pdf_processor)

    # Check if a specific question was provided as argument
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(f"❓ Processing single question: {question}")
        answer = ask_question(context_data, question, llm_client)
        print(f"\n📝 Answer:\n{answer}")
    else:
        # Enter interactive mode
        print("🔄 No question provided - entering interactive Q&A mode...")
        interactive_qa_mode(context_data, llm_client)


if __name__ == "__main__":
    main()
