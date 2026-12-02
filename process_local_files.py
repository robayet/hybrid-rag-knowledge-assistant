#!/usr/bin/env python3
"""
Simplified script to process only local files from input_files folder.
This script doesn't require Confluence URLs and focuses on local file processing.
"""

import logging
import os

import pytesseract
from dotenv import load_dotenv
from PIL import Image

from pdf_processor import PDFProcessor
from summarizer import Summarizer


def setup_logging():
    """Setup basic logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


def get_local_file_paths(folder_path: str) -> list:
    """Return a list of all supported file paths in the given folder."""
    supported_exts = (".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".txt", ".md")
    file_paths = []

    if not os.path.isdir(folder_path):
        print(f"Error: {folder_path} is not a directory")
        return file_paths

    for entry in os.listdir(folder_path):
        if entry.lower().endswith(supported_exts):
            file_paths.append(os.path.join(folder_path, entry))

    return file_paths


def extract_text_from_file(file_path: str, pdf_processor: PDFProcessor) -> str:
    """Extract text from a file based on its extension."""
    ext = file_path.lower().split(".")[-1]

    if ext == "pdf":
        text = pdf_processor.extract_text_from_pdf(file_path)
        return pdf_processor.clean_text(text) if text else ""

    elif ext in ["png", "jpg", "jpeg", "bmp", "tiff"]:
        try:
            img = Image.open(file_path)
            text = pytesseract.image_to_string(img)
            return text.strip()
        except Exception as e:
            print(f"OCR failed for {file_path}: {e}")
            return ""

    elif ext in ["txt", "md"]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception as e:
            print(f"Text file read failed for {file_path}: {e}")
            return ""

    else:
        print(f"Unsupported file type: {file_path}")
        return ""


def main():
    """Main function to process local files and generate summary."""
    # Load environment variables
    load_dotenv()

    # Setup logging
    logger = setup_logging()

    # Configuration
    input_folder = "input_files"
    output_dir = "./output"
    model = os.getenv("OLLAMA_MODEL", "deepseek-r1:latest")
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    max_length = int(os.getenv("MAX_SUMMARY_LENGTH", "300"))

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("LOCAL FILE PROCESSOR")
    print("=" * 60)

    # Get all supported files from input_files folder
    file_paths = get_local_file_paths(input_folder)

    if not file_paths:
        print(f"No supported files found in {input_folder} folder")
        print("Supported file types: PDF, PNG, JPG, JPEG, BMP, TIFF, TXT, MD")
        print("\nPlease add some files to the input_files folder and try again.")
        return

    print(f"Found {len(file_paths)} file(s) to process:")
    for file_path in file_paths:
        print(f"  - {os.path.basename(file_path)}")

    print("\n" + "=" * 60)
    print("PROCESSING FILES")
    print("=" * 60)

    # Initialize components
    pdf_processor = PDFProcessor()
    summarizer = Summarizer(model=model, base_url=ollama_base_url)

    # Check if Ollama model is available
    if not summarizer.check_model_availability():
        print(f"Error: Model '{model}' is not available.")
        print(f"Please pull it first: ollama pull {model}")
        return

    # Process each file
    all_texts = []
    for file_path in file_paths:
        logger.info(f"Processing local file: {file_path}")
        text = extract_text_from_file(file_path, pdf_processor)
        if text:
            all_texts.append(text)
            print(
                f"✓ Extracted {len(text)} characters from {os.path.basename(file_path)}"
            )
        else:
            print(f"✗ Failed to extract text from {os.path.basename(file_path)}")

    if not all_texts:
        print("No text was extracted from any files.")
        return

    print(f"\nTotal text extracted: {sum(len(text) for text in all_texts)} characters")

    # Combine all texts and generate summary
    print("\n" + "=" * 60)
    print("GENERATING SUMMARY")
    print("=" * 60)

    combined_text = "\n\n".join(all_texts)
    chunks = pdf_processor.split_text_into_chunks(combined_text)

    logger.info("Generating summary using local files only")
    summary = summarizer.summarize_chunks(
        chunks, max_length=max_length, style="concise"
    )

    if not summary:
        print("Failed to generate summary")
        return

    # Save summary
    summary_path = os.path.join(output_dir, "local_files_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("SUMMARY OF LOCAL FILES\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Files processed: {len(file_paths)}\n")
        f.write(f"Total text length: {len(combined_text)} characters\n")
        f.write(f"Summary length: {len(summary)} characters\n\n")
        f.write("SUMMARY:\n")
        f.write("-" * 20 + "\n")
        f.write(summary + "\n\n")
        f.write("PROCESSED FILES:\n")
        f.write("-" * 20 + "\n")
        for file_path in file_paths:
            f.write(f"- {os.path.basename(file_path)}\n")

    print(f"Summary saved to: {summary_path}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(summary)
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
