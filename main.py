#!/usr/bin/env python3
"""
Confluence PDF Summarizer
Downloads Confluence pages as PDF and summarizes them using local Ollama.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pytesseract
from dotenv import load_dotenv
from PIL import Image

from confluence_downloader import ConfluenceDownloader
from email_sender import EmailSender
from pdf_processor import PDFProcessor
from summarizer import Summarizer

# Import our modules
from utils import (
    ensure_directory,
    format_file_size,
    get_file_size,
    load_urls_from_file,
    setup_logging,
)


def load_config() -> dict:
    """Load configuration from environment variables."""
    load_dotenv()

    config = {
        "confluence_url": os.getenv("CONFLUENCE_URL"),
        "confluence_username": os.getenv("CONFLUENCE_USERNAME"),
        "confluence_api_token": os.getenv("CONFLUENCE_API_TOKEN"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "deepseek-r1:latest"),
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "output_dir": os.getenv("OUTPUT_DIR", "./output"),
        "max_summary_length": int(os.getenv("MAX_SUMMARY_LENGTH", "300")),
        # Email configuration
        "email_enabled": os.getenv("EMAIL_ENABLED", "false").lower() == "true",
        "email_smtp_server": os.getenv("EMAIL_SMTP_SERVER", "smtp.office365.com"),
        "email_smtp_port": int(os.getenv("EMAIL_SMTP_PORT", "587")),
        "email_username": os.getenv("EMAIL_USERNAME"),
        "email_password": os.getenv("EMAIL_PASSWORD"),
        "email_from": os.getenv("EMAIL_FROM"),
        "email_to": os.getenv("EMAIL_TO"),
        "email_subject_prefix": os.getenv(
            "EMAIL_SUBJECT_PREFIX", "Confluence Summary:"
        ),
    }

    return config


def validate_config(config: dict) -> bool:
    """Validate configuration."""
    required_fields = ["confluence_url", "confluence_username", "confluence_api_token"]

    for field in required_fields:
        if not config.get(field):
            print(f"Error: Missing required configuration '{field}'")
            print("Please set it in your .env file or environment variables")
            return False

    # Validate email configuration if enabled
    if config.get("email_enabled"):
        email_fields = ["email_username", "email_password", "email_from", "email_to"]
        for field in email_fields:
            if not config.get(field):
                print(f"Error: Email is enabled but missing '{field}' configuration")
                return False

    return True


def process_single_page(url: str, config: dict, args: argparse.Namespace) -> bool:
    """Process a single Confluence page."""
    logger = logging.getLogger(__name__)

    try:
        # Initialize components
        downloader = ConfluenceDownloader(
            confluence_url=config["confluence_url"],
            username=config["confluence_username"],
            api_token=config["confluence_api_token"],
            output_dir=args.output_dir,
        )

        pdf_processor = PDFProcessor()
        summarizer = Summarizer(model=args.model, base_url=config["ollama_base_url"])

        # Initialize email sender if enabled
        email_sender = None
        if config.get("email_enabled"):
            email_sender = EmailSender(
                smtp_server=config["email_smtp_server"],
                smtp_port=config["email_smtp_port"],
                username=config["email_username"],
                password=config["email_password"],
                from_email=config["email_from"],
                to_email=config["email_to"],
                subject_prefix=config["email_subject_prefix"],
            )

            # Test email connection
            if not email_sender.test_connection():
                logger.warning("Email connection test failed, continuing without email")
                email_sender = None

        # Check if Ollama model is available
        if not summarizer.check_model_availability():
            logger.error(
                f"Model '{args.model}' is not available. Please pull it first: ollama pull {args.model}"
            )
            return False

        # Download PDF
        logger.info(f"Downloading page: {url}")
        pdf_path = downloader.download_page_as_pdf(url)

        if not pdf_path:
            logger.error("Failed to download PDF")
            return False

        # Check PDF file size
        pdf_size = get_file_size(pdf_path)
        if pdf_size:
            logger.info(f"PDF downloaded: {format_file_size(pdf_size)}")

        # Extract text from PDF
        logger.info("Extracting text from PDF")
        text = pdf_processor.extract_text_from_pdf(pdf_path)

        if not text:
            logger.error("Failed to extract text from PDF")
            return False

        # Clean text
        text = pdf_processor.clean_text(text)
        logger.info(f"Extracted {len(text)} characters of text")

        # Split text into chunks if needed
        chunks = pdf_processor.split_text_into_chunks(text)
        logger.info(f"Split text into {len(chunks)} chunks")

        # Generate summary
        logger.info("Generating summary")
        summary = summarizer.summarize_chunks(
            chunks, max_length=args.max_length, style=args.style
        )

        if not summary:
            logger.error("Failed to generate summary")
            return False

        # Extract key points
        logger.info("Extracting key points")
        key_points = summarizer.extract_key_points(text, num_points=5)

        # Analyze sentiment
        logger.info("Analyzing sentiment")
        sentiment = summarizer.analyze_sentiment(text)

        # Save results
        page_title = Path(pdf_path).stem
        summary_path = os.path.join(args.output_dir, f"{page_title}_summary.txt")

        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"Page: {url}\n")
            f.write(f"Title: {page_title}\n")
            f.write("=" * 50 + "\n\n")

            f.write("SUMMARY:\n")
            f.write("-" * 20 + "\n")
            f.write(summary + "\n\n")

            if key_points:
                f.write("KEY POINTS:\n")
                f.write("-" * 20 + "\n")
                for i, point in enumerate(key_points, 1):
                    f.write(f"{i}. {point}\n")
                f.write("\n")

            if sentiment:
                f.write("SENTIMENT ANALYSIS:\n")
                f.write("-" * 20 + "\n")
                f.write(f"Sentiment: {sentiment.get('sentiment', 'unknown')}\n")
                f.write(f"Tone: {sentiment.get('tone', 'unknown')}\n")
                f.write(f"Confidence: {sentiment.get('confidence', 'unknown')}\n")
                f.write(f"Reasoning: {sentiment.get('reasoning', 'unknown')}\n\n")

            f.write("ORIGINAL TEXT LENGTH: " + str(len(text)) + " characters\n")
            f.write("SUMMARY LENGTH: " + str(len(summary)) + " characters\n")

        logger.info(f"Results saved to: {summary_path}")

        # Send email if enabled
        if email_sender:
            logger.info("Sending email summary")
            email_success = email_sender.send_summary_email(
                page_title=page_title,
                summary=summary,
                key_points=key_points,
                sentiment=sentiment,
                pdf_path=pdf_path if args.attach_pdf else None,
                original_url=url,
            )

            if email_success:
                logger.info("Email sent successfully")
            else:
                logger.error("Failed to send email")

        # Print summary to console
        print("\n" + "=" * 60)
        print(f"SUMMARY FOR: {page_title}")
        print("=" * 60)
        print(summary)
        print("\n" + "=" * 60)

        # Clean up
        downloader.close()

        return True

    except Exception as e:
        logger.error(f"Error processing page {url}: {e}")
        return False


def get_local_file_paths(folder_path: str) -> list:
    supported_exts = (".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".txt", ".md")
    file_paths = []
    if not os.path.isdir(folder_path):
        return file_paths
    for entry in os.listdir(folder_path):
        if entry.lower().endswith(supported_exts):
            file_paths.append(os.path.join(folder_path, entry))
    return file_paths


def process_local_files(file_paths: list, pdf_processor: PDFProcessor) -> list:
    texts = []
    for file_path in file_paths:
        logging.getLogger(__name__).info(f"Processing local file: {file_path}")
        text = extract_text_from_file(file_path, pdf_processor)
        if text:
            texts.append(text)
    return texts


def extract_text_from_file(file_path, pdf_processor):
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
            logging.getLogger(__name__).error(f"OCR failed for {file_path}: {e}")
            return ""
    elif ext in ["txt", "md"]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception as e:
            logging.getLogger(__name__).error(
                f"Text file read failed for {file_path}: {e}"
            )
            return ""
    else:
        logging.getLogger(__name__).warning(f"Unsupported file type: {file_path}")
        return ""


def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(
        description="Download Confluence pages as PDF and summarize them using Ollama, with optional local PDF upload."
    )

    parser.add_argument("--url", help="Single Confluence page URL to process")

    parser.add_argument(
        "--urls-file", help="File containing multiple URLs (one per line)"
    )

    parser.add_argument(
        "--model",
        default="deepseek-r1:latest",
        help="Ollama model to use for summarization (default: deepseek-r1:latest)",
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=300,
        help="Maximum summary length in words (default: 300)",
    )

    parser.add_argument(
        "--style",
        choices=["concise", "detailed", "bullet_points"],
        default="concise",
        help="Summary style (default: concise)",
    )

    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Output directory for PDFs and summaries (default: ./output)",
    )

    parser.add_argument(
        "--attach-pdf",
        action="store_true",
        help="Attach PDF to email (if email is enabled)",
    )

    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    parser.add_argument(
        "--local-pdf-folder",
        help="Path to a folder containing local PDF files to include in the summary.",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logging(log_level)

    # Load and validate configuration
    config = load_config()
    if not validate_config(config):
        sys.exit(1)

    # Ensure output directory exists
    ensure_directory(args.output_dir)

    # Validate input
    if not args.url and not args.urls_file:
        # Fallback to env variable
        env_url = os.getenv("CONFLUENCE_PAGE_URL")
        if env_url:
            urls = [env_url]
        else:
            print(
                "Error: Please provide --url, --urls-file, or set CONFLUENCE_PAGE_URL in .env"
            )
            sys.exit(1)

    if args.url and args.urls_file:
        print("Error: Please provide either --url or --urls-file, not both")
        sys.exit(1)

    # Get URLs to process
    urls = []
    if args.url:
        urls = [args.url]
    elif args.urls_file:
        try:
            urls = load_urls_from_file(args.urls_file)
        except Exception as e:
            logger.error(f"Error loading URLs from file: {e}")
            sys.exit(1)

    if not urls:
        logger.error("No URLs to process")
        sys.exit(1)

    logger.info(f"Processing {len(urls)} page(s)")

    # Gather local PDFs if specified
    local_pdf_paths = []
    if args.local_pdf_folder:
        local_pdf_paths = get_local_file_paths(args.local_pdf_folder)
        if not local_pdf_paths:
            logger.warning(
                f"No PDF files found in local folder: {args.local_pdf_folder}"
            )
        else:
            logger.info(
                f"Found {len(local_pdf_paths)} local PDF(s) in {args.local_pdf_folder}"
            )

    # Process Confluence URLs as before, collect their texts
    all_texts = []
    pdf_processor = PDFProcessor()
    # Process local PDFs first
    if local_pdf_paths:
        all_texts.extend(process_local_files(local_pdf_paths, pdf_processor))
    # Process Confluence URLs
    for i, url in enumerate(urls, 1):
        logger.info(f"Processing page {i}/{len(urls)}: {url}")
        # Use existing process_single_page, but modify to return text
        try:
            # Download and extract text, but don't summarize yet
            downloader = ConfluenceDownloader(
                confluence_url=config["confluence_url"],
                username=config["confluence_username"],
                api_token=config["confluence_api_token"],
                output_dir=args.output_dir,
            )
            pdf_path = downloader.download_page_as_pdf(url)
            if pdf_path:
                text = pdf_processor.extract_text_from_pdf(pdf_path)
                if text:
                    cleaned = pdf_processor.clean_text(text)
                    all_texts.append(cleaned)
            downloader.close()
        except Exception as e:
            logger.error(f"Error processing page {url}: {e}")
    if not all_texts:
        logger.error(
            "No text extracted from any source (local PDFs or Confluence pages)"
        )
        sys.exit(1)
    # Combine all texts and summarize
    combined_text = "\n\n".join(all_texts)
    chunks = pdf_processor.split_text_into_chunks(combined_text)
    summarizer = Summarizer(model=args.model, base_url=config["ollama_base_url"])
    logger.info("Generating combined summary for all sources")
    summary = summarizer.summarize_chunks(
        chunks, max_length=args.max_length, style=args.style
    )
    if not summary:
        logger.error("Failed to generate combined summary")
        sys.exit(1)
    # Save combined summary
    summary_path = os.path.join(args.output_dir, "combined_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("COMBINED SUMMARY OF LOCAL AND CONFLUENCE PDFs\n")
        f.write("=" * 50 + "\n\n")
        f.write(summary)
    logger.info(f"Combined summary saved to: {summary_path}")
    print("\n" + "=" * 60)
    print("COMBINED SUMMARY")
    print("=" * 60)
    print(summary)
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
