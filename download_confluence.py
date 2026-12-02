#!/usr/bin/env python3
"""
Simple Confluence Page Downloader
Uses the existing confluence_downloader.py to download Confluence pages as PDF files.
"""

import argparse
import os
import sys

from dotenv import load_dotenv

# Import the existing downloader
from confluence_downloader import ConfluenceDownloader
from utils import ensure_directory, load_urls_from_file, setup_logging


def main():
    """Main function to download Confluence pages."""
    parser = argparse.ArgumentParser(
        description="Download Confluence pages as PDF files using existing downloader"
    )

    parser.add_argument(
        "--url",
        help="Single Confluence page URL to download (can include |children=true/false)",
    )

    parser.add_argument(
        "--urls-file", help="File containing multiple URLs (one per line)"
    )

    parser.add_argument(
        "--output-dir",
        default="./output",
        help="Output directory for PDFs (default: ./output)",
    )

    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Load environment variables
    load_dotenv()

    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    logger = setup_logging(log_level)

    # Get configuration from environment
    confluence_url = os.getenv("CONFLUENCE_URL")
    confluence_username = os.getenv("CONFLUENCE_USERNAME")
    confluence_api_token = os.getenv("CONFLUENCE_API_TOKEN")

    # Validate configuration
    if not all([confluence_url, confluence_username, confluence_api_token]):
        print("Error: Missing required configuration")
        print("Please set the following in your .env file:")
        print("- CONFLUENCE_URL")
        print("- CONFLUENCE_USERNAME")
        print("- CONFLUENCE_API_TOKEN")
        sys.exit(1)

    # Ensure output directory exists
    ensure_directory(args.output_dir)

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
    else:
        # Fallback to env variable
        env_url = os.getenv("CONFLUENCE_PAGE_URL")
        if env_url:
            urls = [env_url]
        else:
            print(
                "Error: Please provide --url, --urls-file, or set CONFLUENCE_PAGE_URL in .env"
            )
            sys.exit(1)

    if not urls:
        logger.error("No URLs to process")
        sys.exit(1)

    logger.info(f"Processing {len(urls)} page(s)")

    # Initialize downloader (we already validated these are not None above)
    downloader = ConfluenceDownloader(
        confluence_url=confluence_url,  # type: ignore
        username=confluence_username,  # type: ignore
        api_token=confluence_api_token,  # type: ignore
        output_dir=args.output_dir,
    )

    try:
        # Download pages
        success_count = 0
        total_files = []

        for i, url in enumerate(urls, 1):
            logger.info(f"Processing page {i}/{len(urls)}: {url}")

            # Download page (and child pages if configured)
            downloaded_files = downloader.download_page(url)
            if downloaded_files:
                total_files.extend(downloaded_files)
                success_count += 1
                if len(downloaded_files) > 1:
                    logger.info(
                        f"✓ Downloaded main page and {len(downloaded_files)-1} child pages"
                    )
                else:
                    logger.info(
                        f"✓ Downloaded: {os.path.basename(downloaded_files[0])}"
                    )
            else:
                logger.error(f"✗ Failed to download: {url}")

        # Final summary
        logger.info(f"Download completed: {success_count}/{len(urls)} pages processed")
        logger.info(f"Total files downloaded: {len(total_files)}")

        if success_count == 0:
            logger.error("No pages were downloaded successfully")
            sys.exit(1)
        else:
            logger.info(f"Files saved to: {args.output_dir}")

    finally:
        # Clean up
        downloader.close()


if __name__ == "__main__":
    main()
