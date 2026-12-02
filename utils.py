import logging
import os
import re
from pathlib import Path
from typing import List, Optional
from urllib.parse import unquote, urlparse


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("confluence_summarizer.log"),
        ],
    )
    return logging.getLogger(__name__)


def ensure_directory(directory: str) -> None:
    """Ensure a directory exists, create if it doesn't."""
    Path(directory).mkdir(parents=True, exist_ok=True)


def sanitize_filename(filename: str) -> str:
    """Sanitize filename by removing invalid characters."""
    # Remove or replace invalid characters
    filename = re.sub(r'[<>:"/\\|?*]', "_", filename)
    # Remove leading/trailing spaces and dots
    filename = filename.strip(". ")
    # Limit length
    if len(filename) > 200:
        filename = filename[:200]
    return filename


def extract_page_title_from_url(url: str) -> str:
    """Extract page title from Confluence URL."""
    try:
        parsed = urlparse(url)
        path_parts = parsed.path.split("/")

        # Look for page title in the URL path
        for i, part in enumerate(path_parts):
            if part == "pages" and i + 1 < len(path_parts):
                # Get the page title part
                title_part = path_parts[i + 1]
                # URL decode and clean up
                title = unquote(title_part).replace("+", " ")
                return sanitize_filename(title)

        # Fallback: use the last part of the path
        last_part = path_parts[-1] if path_parts else "unknown"
        return sanitize_filename(unquote(last_part).replace("+", " "))
    except Exception:
        return "unknown_page"


def load_urls_from_file(file_path: str) -> List[str]:
    """Load URLs from a text file."""
    urls = []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    urls.append(line)
    except FileNotFoundError:
        raise FileNotFoundError(f"URLs file not found: {file_path}")
    except Exception as e:
        raise Exception(f"Error reading URLs file: {e}")

    return urls


def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format."""
    if size_bytes == 0:
        return "0B"

    size_names = ["B", "KB", "MB", "GB"]
    i = 0
    size_float = float(size_bytes)
    while size_float >= 1024 and i < len(size_names) - 1:
        size_float /= 1024.0
        i += 1

    return f"{size_float:.1f}{size_names[i]}"


def get_file_size(file_path: str) -> Optional[int]:
    """Get file size in bytes."""
    try:
        return os.path.getsize(file_path)
    except OSError:
        return None
