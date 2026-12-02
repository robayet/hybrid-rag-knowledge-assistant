import base64
import logging
import os
import re
import time
from typing import Dict, List, Optional, Set
from urllib.parse import parse_qs, urlparse

import requests
import urllib3
from dotenv import load_dotenv
from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException, TimeoutException
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.options import Options
from selenium.webdriver.edge.service import Service
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from webdriver_manager.microsoft import EdgeChromiumDriverManager

from utils import ensure_directory, extract_page_title_from_url, sanitize_filename

# Disable SSL verification warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Load environment variables from .env file
load_dotenv()

# Access variables
confluence_url = os.getenv("CONFLUENCE_URL")
confluence_username = os.getenv("CONFLUENCE_USERNAME")
confluence_api_token = os.getenv("CONFLUENCE_API_TOKEN")


class ConfluenceDownloader:
    """Handles downloading Confluence pages as PDF."""

    def __init__(
        self,
        confluence_url: str,
        username: str,
        api_token: str,
        output_dir: str = "./output",
    ):
        self.confluence_url = confluence_url.rstrip("/")
        self.username = username
        self.api_token = api_token
        self.output_dir = output_dir
        self.logger = logging.getLogger(__name__)

        # Ensure output directory exists
        ensure_directory(output_dir)

        # Initialize webdriver and session
        self.driver = None
        self.session = requests.Session()
        self.session.verify = False  # Disable SSL verification

        # Log SSL verification settings
        self.logger.debug("SSL verification disabled for API requests")

    def _update_session_cookies(self):
        """Update requests session with cookies from selenium session for SSO authentication."""
        if self.driver:
            try:
                # Get all cookies from the browser
                selenium_cookies = self.driver.get_cookies()

                # Clear existing session cookies to prevent conflicts
                self.session.cookies.clear()

                # Add each cookie to the session
                for cookie in selenium_cookies:
                    # Ensure cookie has all required fields
                    if "name" in cookie and "value" in cookie:
                        try:
                            # Use a simpler approach - just set name and value
                            # Let requests handle the rest
                            self.session.cookies.set(
                                name=cookie["name"],
                                value=cookie["value"],
                                domain=cookie.get("domain", ""),
                                path=cookie.get("path", "/"),
                            )
                        except Exception as cookie_error:
                            self.logger.debug(
                                f"Could not set cookie {cookie['name']}: {str(cookie_error)}"
                            )
                            continue

                # Update session headers to match browser requests for SSO
                self.session.headers.update(
                    {
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                        "Accept": "application/json,*/*",
                        "Accept-Language": "en-US,en;q=0.9",
                        "Accept-Encoding": "gzip, deflate, br",
                        "DNT": "1",
                        "Connection": "keep-alive",
                        "Upgrade-Insecure-Requests": "1",
                        "Sec-Fetch-Dest": "empty",
                        "Sec-Fetch-Mode": "cors",
                        "Sec-Fetch-Site": "same-origin",
                        "X-Requested-With": "XMLHttpRequest",
                    }
                )

                self.logger.debug(
                    f"Updated session with {len(selenium_cookies)} cookies from browser"
                )

                # Log important SSO/session cookie names for debugging (without values for security)
                important_cookies = []
                for cookie in selenium_cookies:
                    name = cookie["name"].lower()
                    if any(
                        keyword in name
                        for keyword in [
                            "session",
                            "jsession",
                            "sso",
                            "auth",
                            "atlassian",
                            "seraph",
                        ]
                    ):
                        important_cookies.append(cookie["name"])

                if important_cookies:
                    self.logger.debug(
                        f"SSO/Session cookies found: {', '.join(important_cookies)}"
                    )
                else:
                    self.logger.warning(
                        "No SSO/session cookies detected - authentication may fail"
                    )

            except Exception as e:
                self.logger.error(f"Error updating session cookies: {str(e)}")
                import traceback

                self.logger.debug(f"Full error: {traceback.format_exc()}")

    def _extract_page_id(self, url: str) -> Optional[str]:
        """Extract page ID from Confluence URL."""
        # Try to find pageId parameter
        page_id_match = re.search(r"pageId=(\d+)", url)
        if page_id_match:
            return page_id_match.group(1)

        # Try to find page ID from path
        path_match = re.search(r"/pages/(\d+)/", url)
        if path_match:
            return path_match.group(1)

        return None

    def _get_child_pages(self, page_id: str) -> List[Dict[str, str]]:
        """Get list of child pages using Confluence REST API with SSO session tokens."""
        try:
            # Ensure we have fresh SSO session cookies from the browser
            self._update_session_cookies()

            api_url = f"{self.confluence_url}/rest/api/content/{page_id}/child/page"
            self.logger.debug(f"Fetching child pages from: {api_url}")

            # Add debug logging for request details
            self.logger.debug(f"Request URL: {api_url}")
            session_cookies = self.session.cookies.get_dict()
            important_cookie_names = [
                name
                for name in session_cookies.keys()
                if any(
                    keyword in name.lower()
                    for keyword in [
                        "session",
                        "jsession",
                        "sso",
                        "auth",
                        "atlassian",
                        "seraph",
                    ]
                )
            ]
            self.logger.debug(f"Using SSO cookies: {important_cookie_names}")

            # Add additional headers that might be required for SSO API access
            headers = {
                "Referer": f"{self.confluence_url}/spaces/",
                "Origin": self.confluence_url,
                "X-Atlassian-Token": "no-check",  # Common Atlassian CSRF protection bypass
            }

            response = self.session.get(
                api_url,
                params={
                    "expand": "title,_links.webui",
                    "limit": 100,  # Adjust if needed
                },
                headers=headers,
            )

            # Add detailed debug logging for response
            self.logger.debug(f"Response status: {response.status_code}")
            self.logger.debug(f"Response headers: {response.headers}")

            if response.status_code == 200:
                data = response.json()
                child_pages = []

                for result in data.get("results", []):
                    title = result.get("title", "")
                    web_ui = result.get("_links", {}).get("webui", "")
                    if web_ui:
                        # Convert relative URL to absolute
                        page_url = f"{self.confluence_url}{web_ui}"
                        child_pages.append(
                            {
                                "title": title,
                                "url": page_url,
                                "id": result.get("id", ""),
                            }
                        )

                self.logger.debug(f"Found {len(child_pages)} child pages")
                return child_pages
            else:
                self.logger.error(
                    f"Failed to fetch child pages. Status code: {response.status_code}"
                )
                self.logger.error(f"Response content: {response.text}")
                if response.status_code == 401:
                    self.logger.error(
                        "Authentication failed. This might be due to SSO session expiration."
                    )
                elif response.status_code == 403:
                    self.logger.error(
                        "Access forbidden. Please check your permissions for viewing child pages."
                    )
                elif response.status_code == 404:
                    self.logger.error(
                        f"Page ID {page_id} not found. Please check if the page exists and is accessible."
                    )
                return []

        except Exception as e:
            self.logger.error(f"Error fetching child pages: {str(e)}")
            self.logger.exception("Full error details:")
            return []

    def _extract_space_key(self, url: str) -> Optional[str]:
        """Extract space key from Confluence URL."""
        try:
            # Try to find spaceKey parameter
            parsed_url = urlparse(url)
            query_params = parse_qs(parsed_url.query)
            if "spaceKey" in query_params:
                return query_params["spaceKey"][0]

            # Try to find space key from path
            # Example: /display/SPACEKEY/
            path_parts = parsed_url.path.split("/")
            for i, part in enumerate(path_parts):
                if part.lower() in ["display", "spaces"]:
                    if i + 1 < len(path_parts) and path_parts[i + 1]:
                        return path_parts[i + 1]

            return None
        except Exception as e:
            self.logger.error(f"Error extracting space key: {str(e)}")
            return None

    def _get_all_pages_in_space(self, space_key: str) -> List[Dict[str, str]]:
        """Get all pages in a Confluence space using REST API."""
        try:
            all_pages = []
            start = 0
            limit = 50  # Number of results per request

            # First, verify space exists and is accessible
            space_api_url = f"{self.confluence_url}/rest/api/space/{space_key}"
            self.logger.debug(f"Verifying space access: {space_api_url}")

            space_response = self.session.get(space_api_url)
            if space_response.status_code != 200:
                self.logger.error(
                    f"Failed to access space. Status code: {space_response.status_code}"
                )
                self.logger.error(f"Response content: {space_response.text}")
                return []

            self.logger.debug("Space access verified, fetching pages...")

            while True:
                # Try the v2 content API endpoint
                api_url = f"{self.confluence_url}/rest/api/content"
                self.logger.debug(
                    f"Fetching pages from space {space_key}, start: {start}"
                )

                # Add debug logging for request details
                self.logger.debug(f"Request URL: {api_url}")
                self.logger.debug(f"Request cookies: {self.session.cookies.get_dict()}")

                # Ensure fresh SSO session cookies for each request
                self._update_session_cookies()

                # Add additional headers for SSO API access
                headers = {
                    "Referer": f"{self.confluence_url}/spaces/{space_key}",
                    "Origin": self.confluence_url,
                    "X-Atlassian-Token": "no-check",
                }

                response = self.session.get(
                    api_url,
                    params={
                        "spaceKey": space_key,
                        "type": "page",
                        "status": "current",
                        "expand": "version,body.view,metadata.labels",
                        "start": start,
                        "limit": limit,
                        "orderBy": "id",
                    },
                    headers=headers,
                )

                # Add detailed debug logging for response
                self.logger.debug(f"Response status: {response.status_code}")
                self.logger.debug(f"Response headers: {response.headers}")

                if response.status_code == 200:
                    try:
                        data = response.json()
                        self.logger.debug(
                            f"API Response: {data}"
                        )  # Log full response for debugging

                        results = data.get("results", [])
                        if not results:
                            if start == 0:
                                self.logger.error(
                                    "No pages found in initial request. Full response:"
                                )
                                self.logger.error(f"{data}")
                            break

                        for result in results:
                            try:
                                title = result.get("title", "")
                                page_id = result.get("id", "")

                                # Construct the view URL
                                view_url = f"{self.confluence_url}/pages/viewpage.action?pageId={page_id}"

                                all_pages.append(
                                    {"title": title, "url": view_url, "id": page_id}
                                )
                                self.logger.debug(f"Added page: {title} ({view_url})")
                            except Exception as page_e:
                                self.logger.error(
                                    f"Error processing page result: {str(page_e)}"
                                )
                                continue

                        # Check if there are more pages
                        if len(results) < limit:
                            break

                        start += limit
                        # Add a small delay to avoid rate limiting
                        time.sleep(0.5)
                    except Exception as parse_e:
                        self.logger.error(f"Error parsing API response: {str(parse_e)}")
                        self.logger.error(f"Response content: {response.text}")
                        break
                else:
                    self.logger.error(
                        f"Failed to fetch pages. Status code: {response.status_code}"
                    )
                    self.logger.error(f"Response content: {response.text}")
                    if response.status_code == 401:
                        self.logger.error(
                            "Authentication failed for space access. Attempting to refresh session..."
                        )
                        # Try to refresh the session
                        if self._ensure_logged_in():
                            self._update_session_cookies()
                            continue  # Retry the current request
                    elif response.status_code == 403:
                        self.logger.error(
                            "Access forbidden. Please check your permissions for the space."
                        )
                    elif response.status_code == 404:
                        self.logger.error(
                            f"Space {space_key} not found. Please check if the space exists."
                        )
                    break

            if not all_pages:
                self.logger.error(
                    f"No pages found in space {space_key}. This might be due to:"
                )
                self.logger.error("1. The space might be empty")
                self.logger.error("2. You might not have permission to view pages")
                self.logger.error("3. The space key might be incorrect")
                self.logger.error(
                    "4. The space might use a different content structure"
                )
            else:
                self.logger.info(f"Found {len(all_pages)} pages in space {space_key}")

            return all_pages

        except Exception as e:
            self.logger.error(f"Error fetching pages in space: {str(e)}")
            self.logger.exception("Full error details:")
            return []

    def _parse_url_config(self, url: str) -> tuple[str, Optional[bool], bool]:
        """Parse URL and extract configuration for child pages and space download."""
        parts = url.split("|")
        base_url = parts[0].strip()
        with_children = None  # None means no explicit config, use default
        download_space = False

        if len(parts) > 1:
            config = parts[1].strip().lower()
            configs = config.split(",")
            for cfg in configs:
                cfg = cfg.strip()
                if cfg == "children=true":
                    with_children = True
                elif cfg == "children=false":
                    with_children = False
                elif cfg == "space=true":
                    download_space = True

        return base_url, with_children, download_space

    def _setup_driver(self) -> Optional[webdriver.Edge]:
        """Setup Edge webdriver with PDF printing capabilities."""
        try:
            edge_options = Options()

            # PDF printing settings
            edge_options.add_argument("--headless")  # Standard headless mode
            edge_options.add_argument("--no-sandbox")
            edge_options.add_argument("--disable-dev-shm-usage")
            edge_options.add_argument("--disable-gpu")
            edge_options.add_argument("--disable-extensions")
            edge_options.add_argument("--disable-software-rasterizer")
            edge_options.add_argument("--disable-features=site-per-process")

            # Disable SSL verification
            edge_options.add_argument("--ignore-certificate-errors")
            edge_options.add_argument("--ignore-ssl-errors")

            # Set PDF preferences
            prefs = {
                "download.default_directory": self.output_dir,
                "download.prompt_for_download": False,
                "download.directory_upgrade": True,
                "safebrowsing.enabled": True,
                "profile.default_content_settings.popups": 0,
                "printing.print_preview_sticky_settings.appState": {
                    "recentDestinations": [
                        {"id": "Save as PDF", "origin": "local", "account": ""}
                    ],
                    "selectedDestinationId": "Save as PDF",
                    "version": 2,
                    "isHeaderFooterEnabled": False,
                    "isLandscapeEnabled": False,
                    "marginsType": 2,
                    "scalingType": 3,
                    "scalingPct": 100,
                    "isCssBackgroundEnabled": True,
                },
            }
            edge_options.add_experimental_option("prefs", prefs)

            # Try multiple driver setup methods
            driver = None

            # Method 1: Try to use local driver first (for offline scenarios)
            try:
                local_driver_path = os.path.join(os.getcwd(), "msedgedriver")
                self.logger.debug(f"Checking for local driver at: {local_driver_path}")
                self.logger.debug(f"Current working directory: {os.getcwd()}")
                self.logger.debug(
                    f"Local driver exists: {os.path.exists(local_driver_path)}"
                )

                if os.path.exists(local_driver_path):
                    self.logger.debug(f"Found local driver: {local_driver_path}")
                    # Use absolute path for better compatibility
                    abs_driver_path = os.path.abspath(local_driver_path)
                    self.logger.debug(f"Using absolute path: {abs_driver_path}")
                    # Use modern Selenium 4.x syntax
                    service = Service(abs_driver_path)
                    driver = webdriver.Edge(service=service, options=edge_options)
                    self.logger.info("Successfully set up Edge driver from local file")

            except Exception as e:
                self.logger.error(f"Local driver failed with error: {str(e)}")
                self.logger.debug(f"Exception details: {type(e).__name__}: {str(e)}")

                # Method 2: Try system-installed edgedriver
                try:
                    self.logger.debug("Trying system edgedriver...")
                    # Check common system paths for edgedriver
                    common_paths = [
                        "msedgedriver",  # In PATH
                        "/usr/local/bin/msedgedriver",  # Common macOS location
                        "/usr/bin/msedgedriver",  # Common Linux location
                        os.path.expanduser("~/msedgedriver"),  # User home
                    ]

                    for path in common_paths:
                        self.logger.debug(f"Checking path: {path}")
                        if os.path.isfile(path) or self._command_exists(path):
                            self.logger.debug(f"Found edgedriver at: {path}")
                            abs_path = (
                                os.path.abspath(path)
                                if not path.startswith("/")
                                else path
                            )
                            self.logger.debug(f"Using absolute path: {abs_path}")
                            service = Service(abs_path)
                            driver = webdriver.Edge(
                                service=service, options=edge_options
                            )
                            self.logger.info(
                                f"Successfully set up Edge driver from: {path}"
                            )
                            break
                    else:
                        self.logger.debug("No system edgedriver found in common paths")

                except Exception as e2:
                    self.logger.error(f"System edgedriver failed: {str(e2)}")

                    # Method 3: Try WebDriverManager (may fail with network issues)
                    try:
                        self.logger.debug(
                            "Attempting EdgeChromiumDriverManager download..."
                        )
                        service = Service(EdgeChromiumDriverManager().install())
                        driver = webdriver.Edge(service=service, options=edge_options)
                        self.logger.info(
                            "Successfully set up Edge driver via WebDriverManager"
                        )

                    except Exception as e3:
                        self.logger.warning(
                            f"EdgeChromiumDriverManager failed: {str(e3)}"
                        )

                        # Method 4: Try without explicit path (let selenium find it)
                        try:
                            self.logger.debug("Trying Edge without explicit path...")
                            driver = webdriver.Edge(options=edge_options)
                            self.logger.info(
                                "Successfully set up Edge driver without explicit path"
                            )

                        except Exception as e4:
                            self.logger.error(
                                f"All Edge driver methods failed: {str(e4)}"
                            )

                            # Provide helpful error message with setup instructions
                            self.logger.error("=" * 60)
                            self.logger.error("EDGE DRIVER SETUP REQUIRED")
                            self.logger.error("=" * 60)
                            self.logger.error(
                                "WebDriverManager cannot download the Edge driver automatically."
                            )
                            self.logger.error("Please run: python setup_edge_driver.py")
                            self.logger.error("Or manually download the driver from:")
                            self.logger.error(
                                "https://msedgedriver.azureedge.net/138.0.3351.83/edgedriver_mac64.zip"
                            )
                            self.logger.error(
                                "Extract 'msedgedriver' to your current directory and run: chmod +x msedgedriver"
                            )
                            self.logger.error("=" * 60)

            if driver:
                driver.set_page_load_timeout(30)  # Set page load timeout
                return driver
            else:
                return None

        except Exception as e:
            self.logger.error(f"Failed to setup Edge driver: {str(e)}")
            self.logger.error(
                "Please run 'python setup_edge_driver.py' for manual setup instructions"
            )
            return None

    def _command_exists(self, command):
        """Check if a command exists in the system PATH."""
        try:
            import subprocess

            subprocess.check_output(["which", command], stderr=subprocess.STDOUT)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def _ensure_driver(self) -> bool:
        """Ensure webdriver is initialized."""
        if not self.driver:
            self.logger.debug("Initializing webdriver...")
            self.driver = self._setup_driver()
            if not self.driver:
                self.logger.error("Failed to initialize webdriver")
                return False
        return True

    def _login_to_confluence(self) -> bool:
        """Login to Confluence using API token."""
        try:
            if not self._ensure_driver():
                return False

            # Navigate to login page
            login_url = f"{self.confluence_url}/login"
            self.logger.info(f"Navigating to login page: {login_url}")

            try:
                self.driver.get(login_url)
            except Exception as e:
                self.logger.error(f"Failed to navigate to login page: {str(e)}")
                return False

            # Wait for login form with increased timeout
            wait = WebDriverWait(self.driver, 30)  # Increased timeout to 30 seconds

            try:
                # First, try standard Confluence login
                self.logger.debug("Attempting standard Confluence login...")
                username_field = wait.until(
                    EC.presence_of_element_located((By.ID, "username"))
                )
                username_field.clear()
                username_field.send_keys(self.username)

                continue_button = wait.until(
                    EC.element_to_be_clickable((By.ID, "login-submit"))
                )
                continue_button.click()

                # Wait for password field and enter API token
                password_field = wait.until(
                    EC.presence_of_element_located((By.ID, "password"))
                )
                password_field.clear()
                password_field.send_keys(self.api_token)

                # Click login
                login_button = wait.until(
                    EC.element_to_be_clickable((By.ID, "login-submit"))
                )
                login_button.click()

            except (TimeoutException, NoSuchElementException) as e:
                # If standard login fails, try SSO elements
                self.logger.debug(
                    f"Standard login not found ({str(e)}), trying SSO elements..."
                )
                try:
                    # Look for common SSO elements with longer timeout
                    time.sleep(2)  # Give page time to load SSO elements
                    sso_elements = self.driver.find_elements(
                        By.CSS_SELECTOR,
                        "button[type='submit'], input[type='submit'], .login-button, .sso-button, #sso-login",
                    )

                    if sso_elements:
                        self.logger.debug(
                            f"Found {len(sso_elements)} SSO elements, clicking first one..."
                        )
                        sso_elements[0].click()
                        time.sleep(2)  # Give time for SSO redirect
                    else:
                        self.logger.debug(
                            "No SSO elements found, checking if already logged in..."
                        )

                except Exception as sso_e:
                    self.logger.debug(f"SSO interaction failed: {str(sso_e)}")
                    # Continue anyway as we might already be logged in

            # Wait for successful login by checking for common Confluence elements
            try:
                # Wait for any of these elements that indicate successful login
                success_conditions = [
                    EC.presence_of_element_located((By.ID, "content")),
                    EC.presence_of_element_located((By.ID, "main")),
                    EC.presence_of_element_located((By.ID, "main-content")),
                    EC.presence_of_element_located((By.CLASS_NAME, "wiki-content")),
                ]

                # Wait for any of the success conditions
                for _ in range(30):  # 30 second timeout
                    for condition in success_conditions:
                        try:
                            if condition(self.driver):
                                self.logger.info("Successfully logged in to Confluence")
                                return True
                        except:
                            continue
                    time.sleep(1)

                # If we get here, no success conditions were met
                self.logger.error("Could not verify successful login")
                return False

            except Exception as e:
                self.logger.error(f"Error verifying login success: {str(e)}")
                return False

        except Exception as e:
            self.logger.error(f"Login error: {str(e)}")
            return False

    def _ensure_logged_in(self) -> bool:
        """Ensure we have a valid session."""
        try:
            # Try to access a protected endpoint
            test_url = f"{self.confluence_url}/rest/api/user/current"
            response = self.session.get(test_url)

            if response.status_code == 200:
                self.logger.debug("Session is valid")
                return True

            self.logger.debug(
                f"Session check failed with status {response.status_code}"
            )

            # Try to refresh the session
            if self._login_to_confluence():
                self._update_session_cookies()

                # Verify the session again
                response = self.session.get(test_url)
                return response.status_code == 200

            return False

        except Exception as e:
            self.logger.error(f"Error checking session: {str(e)}")
            return False

    def download_space(self, space_url: str) -> List[str]:
        """Download all pages in a Confluence space."""
        downloaded_files = []
        processed_pages = set()  # Track processed pages to avoid duplicates

        # Extract space key
        space_key = self._extract_space_key(space_url)
        if not space_key:
            self.logger.error(f"Could not extract space key from URL: {space_url}")
            return downloaded_files

        self.logger.info(f"Starting download of all pages in space: {space_key}")

        # Ensure we have an authenticated session first
        if not self._ensure_driver():
            self.logger.error("Failed to initialize webdriver")
            return downloaded_files

        if not self._login_to_confluence():
            self.logger.error("Failed to authenticate")
            return downloaded_files

        # Update session cookies after login
        self._update_session_cookies()

        # Try to access the space overview page first to ensure proper authentication
        try:
            space_overview_url = f"{self.confluence_url}/spaces/{space_key}/overview"
            self.driver.get(space_overview_url)
            time.sleep(2)  # Give time for any redirects/SSO
            self._update_session_cookies()  # Update cookies again after space access
        except Exception as e:
            self.logger.error(f"Error accessing space overview: {str(e)}")
            # Continue anyway as the API might still work

        # Get all pages in the space
        pages = self._get_all_pages_in_space(space_key)
        total_pages = len(pages)

        if not pages:
            self.logger.error(f"No pages found in space {space_key}")
            return downloaded_files

        # Download each page
        for i, page in enumerate(pages, 1):
            if page["url"] in processed_pages:
                continue

            self.logger.info(f"Downloading page {i}/{total_pages}: {page['title']}")
            pdf_file = self.download_page_as_pdf(page["url"])
            if pdf_file:
                downloaded_files.append(pdf_file)
                processed_pages.add(page["url"])

                # Get child pages if they exist
                child_pages = self._get_child_pages(page["id"])
                if child_pages:
                    self.logger.info(
                        f"Found {len(child_pages)} child pages for: {page['title']}"
                    )
                    for child in child_pages:
                        if child["url"] not in processed_pages:
                            self.logger.info(
                                f"Downloading child page: {child['title']}"
                            )
                            child_pdf = self.download_page_as_pdf(child["url"])
                            if child_pdf:
                                downloaded_files.append(child_pdf)
                                processed_pages.add(child["url"])

            # Add a small delay between downloads
            time.sleep(1)

        self.logger.info(
            f"Completed downloading {len(downloaded_files)} files from space {space_key}"
        )
        return downloaded_files

    def _create_short_title(
        self, title: str, max_words: int = 5, max_chars: int = 50
    ) -> str:
        """Create a file name from page title.

        Uses full title by default, but truncates to max_words if title is too long.

        Args:
            title: Original page title
            max_words: Maximum words when truncating (default: 4)
            max_chars: Maximum characters before truncating (default: 50)
        """
        # Remove any Confluence metadata that might be in the title
        title = title.replace(" - Confluence", "").strip()

        # Split by common separators and get words
        words = []
        for part in title.split():
            # Split by special characters but keep letters and numbers
            clean_words = re.findall(r"[a-zA-Z0-9]+", part)
            words.extend(clean_words)

        # If no valid words found, use timestamp
        if not words:
            return f"page_{int(time.time())}"

        # Create full title from cleaned words
        full_title = " ".join(words)

        # Use full title if it's reasonable length, otherwise truncate
        if len(full_title) <= max_chars and len(words) <= 6:
            # Use full title if it's not too long (50 chars or 6 words max)
            return full_title
        else:
            # Truncate to max_words if title is too long
            short_title = " ".join(words[:max_words])
            return short_title

    def _get_page_title(self, url: str) -> str:
        """Extract the page title from the loaded page."""
        try:
            # Try to get title from the page content first
            try:
                title_element = WebDriverWait(self.driver, 5).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, "h1.page-title"))
                )
                return self._create_short_title(title_element.text)
            except:
                # Try browser title
                try:
                    browser_title = self.driver.title
                    if browser_title:
                        return self._create_short_title(browser_title)
                except:
                    pass

                # Try URL-based title as last resort
                url_title = extract_page_title_from_url(url)
                if url_title:
                    return self._create_short_title(url_title)

        except Exception as e:
            self.logger.error(f"Error getting page title: {str(e)}")

        # Fallback to timestamp if all methods fail
        return f"page_{int(time.time())}"

    def _get_page_title_only(self, url: str) -> str:
        """Extract ONLY the current page's title, excluding space/parent page names."""
        try:
            # Method 1: Try to get the clean page title from h1 element
            try:
                title_element = WebDriverWait(self.driver, 5).until(
                    EC.presence_of_element_located(
                        (
                            By.CSS_SELECTOR,
                            "h1.page-title, h1[data-testid='page-title'], #title-text",
                        )
                    )
                )
                clean_title = title_element.text.strip()

                # Remove common Confluence prefixes/suffixes that include space names
                clean_title = re.sub(
                    r"^\w+\s*[:-]\s*", "", clean_title
                )  # Remove "SPACE: title" or "SPACE - title"
                clean_title = re.sub(
                    r"\s*-\s*Confluence$", "", clean_title
                )  # Remove "- Confluence" suffix
                clean_title = clean_title.strip()

                if clean_title:
                    self.logger.debug(f"Found clean page title: '{clean_title}'")
                    return self._create_short_title(clean_title)

            except Exception as e:
                self.logger.debug(f"Could not get h1 title: {str(e)}")

            # Method 2: Try to extract from URL path (last segment)
            try:
                path_parts = url.split("/")
                if "pages" in path_parts:
                    pages_index = path_parts.index("pages")
                    if pages_index + 2 < len(path_parts):
                        # Get the title part after page ID
                        title_part = path_parts[pages_index + 2]
                        clean_title = title_part.replace("+", " ").replace("%20", " ")
                        clean_title = re.sub(
                            r"[^a-zA-Z0-9\s]", " ", clean_title
                        ).strip()
                        if clean_title:
                            self.logger.debug(
                                f"Extracted title from URL: '{clean_title}'"
                            )
                            return self._create_short_title(clean_title)
            except Exception as e:
                self.logger.debug(f"Could not extract from URL: {str(e)}")

            # Method 3: Fallback to browser title but clean it
            try:
                browser_title = self.driver.title
                if browser_title:
                    # Remove space prefixes and Confluence suffixes
                    clean_title = re.sub(r"^\w+\s*[:-]\s*", "", browser_title)
                    clean_title = re.sub(r"\s*-\s*Confluence$", "", clean_title)
                    clean_title = clean_title.strip()
                    if clean_title:
                        return self._create_short_title(clean_title)
            except:
                pass

        except Exception as e:
            self.logger.error(f"Error getting clean page title: {str(e)}")

        # Final fallback
        return f"page_{int(time.time())}"

    def _download_page_recursive(
        self,
        url: str,
        downloaded_pages: Set[str],
        parent_folder: str = "",
        depth: int = 0,
        max_depth: int = 10,
    ) -> List[str]:
        """Download a page and all its child pages recursively, organizing them in folders.

        Folder logic:
        - Pages WITH child pages: Create a folder containing main page + all child pages
        - Pages WITHOUT child pages: Save directly in parent folder (no subfolder)
        """
        if depth > max_depth:
            self.logger.warning(f"Maximum depth {max_depth} reached for {url}")
            return []

        if url in downloaded_pages:
            self.logger.debug(f"Page already downloaded: {url}")
            return []

        downloaded_files = []

        try:
            # Get page title before downloading - use ONLY this page's own title
            page_title = None
            if self._ensure_driver():
                self.driver.get(url)
                # Wait for the page to load
                try:
                    WebDriverWait(self.driver, 30).until(
                        EC.presence_of_element_located((By.ID, "main-content"))
                    )
                    page_title = self._get_page_title_only(
                        url
                    )  # Use dedicated method for clean title
                except:
                    self.logger.warning(f"Timeout waiting for page to load: {url}")

            if not page_title:
                page_title = self._create_short_title(
                    extract_page_title_from_url(url) or f"page_{int(time.time())}"
                )

            # Get page ID to check for child pages BEFORE deciding folder structure
            page_id = self._extract_page_id(url)
            child_pages = []

            if page_id:
                # Ensure we have valid session before fetching child pages
                if not self._ensure_logged_in():
                    self.logger.error("Session expired. Re-authenticating...")
                    if not self._login_to_confluence():
                        self.logger.error("Failed to re-authenticate")
                        return downloaded_files
                    self._update_session_cookies()

                # Get child pages to determine folder structure
                child_pages = self._get_child_pages(page_id)

                if not child_pages and depth == 0:
                    # If no child pages found at root level, try re-authenticating
                    self.logger.debug(
                        "No child pages found. Trying to refresh session..."
                    )
                    if self._login_to_confluence():
                        self._update_session_cookies()
                        child_pages = self._get_child_pages(page_id)

            # Determine folder structure based on whether page has children
            if child_pages and depth == 0:
                # ROOT page WITH children: Create a folder for this page and its children
                current_folder = os.path.join(
                    parent_folder, sanitize_filename(page_title)
                )
                os.makedirs(
                    os.path.join(self.output_dir, current_folder), exist_ok=True
                )
                self.logger.info(
                    f"📁 Created folder '{page_title}' for page with {len(child_pages)} child pages"
                )
            elif depth > 0:
                # CHILD page: Use parent's folder structure
                current_folder = parent_folder
            else:
                # ROOT page WITHOUT children: Save directly in parent folder
                current_folder = parent_folder
                self.logger.info(f"📄 Saving '{page_title}' directly (no child pages)")

            # Download the current page
            pdf_file = self.download_page_as_pdf(url, current_folder, page_title)
            if pdf_file:
                downloaded_files.append(pdf_file)
                downloaded_pages.add(url)

                # Update session cookies after successful download
                self._update_session_cookies()

                # Download child pages if they exist
                if child_pages:
                    self.logger.info(f"📋 Downloading {len(child_pages)} child pages...")
                    for child in child_pages:
                        child_url = child["url"]
                        self.logger.info(
                            f"{'  ' * depth}  Processing child page: {child['title']}"
                        )
                        child_files = self._download_page_recursive(
                            child_url,
                            downloaded_pages,
                            current_folder,  # Child pages go in same folder as parent
                            depth + 1,
                            max_depth,
                        )
                        downloaded_files.extend(child_files)

        except Exception as e:
            self.logger.error(f"Error processing page {url}: {str(e)}")

        return downloaded_files

    def download_page(
        self, url: str, include_children: bool = True, max_depth: int = 10
    ) -> List[str]:
        """Download a Confluence page and optionally its child pages.

        Args:
            url: The URL of the Confluence page to download
            include_children: Whether to download child pages (default: True)
            max_depth: Maximum depth for recursive child page downloads (default: 10)

        Returns:
            List of downloaded PDF file paths
        """
        try:
            # Parse URL configuration
            base_url, url_include_children, _ = self._parse_url_config(url)

            # URL config overrides parameter
            if url_include_children is not None:
                include_children = url_include_children

            # Ensure we're logged in
            if not self._ensure_logged_in():
                self.logger.error("Failed to log in to Confluence")
                return []

            # Download page and its children
            downloaded_pages = set()
            if include_children:
                self.logger.info(
                    f"Downloading page and child pages (max depth: {max_depth})"
                )
                return self._download_page_recursive(
                    base_url, downloaded_pages, "", max_depth=max_depth
                )
            else:
                # Just download the single page
                self.logger.info("Downloading single page only")
                pdf_file = self.download_page_as_pdf(base_url)
                return [pdf_file] if pdf_file else []

        except Exception as e:
            self.logger.error(f"Error downloading page: {str(e)}")
            return []

    def download_page_as_pdf(
        self, page_url: str, subfolder: str = "", page_title: str = None
    ) -> Optional[str]:
        """Download a single Confluence page as PDF."""
        try:
            if not self._ensure_driver():
                return None

            # Navigate to the page if we haven't already
            if self.driver.current_url != page_url:
                self.logger.debug(f"Navigating to page: {page_url}")
                self.driver.get(page_url)

                # Update session cookies after navigation
                self._update_session_cookies()

                # Wait for the page to load
                try:
                    WebDriverWait(self.driver, 30).until(
                        EC.presence_of_element_located((By.ID, "main-content"))
                    )
                except TimeoutException:
                    self.logger.error("Timeout waiting for page to load")
                    return None

            # Get the page title if not provided
            if not page_title:
                page_title = self._get_page_title(page_url)

            # Sanitize the filename
            filename = sanitize_filename(f"{page_title}.pdf")

            # Create the full output path including subfolder
            output_path = os.path.join(self.output_dir, subfolder, filename)

            # Ensure the subfolder exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Use browser's print functionality
            self.logger.debug("Initiating PDF download...")

            try:
                # Update session cookies before print
                self._update_session_cookies()

                # Print to PDF
                print_options = {
                    "printBackground": True,
                    "preferCSSPageSize": True,
                    "pageSize": "A4",
                }
                pdf_data = self.driver.execute_cdp_cmd("Page.printToPDF", print_options)

                if pdf_data and "data" in pdf_data:
                    pdf_bytes = base64.b64decode(pdf_data["data"])
                    with open(output_path, "wb") as f:
                        f.write(pdf_bytes)
                    self.logger.info(f"PDF saved: {os.path.join(subfolder, filename)}")
                    return output_path
                else:
                    self.logger.error("Failed to generate PDF data")
                    return None

            except Exception as e:
                self.logger.error(f"Error during PDF generation: {str(e)}")
                return None

        except Exception as e:
            self.logger.error(f"Error downloading page as PDF: {str(e)}")
            return None

    def close(self):
        """Close the webdriver."""
        if self.driver:
            try:
                self.driver.quit()
            except Exception as e:
                self.logger.error(f"Error closing driver: {str(e)}")
            finally:
                self.driver = None
