#!/usr/bin/env python3
"""
Jira Client with SSO Authentication
Handles querying Jira metadata and issues using company SSO authentication.
Based on the same authentication pattern as confluence_downloader.py.
"""

import logging
import os
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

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

# Disable SSL verification warnings
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class JiraClient:
    """Handles querying Jira with SSO authentication."""

    def __init__(
        self,
        jira_url: str,
        username: str,
        api_token: str = None,
        output_dir: str = "./input_files/jira_output",
        filter_projects: List[str] = None,
        filter_statuses: List[str] = None,
        linked_issues_depth: int = 3,
    ):
        """Initialize Jira client with SSO authentication support.

        Args:
            jira_url: Base URL of your Jira instance (e.g., https://jira.yourcompany.com)
            username: Your username/email
            api_token: API token (optional, mainly for SSO authentication via cookies)
            output_dir: Directory to store local JSON data files
            filter_projects: List of project keys to filter by (None means all projects)
            filter_statuses: List of status names to filter by (None means all statuses)
            linked_issues_depth: Maximum depth for recursive linked issue retrieval (default: 3)
        """
        self.jira_url = jira_url.rstrip("/")
        self.username = username
        self.api_token = api_token
        self.output_dir = output_dir
        self.logger = logging.getLogger(__name__)

        # Initialize webdriver and session
        self.driver = None
        self.session = requests.Session()
        self.session.verify = (
            False  # Disable SSL verification for corporate environments
        )

        # Cache for metadata to reduce API calls
        self.metadata_cache = {}
        self.cache_timestamp = None
        self.cache_duration = timedelta(minutes=30)  # Cache for 30 minutes

        # Filtering configuration
        self.filter_projects = filter_projects or []
        self.filter_statuses = filter_statuses or []
        self.linked_issues_depth = linked_issues_depth

        # Log filtering configuration
        if self.filter_projects:
            self.logger.info(
                f"Project filtering enabled: {', '.join(self.filter_projects)}"
            )
        if self.filter_statuses:
            self.logger.info(
                f"Status filtering enabled: {', '.join(self.filter_statuses)}"
            )
        self.logger.info(f"Linked issues depth set to: {self.linked_issues_depth}")

        # Ensure output directory exists
        self._ensure_output_directory()

        self.logger.debug("SSL verification disabled for API requests")

    def _setup_driver(self) -> Optional[webdriver.Edge]:
        """Setup Edge webdriver for SSO authentication."""
        try:
            edge_options = Options()

            # Check for debug mode (set headless=False for SSO debugging)
            debug_mode = os.getenv("JIRA_DEBUG_SSO", "false").lower() == "true"

            if not debug_mode:
                edge_options.add_argument(
                    "--headless"
                )  # Run in headless mode by default
            else:
                self.logger.info("Running browser in visible mode for SSO debugging")

            # Enhanced options for corporate environments (same as Confluence)
            edge_options.add_argument("--disable-gpu")
            edge_options.add_argument("--no-sandbox")
            edge_options.add_argument("--disable-dev-shm-usage")
            edge_options.add_argument("--disable-extensions")
            edge_options.add_argument("--disable-web-security")
            edge_options.add_argument("--allow-running-insecure-content")
            edge_options.add_argument("--ignore-certificate-errors")
            edge_options.add_argument("--ignore-ssl-errors")
            edge_options.add_argument("--ignore-certificate-errors-spki-list")

            # Additional options for better SSO compatibility
            edge_options.add_argument("--disable-background-timer-throttling")
            edge_options.add_argument("--disable-backgrounding-occluded-windows")
            edge_options.add_argument("--disable-renderer-backgrounding")
            edge_options.add_argument("--disable-features=TranslateUI")
            edge_options.add_argument("--disable-ipc-flooding-protection")
            edge_options.add_argument("--no-first-run")
            edge_options.add_argument("--no-default-browser-check")

            # Set window size for better compatibility
            edge_options.add_argument("--window-size=1920,1080")

            # User agent that matches Edge browser
            edge_options.add_argument(
                "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 Edg/120.0.0.0"
            )

            # Corporate proxy settings (if needed)
            proxy_server = os.getenv("JIRA_PROXY_SERVER")
            if proxy_server:
                edge_options.add_argument(f"--proxy-server={proxy_server}")
                self.logger.debug(f"Using proxy server: {proxy_server}")

            # Set up timeouts
            edge_options.add_argument("--timeout=120")
            edge_options.add_argument("--page-load-timeout=120")

            # Preferences for better SSO handling
            prefs = {
                "profile.default_content_setting_values": {
                    "notifications": 2,  # Block notifications
                    "media_stream": 2,  # Block camera/mic access requests
                },
                "profile.managed_default_content_settings": {
                    "images": 1  # Allow images
                },
                "credentials_enable_service": True,
                "profile.password_manager_enabled": True,
            }
            edge_options.add_experimental_option("prefs", prefs)

            # Additional experimental options
            edge_options.add_experimental_option("useAutomationExtension", False)
            edge_options.add_experimental_option(
                "excludeSwitches", ["enable-automation"]
            )
            edge_options.add_argument("--disable-blink-features=AutomationControlled")

            # Try multiple driver setup methods (same pattern as confluence_downloader.py)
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
                # Set timeouts
                driver.set_page_load_timeout(120)
                driver.implicitly_wait(10)

                # Remove webdriver properties for better compatibility
                driver.execute_script(
                    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
                )

                self.logger.debug(
                    f"Edge WebDriver initialized successfully (headless: {not debug_mode})"
                )
                return driver
            else:
                self.logger.error(
                    "Failed to initialize Edge WebDriver with all available methods"
                )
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
        """Ensure webdriver is available."""
        if self.driver is None:
            self.driver = self._setup_driver()
        return self.driver is not None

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
                    if "name" in cookie and "value" in cookie:
                        try:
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
                        "X-Atlassian-Token": "no-check",  # Common Atlassian CSRF protection bypass
                    }
                )

                self.logger.debug(
                    f"Updated session with {len(selenium_cookies)} cookies from browser"
                )

                # Log important SSO/session cookie names for debugging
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

    def _login_to_jira(self) -> bool:
        """Login to Jira using SSO (same pattern as confluence_downloader.py)."""
        try:
            # Skip API token authentication and go directly to SSO (like Confluence)
            # since we know the corporate environment doesn't support API tokens
            self.logger.info("Attempting SSO authentication...")
            return self._enhanced_sso_auth()

        except Exception as e:
            self.logger.error(f"Login error: {str(e)}")
            return False

    def _enhanced_sso_auth(self) -> bool:
        """Enhanced SSO authentication using the same pattern as confluence_downloader.py."""
        try:
            if not self._ensure_driver():
                return False

            # Navigate to Jira login page - smart URL selection
            # Check if user specified a preferred login URL
            preferred_login_url = os.getenv("JIRA_LOGIN_URL")

            if preferred_login_url:
                # Use user-specified login URL directly
                login_urls = [preferred_login_url]
                self.logger.info(f"Using configured login URL: {preferred_login_url}")
            else:
                # Smart URL ordering - detect JIRA type and prioritize accordingly
                try:
                    # Quick check to detect JIRA type
                    test_response = requests.get(
                        f"{self.jira_url}/rest/api/2/serverInfo", timeout=5
                    )
                    if test_response.status_code == 200:
                        server_info = test_response.json()
                        version = server_info.get("version", "")
                        if "." in version and int(version.split(".")[0]) >= 8:
                            # JIRA Server/Data Center - prioritize server URLs
                            login_urls = [
                                f"{self.jira_url}/login.jsp",  # Classic JIRA Server (PRIORITY)
                                f"{self.jira_url}/secure/Dashboard.jspa",  # Direct to dashboard
                                f"{self.jira_url}/secure/MyJiraHome.jspa",  # Alternative dashboard
                                f"{self.jira_url}",  # Root URL (may auto-redirect)
                                f"{self.jira_url}/login",  # Standard Atlassian Cloud (LAST)
                            ]
                            self.logger.info(
                                f"Detected JIRA Server {version} - prioritizing server login URLs"
                            )
                        else:
                            # Default Cloud ordering
                            login_urls = [
                                f"{self.jira_url}/login",  # Standard Atlassian Cloud
                                f"{self.jira_url}/login.jsp",  # Classic JIRA Server
                                f"{self.jira_url}/secure/Dashboard.jspa",  # Direct to dashboard
                                f"{self.jira_url}",  # Root URL (may auto-redirect)
                                f"{self.jira_url}/secure/MyJiraHome.jspa",  # Alternative dashboard
                            ]
                except:
                    # Fallback to server-prioritized order if detection fails
                    login_urls = [
                        f"{self.jira_url}/login.jsp",  # Classic JIRA Server (PRIORITY)
                        f"{self.jira_url}/secure/Dashboard.jspa",  # Direct to dashboard
                        f"{self.jira_url}/secure/MyJiraHome.jspa",  # Alternative dashboard
                        f"{self.jira_url}",  # Root URL (may auto-redirect)
                        f"{self.jira_url}/login",  # Standard Atlassian Cloud (LAST)
                    ]
                    self.logger.info(
                        "Could not detect JIRA type - using server-prioritized URL order"
                    )

            successful_url = None
            for login_url in login_urls:
                self.logger.info(f"Trying login URL: {login_url}")

                try:
                    self.driver.get(login_url)
                    time.sleep(3)  # Give page time to load

                    # Check if we got a valid page (not a dead link)
                    page_title = self.driver.title.lower()
                    current_url = self.driver.current_url

                    if (
                        "dead link" in page_title
                        or "not found" in page_title
                        or "404" in page_title
                    ):
                        self.logger.warning(
                            f"Dead link detected for {login_url}: '{self.driver.title}'"
                        )
                        continue
                    elif (
                        "jira" in page_title
                        or "login" in page_title
                        or "sign" in page_title
                    ):
                        self.logger.info(
                            f"Successfully navigated to: {login_url} (Title: '{self.driver.title}')"
                        )
                        successful_url = login_url
                        break
                    elif self._is_already_logged_in():
                        self.logger.info(f"Already logged in via {login_url}")
                        successful_url = login_url
                        break
                    else:
                        self.logger.debug(
                            f"URL {login_url} responded but might not be correct login page: '{self.driver.title}'"
                        )
                        # Continue trying but keep this as a fallback
                        if not successful_url:
                            successful_url = login_url

                except Exception as e:
                    self.logger.warning(f"Failed to navigate to {login_url}: {str(e)}")
                    continue

            if not successful_url:
                self.logger.error(
                    "All login URLs failed - please check your JIRA_URL configuration"
                )
                return False

            self.logger.info(f"Using login URL: {successful_url}")

            # Wait for login form with increased timeout (same as Confluence)
            wait = WebDriverWait(self.driver, 30)

            try:
                # First, try standard Jira login (same pattern as Confluence)
                self.logger.debug("Attempting standard Jira login...")
                username_field = wait.until(
                    EC.presence_of_element_located((By.ID, "username"))
                )
                username_field.clear()
                username_field.send_keys(self.username)

                continue_button = wait.until(
                    EC.element_to_be_clickable((By.ID, "login-submit"))
                )
                continue_button.click()

                # Wait for password field and enter API token (if we have one)
                if self.api_token and self.api_token.strip():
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
                # If standard login fails, try SSO elements (same fallback as Confluence)
                self.logger.debug(
                    f"Standard login not found ({str(e)}), trying SSO elements..."
                )
                try:
                    # Look for common SSO elements with longer timeout (same approach as Confluence)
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

            # Enhanced login verification with longer timeout and better debugging
            try:
                self.logger.info("Waiting for SSO authentication to complete...")

                # More flexible success conditions
                success_conditions = [
                    EC.presence_of_element_located((By.ID, "jira")),
                    EC.presence_of_element_located((By.ID, "header")),
                    EC.presence_of_element_located((By.ID, "main")),
                    EC.presence_of_element_located((By.CLASS_NAME, "aui-header")),
                    EC.presence_of_element_located((By.CLASS_NAME, "jira-dashboard")),
                    EC.presence_of_element_located(
                        (By.CSS_SELECTOR, "[data-aui-component='header']")
                    ),
                    EC.presence_of_element_located((By.CSS_SELECTOR, ".aui-nav")),
                    EC.presence_of_element_located(
                        (By.XPATH, "//meta[@name='ajs-context-path']")
                    ),
                    # Additional success indicators
                    EC.presence_of_element_located(
                        (By.CSS_SELECTOR, "[data-test-id='global-navigation']")
                    ),
                    EC.presence_of_element_located((By.CSS_SELECTOR, "#jira-header")),
                    EC.presence_of_element_located(
                        (By.CSS_SELECTOR, ".atlassian-header")
                    ),
                ]

                # Extended timeout for SSO completion
                for attempt in range(90):  # 90 second timeout (was 30)
                    current_url = self.driver.current_url
                    page_title = self.driver.title

                    # Log progress every 10 seconds
                    if attempt % 10 == 0:
                        self.logger.info(
                            f"SSO Progress: {attempt}s - URL: {current_url[:100]}..."
                        )
                        self.logger.info(f"Page title: {page_title}")

                    # Check if we're back on Jira domain
                    if current_url.startswith(self.jira_url):
                        self.logger.info(
                            "Back on Jira domain - checking for success indicators..."
                        )

                        # Check success conditions
                        for condition in success_conditions:
                            try:
                                if condition(self.driver):
                                    self.logger.info("Successfully logged in to Jira")
                                    self._update_session_cookies()
                                    return True
                            except:
                                continue

                        # Try API-based verification if visual elements fail
                        try:
                            self._update_session_cookies()
                            test_url = f"{self.jira_url}/rest/api/2/myself"
                            response = self.session.get(test_url, timeout=10)
                            if response.status_code == 200:
                                self.logger.info(
                                    "Successfully logged in to Jira (API verification)"
                                )
                                return True
                        except:
                            pass

                    # Check for manual intervention needed
                    if attempt == 45:  # After 45 seconds
                        self.logger.warning("SSO taking longer than expected...")
                        self.logger.warning(f"Current URL: {current_url}")
                        self.logger.warning(
                            "If you see a login page, please complete the authentication manually"
                        )

                    time.sleep(1)

                # Final attempt with detailed logging
                self.logger.error("SSO authentication verification failed")
                self.logger.error(f"Final URL: {self.driver.current_url}")
                self.logger.error(f"Final page title: {self.driver.title}")

                # Try one more API check before giving up
                try:
                    self._update_session_cookies()
                    test_url = f"{self.jira_url}/rest/api/2/myself"
                    response = self.session.get(test_url, timeout=10)
                    if response.status_code == 200:
                        self.logger.info(
                            "Successfully logged in to Jira (final API check)"
                        )
                        return True
                    else:
                        self.logger.error(f"API test failed: {response.status_code}")
                except Exception as e:
                    self.logger.error(f"Final API check failed: {str(e)}")

                return False

            except Exception as e:
                self.logger.error(f"Error verifying login success: {str(e)}")
                return False

        except Exception as e:
            self.logger.error(f"Enhanced SSO authentication error: {str(e)}")
            return False

    def _is_sso_redirect(self, url: str) -> bool:
        """Check if current URL indicates an SSO redirect."""
        sso_indicators = [
            "sso",
            "saml",
            "adfs",
            "okta",
            "azure",
            "auth0",
            "onelogin",
            "login.microsoftonline.com",
            "accounts.google.com",
            "auth.company.com",
            "identity",
            "signin",
        ]
        url_lower = url.lower()
        jira_base = self.jira_url.lower()

        # If we're not on the main Jira domain, it's likely an SSO redirect
        if not url_lower.startswith(jira_base):
            self.logger.debug(f"URL not on Jira domain: {url}")
            return True

        # Check for SSO indicators in the URL
        for indicator in sso_indicators:
            if indicator in url_lower:
                self.logger.debug(f"Found SSO indicator '{indicator}' in URL")
                return True

        return False

    def _try_sso_button_click(self) -> bool:
        """Try to find and click SSO/SAML login buttons."""
        try:
            self.logger.debug("Looking for SSO login buttons...")

            # Extended list of SSO button selectors
            sso_selectors = [
                # Generic SSO buttons
                (By.CSS_SELECTOR, ".sso-button"),
                (By.CSS_SELECTOR, ".saml-button"),
                (By.CSS_SELECTOR, "[data-testid='sso-login']"),
                (By.ID, "sso-login"),
                (By.ID, "saml-login"),
                # Text-based buttons
                (
                    By.XPATH,
                    "//button[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'sso')]",
                ),
                (
                    By.XPATH,
                    "//a[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'sso')]",
                ),
                (
                    By.XPATH,
                    "//button[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'single sign')]",
                ),
                (
                    By.XPATH,
                    "//a[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'single sign')]",
                ),
                (
                    By.XPATH,
                    "//button[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'company login')]",
                ),
                (
                    By.XPATH,
                    "//a[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'company login')]",
                ),
                # Common corporate SSO patterns
                (By.CSS_SELECTOR, "[href*='sso']"),
                (By.CSS_SELECTOR, "[href*='saml']"),
                (By.CSS_SELECTOR, "[href*='adfs']"),
                (By.CSS_SELECTOR, "[onclick*='sso']"),
                # Atlassian-specific
                (By.CSS_SELECTOR, ".atlassian-sso"),
                (By.CSS_SELECTOR, "[data-provider='sso']"),
            ]

            for selector in sso_selectors:
                try:
                    elements = self.driver.find_elements(*selector)
                    for element in elements:
                        if element.is_displayed() and element.is_enabled():
                            element.text.strip().lower()
                            self.logger.info(
                                f"Found potential SSO button: '{element.text}' using selector {selector}"
                            )
                            element.click()
                            time.sleep(3)  # Wait for redirect

                            # Check if we were redirected
                            new_url = self.driver.current_url
                            if self._is_sso_redirect(new_url):
                                self.logger.info(
                                    f"SSO redirect detected after clicking button: {new_url}"
                                )
                                return True
                except Exception as e:
                    self.logger.debug(f"Error trying selector {selector}: {str(e)}")
                    continue

            self.logger.debug("No SSO buttons found")
            return False

        except Exception as e:
            self.logger.debug(f"SSO button click failed: {str(e)}")
            return False

    def _try_username_entry_sso(self) -> bool:
        """Try entering username to trigger SSO redirect."""
        try:
            self.logger.debug("Attempting username entry to trigger SSO...")

            # Look for username field
            username_selectors = [
                (By.ID, "login-form-username"),
                (By.ID, "username"),
                (By.NAME, "username"),
                (By.CSS_SELECTOR, "input[type='text'][name*='user']"),
                (By.CSS_SELECTOR, "input[type='email']"),
                (By.CSS_SELECTOR, "input[placeholder*='username']"),
                (By.CSS_SELECTOR, "input[placeholder*='email']"),
            ]

            username_field = None
            for selector in username_selectors:
                try:
                    elements = self.driver.find_elements(*selector)
                    for element in elements:
                        if element.is_displayed() and element.is_enabled():
                            username_field = element
                            self.logger.debug(
                                f"Found username field with selector: {selector}"
                            )
                            break
                    if username_field:
                        break
                except:
                    continue

            if not username_field:
                self.logger.debug("No username field found")
                return False

            # Enter username
            username_field.clear()
            username_field.send_keys(self.username)
            time.sleep(2)

            # Look for and click continue/next button or press Enter
            continue_buttons = [
                (By.ID, "continue"),
                (By.ID, "next"),
                (By.CSS_SELECTOR, "button[type='submit']"),
                (By.CSS_SELECTOR, "input[type='submit']"),
                (
                    By.XPATH,
                    "//button[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'continue')]",
                ),
                (
                    By.XPATH,
                    "//button[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'next')]",
                ),
                (
                    By.XPATH,
                    "//button[contains(translate(text(), 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'), 'sign in')]",
                ),
            ]

            button_clicked = False
            for selector in continue_buttons:
                try:
                    elements = self.driver.find_elements(*selector)
                    for element in elements:
                        if element.is_displayed() and element.is_enabled():
                            self.logger.debug(
                                f"Clicking continue button: {element.text}"
                            )
                            element.click()
                            button_clicked = True
                            break
                    if button_clicked:
                        break
                except:
                    continue

            # If no button found, try pressing Enter
            if not button_clicked:
                from selenium.webdriver.common.keys import Keys

                username_field.send_keys(Keys.RETURN)
                self.logger.debug("Pressed Enter on username field")

            time.sleep(5)  # Wait for potential SSO redirect

            # Check if we were redirected to SSO
            new_url = self.driver.current_url
            if self._is_sso_redirect(new_url):
                self.logger.info(
                    f"SSO redirect triggered after username entry: {new_url}"
                )
                return True

            return False

        except Exception as e:
            self.logger.debug(f"Username entry SSO failed: {str(e)}")
            return False

    def _wait_for_sso_completion(self, timeout: int = 120) -> bool:
        """Wait for SSO authentication to complete with enhanced detection."""
        try:
            self.logger.info(
                f"Waiting up to {timeout} seconds for SSO authentication to complete..."
            )

            start_time = time.time()
            last_url = ""
            url_stable_count = 0

            while time.time() - start_time < timeout:
                try:
                    current_url = self.driver.current_url

                    # Log URL changes for debugging
                    if current_url != last_url:
                        self.logger.debug(f"URL changed to: {current_url}")
                        last_url = current_url
                        url_stable_count = 0
                    else:
                        url_stable_count += 1

                    # Check if we're back on Jira and logged in
                    if current_url.startswith(self.jira_url):
                        self.logger.debug(
                            "Back on Jira domain, checking login status..."
                        )
                        if self._is_already_logged_in():
                            self.logger.info(
                                "✅ SSO authentication completed successfully!"
                            )
                            self._update_session_cookies()
                            return True

                    # Check for common SSO completion indicators
                    try:
                        page_source = self.driver.page_source.lower()
                        success_indicators = [
                            "authentication successful",
                            "login successful",
                            "welcome",
                            "dashboard",
                            "atlassian",
                        ]

                        for indicator in success_indicators:
                            if indicator in page_source and "error" not in page_source:
                                self.logger.debug(
                                    f"Found success indicator: {indicator}"
                                )
                                # Wait a bit more and check if we're on Jira
                                time.sleep(5)
                                if self.driver.current_url.startswith(self.jira_url):
                                    return self._is_already_logged_in()
                    except:
                        pass  # Page source might not be accessible during redirects

                    # If URL has been stable for a while, check for manual intervention needs
                    if url_stable_count > 10:  # Stable for ~20 seconds
                        page_title = self.driver.title.lower()
                        if any(
                            keyword in page_title
                            for keyword in ["login", "sign in", "authentication"]
                        ):
                            self.logger.warning(
                                f"SSO might require manual intervention. Current page: {page_title}"
                            )
                            self.logger.warning(f"URL: {current_url}")
                            # Continue waiting in case user completes it manually

                    time.sleep(2)

                except Exception as e:
                    self.logger.debug(f"Error during SSO wait: {str(e)}")
                    time.sleep(2)
                    continue

            self.logger.error(f"SSO authentication timed out after {timeout} seconds")
            self.logger.error(f"Final URL: {self.driver.current_url}")
            return False

        except Exception as e:
            self.logger.error(f"Error waiting for SSO completion: {str(e)}")
            return False

    def _try_api_token_auth(self) -> bool:
        """Try authentication using API token directly."""
        try:
            import base64

            # Create basic auth header
            credentials = f"{self.username}:{self.api_token}"
            encoded_credentials = base64.b64encode(credentials.encode()).decode()

            # Set up session with basic auth
            self.session.headers.update(
                {
                    "Authorization": f"Basic {encoded_credentials}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                }
            )

            # Test the authentication
            test_url = f"{self.jira_url}/rest/api/2/myself"
            response = self.session.get(test_url)

            if response.status_code == 200:
                self.logger.info("✅ API token authentication successful")
                return True
            else:
                self.logger.warning(
                    f"API token auth failed: {response.status_code} - {response.text[:200]}"
                )
                return False

        except Exception as e:
            self.logger.error(f"API token authentication error: {str(e)}")
            return False

    def _try_sso_web_auth(self) -> bool:
        """Try SSO web authentication using browser."""
        try:
            if not self._ensure_driver():
                return False

            # Navigate to Jira login page
            login_url = f"{self.jira_url}/login.jsp"
            self.logger.info(f"Navigating to Jira login page: {login_url}")

            try:
                self.driver.get(login_url)
                time.sleep(3)  # Give page time to load
            except Exception as e:
                self.logger.error(f"Failed to navigate to Jira login page: {str(e)}")
                return False

            # Check if already logged in
            if self._is_already_logged_in():
                self.logger.info("Already logged in to Jira")
                return True

            # Wait for login elements with extended timeout
            wait = WebDriverWait(self.driver, 45)

            # Try different authentication flows
            if self._try_standard_login(wait):
                return True
            elif self._try_sso_login():
                return True
            elif self._try_corporate_sso():
                return True
            else:
                self.logger.error("All authentication methods failed")
                return False

        except Exception as e:
            self.logger.error(f"SSO web authentication error: {str(e)}")
            return False

    def _is_already_logged_in(self) -> bool:
        """Check if already logged in to Jira."""
        try:
            # Look for Jira-specific logged-in indicators
            logged_in_indicators = [
                (By.ID, "jira"),
                (By.ID, "header"),
                (By.CLASS_NAME, "aui-header"),
                (By.CLASS_NAME, "jira-dashboard"),
                (By.CSS_SELECTOR, "[data-aui-component='header']"),
                (By.CSS_SELECTOR, ".aui-nav"),
                (By.XPATH, "//meta[@name='ajs-context-path']"),
            ]

            for locator in logged_in_indicators:
                try:
                    if self.driver.find_elements(*locator):
                        self.logger.debug(f"Found logged-in indicator: {locator}")
                        return True
                except:
                    continue

            return False

        except Exception as e:
            self.logger.debug(f"Error checking login status: {str(e)}")
            return False

    def _try_standard_login(self, wait) -> bool:
        """Try standard Jira login form."""
        try:
            self.logger.debug("Attempting standard Jira login...")

            # Look for username field
            username_selectors = [
                (By.ID, "login-form-username"),
                (By.ID, "username"),
                (By.NAME, "username"),
                (By.CSS_SELECTOR, "input[type='text'][name*='user']"),
                (By.CSS_SELECTOR, "input[type='email']"),
            ]

            username_field = None
            for selector in username_selectors:
                try:
                    username_field = wait.until(
                        EC.presence_of_element_located(selector)
                    )
                    self.logger.debug(f"Found username field with selector: {selector}")
                    break
                except TimeoutException:
                    continue

            if not username_field:
                self.logger.debug("No username field found for standard login")
                return False

            # Enter username
            username_field.clear()
            username_field.send_keys(self.username)

            # Look for password field if we have API token
            if self.api_token and self.api_token.strip():
                password_selectors = [
                    (By.ID, "login-form-password"),
                    (By.ID, "password"),
                    (By.NAME, "password"),
                    (By.CSS_SELECTOR, "input[type='password']"),
                ]

                password_field = None
                for selector in password_selectors:
                    try:
                        password_field = self.driver.find_element(*selector)
                        break
                    except:
                        continue

                if password_field:
                    password_field.clear()
                    password_field.send_keys(self.api_token)

            # Look for submit button
            submit_selectors = [
                (By.ID, "login"),
                (By.ID, "login-submit"),
                (By.CSS_SELECTOR, "button[type='submit']"),
                (By.CSS_SELECTOR, "input[type='submit']"),
                (By.CSS_SELECTOR, ".login-button"),
            ]

            for selector in submit_selectors:
                try:
                    submit_button = self.driver.find_element(*selector)
                    if submit_button.is_displayed() and submit_button.is_enabled():
                        submit_button.click()
                        self.logger.debug(f"Clicked submit button: {selector}")
                        break
                except:
                    continue

            # Wait for login completion
            return self._wait_for_login_completion()

        except Exception as e:
            self.logger.debug(f"Standard login failed: {str(e)}")
            return False

    def _try_sso_login(self) -> bool:
        """Try SSO-specific login elements."""
        try:
            self.logger.debug("Attempting SSO login...")

            # Look for SSO-specific elements
            sso_selectors = [
                (By.CSS_SELECTOR, ".sso-button"),
                (By.CSS_SELECTOR, ".saml-button"),
                (By.CSS_SELECTOR, "[data-testid='sso-login']"),
                (By.ID, "sso-login"),
                (By.XPATH, "//button[contains(text(), 'SSO')]"),
                (By.XPATH, "//button[contains(text(), 'Single Sign')]"),
                (By.XPATH, "//a[contains(text(), 'SSO')]"),
                (By.XPATH, "//a[contains(text(), 'Single Sign')]"),
            ]

            for selector in sso_selectors:
                try:
                    elements = self.driver.find_elements(*selector)
                    for element in elements:
                        if element.is_displayed():
                            element.click()
                            self.logger.debug(f"Clicked SSO element: {selector}")
                            time.sleep(3)  # Wait for SSO redirect

                            if self._wait_for_login_completion():
                                return True
                except:
                    continue

            return False

        except Exception as e:
            self.logger.debug(f"SSO login failed: {str(e)}")
            return False

    def _try_corporate_sso(self) -> bool:
        """Try corporate SSO patterns (auto-redirect, etc.)."""
        try:
            self.logger.debug("Checking for corporate SSO patterns...")

            # Wait for potential auto-redirects
            time.sleep(5)

            # Check if we got redirected to an SSO provider
            current_url = self.driver.current_url
            self.logger.debug(f"Current URL after wait: {current_url}")

            # Look for common SSO provider indicators
            sso_indicators = [
                "sso",
                "saml",
                "adfs",
                "okta",
                "azure",
                "auth0",
                "onelogin",
            ]
            if any(indicator in current_url.lower() for indicator in sso_indicators):
                self.logger.info(f"Detected SSO provider in URL: {current_url}")

                # Wait longer for SSO completion
                self.logger.info("Waiting for SSO authentication to complete...")
                return self._wait_for_login_completion(timeout=60)

            # Check if already completed
            return self._is_already_logged_in()

        except Exception as e:
            self.logger.debug(f"Corporate SSO check failed: {str(e)}")
            return False

    def _wait_for_login_completion(self, timeout: int = 30) -> bool:
        """Wait for login to complete and verify success."""
        try:
            self.logger.debug(f"Waiting for login completion (timeout: {timeout}s)...")

            for attempt in range(timeout):
                try:
                    if self._is_already_logged_in():
                        self.logger.info("✅ Login completed successfully")
                        return True

                    # Check for error messages
                    error_selectors = [
                        (By.CLASS_NAME, "error"),
                        (By.CLASS_NAME, "aui-message-error"),
                        (By.CSS_SELECTOR, ".error-message"),
                        (
                            By.XPATH,
                            "//*[contains(text(), 'error') or contains(text(), 'Error')]",
                        ),
                    ]

                    for selector in error_selectors:
                        try:
                            error_elements = self.driver.find_elements(*selector)
                            for element in error_elements:
                                if element.is_displayed() and element.text.strip():
                                    self.logger.warning(
                                        f"Login error detected: {element.text}"
                                    )
                        except:
                            continue

                    time.sleep(1)

                except Exception as e:
                    self.logger.debug(f"Error during login check: {str(e)}")
                    time.sleep(1)

            self.logger.error(f"Login did not complete within {timeout} seconds")
            return False

        except Exception as e:
            self.logger.error(f"Error waiting for login completion: {str(e)}")
            return False

    def _ensure_authenticated(self) -> bool:
        """Ensure we have a valid authenticated session (same pattern as confluence_downloader.py)."""
        try:
            # Try to access a protected endpoint (using same pattern as Confluence)
            test_url = f"{self.jira_url}/rest/api/2/myself"
            response = self.session.get(test_url)

            if response.status_code == 200:
                self.logger.debug("Session is valid")
                return True

            self.logger.debug(
                f"Session check failed with status {response.status_code}"
            )

            # Try to refresh the session (same pattern as Confluence)
            if self._login_to_jira():
                self._update_session_cookies()

                # Verify the session again
                response = self.session.get(test_url)
                return response.status_code == 200

            return False

        except Exception as e:
            self.logger.error(f"Error checking session: {str(e)}")
            return False

    def _api_request(self, endpoint: str, params: Dict = None) -> Optional[Dict]:
        """Make an authenticated API request to Jira."""
        if not self._ensure_authenticated():
            self.logger.error("Failed to authenticate with Jira")
            return None

        try:
            url = f"{self.jira_url}/rest/api/2/{endpoint}"

            headers = {
                "Referer": f"{self.jira_url}/",
                "Origin": self.jira_url,
                "X-Atlassian-Token": "no-check",
            }

            response = self.session.get(url, params=params or {}, headers=headers)

            if response.status_code == 200:
                return response.json()
            else:
                self.logger.error(
                    f"API request failed: {response.status_code} - {response.text}"
                )
                return None

        except Exception as e:
            self.logger.error(f"Error making API request to {endpoint}: {str(e)}")
            return None

    def get_issue_details(self, issue_key: str) -> Optional[Dict]:
        """Get detailed information for a specific issue including comments and links."""
        params = {"expand": "changelog,renderedFields,comments,issuelinks"}
        return self._api_request(f"issue/{issue_key}", params)

    def get_issue_comments(self, issue_key: str) -> List[Dict]:
        """Get all comments for a specific issue."""
        response = self._api_request(f"issue/{issue_key}/comment")
        return response.get("comments", []) if response else []

    def get_linked_issues(self, issue_key: str) -> List[Dict]:
        """Get issues linked to a specific issue (single level)."""
        issue_details = self.get_issue_details(issue_key)
        if not issue_details:
            return []

        linked_issues = []
        issue_links = issue_details.get("fields", {}).get("issuelinks", [])

        for link in issue_links:
            link_info = {
                "link_type": link.get("type", {}).get("name", "Unknown"),
                "direction": "outward" if "outwardIssue" in link else "inward",
            }

            # Get the linked issue information
            if "outwardIssue" in link:
                linked_issue = link["outwardIssue"]
                link_info["description"] = link.get("type", {}).get(
                    "outward", "links to"
                )
            else:
                linked_issue = link["inwardIssue"]
                link_info["description"] = link.get("type", {}).get(
                    "inward", "is linked from"
                )

            link_info.update(
                {
                    "key": linked_issue.get("key", "Unknown"),
                    "summary": linked_issue.get("fields", {}).get(
                        "summary", "No summary"
                    ),
                    "status": linked_issue.get("fields", {})
                    .get("status", {})
                    .get("name", "Unknown"),
                }
            )

            linked_issues.append(link_info)

        return linked_issues

    def get_linked_issues_recursive(
        self, issue_key: str, max_depth: int = 3, visited: Optional[set] = None
    ) -> Dict[str, Any]:
        """Get issues linked to a specific issue recursively with full details.

        Args:
            issue_key: The key of the issue to get linked issues for
            max_depth: Maximum depth to follow linked issues (default: 3)
            visited: Set of visited issue keys to prevent infinite loops

        Returns:
            Dictionary containing the issue tree with all linked issues and their details
        """
        if visited is None:
            visited = set()

        if issue_key in visited or max_depth <= 0:
            return {"key": issue_key, "visited": True}

        visited.add(issue_key)

        # Get full details of the current issue
        issue_details = self.get_issue_details(issue_key)
        if not issue_details:
            return {"key": issue_key, "error": "Issue not found or not accessible"}

        fields = issue_details.get("fields", {})

        # Build comprehensive issue information
        issue_info = {
            "key": issue_key,
            "summary": fields.get("summary", "No summary"),
            "description": fields.get("description", "No description"),
            "status": fields.get("status", {}).get("name", "Unknown"),
            "priority": fields.get("priority", {}).get("name", "Unknown"),
            "issue_type": fields.get("issuetype", {}).get("name", "Unknown"),
            "assignee": (
                fields.get("assignee", {}).get("displayName", "Unassigned")
                if fields.get("assignee")
                else "Unassigned"
            ),
            "reporter": (
                fields.get("reporter", {}).get("displayName", "Unknown")
                if fields.get("reporter")
                else "Unknown"
            ),
            "created": fields.get("created", "Unknown"),
            "updated": fields.get("updated", "Unknown"),
            "project": fields.get("project", {}).get("key", "Unknown"),
            "labels": fields.get("labels", []),
            "components": [c.get("name", "") for c in fields.get("components", [])],
            "resolution": (
                fields.get("resolution", {}).get("name", "Unresolved")
                if fields.get("resolution")
                else "Unresolved"
            ),
            "linked_issues": [],
            "comments_count": 0,
            "recent_comments": [],
        }

        # Add comments information
        comments = self.get_issue_comments(issue_key)
        issue_info["comments_count"] = len(comments)
        issue_info["recent_comments"] = comments[-3:] if comments else []

        # Get direct linked issues
        issue_links = fields.get("issuelinks", [])

        for link in issue_links:
            link_type = link.get("type", {}).get("name", "Unknown")

            # Determine linked issue and direction
            if "outwardIssue" in link:
                linked_issue = link["outwardIssue"]
                direction = "outward"
                description = link.get("type", {}).get("outward", "links to")
            else:
                linked_issue = link["inwardIssue"]
                direction = "inward"
                description = link.get("type", {}).get("inward", "is linked from")

            linked_key = linked_issue.get("key", "Unknown")

            # Recursively get linked issue details if not visited and depth allows
            if linked_key not in visited and max_depth > 1:
                linked_issue_details = self.get_linked_issues_recursive(
                    linked_key, max_depth - 1, visited
                )
            else:
                # Just basic info if already visited or at max depth
                linked_issue_details = {
                    "key": linked_key,
                    "summary": linked_issue.get("fields", {}).get(
                        "summary", "No summary"
                    ),
                    "status": linked_issue.get("fields", {})
                    .get("status", {})
                    .get("name", "Unknown"),
                    "visited": linked_key in visited,
                }

            link_info = {
                "link_type": link_type,
                "direction": direction,
                "description": description,
                "linked_issue": linked_issue_details,
            }

            issue_info["linked_issues"].append(link_info)

        return issue_info

    def _build_filtered_jql(
        self, base_jql: str = "", additional_filters: List[str] = None
    ) -> str:
        """Build a JQL query with applied project and status filters.

        Args:
            base_jql: Base JQL query to extend with filters
            additional_filters: Additional JQL filter clauses to add

        Returns:
            Complete JQL query string with filters applied
        """
        filters = []

        # Add project filter if configured
        if self.filter_projects:
            if len(self.filter_projects) == 1:
                filters.append(f"project = {self.filter_projects[0]}")
            else:
                project_list = ", ".join(self.filter_projects)
                filters.append(f"project in ({project_list})")

        # Add status filter if configured
        if self.filter_statuses:
            if len(self.filter_statuses) == 1:
                filters.append(f"status = '{self.filter_statuses[0]}'")
            else:
                status_list = "', '".join(self.filter_statuses)
                filters.append(f"status in ('{status_list}')")

        # Add any additional filters
        if additional_filters:
            filters.extend(additional_filters)

        # Combine base JQL with filters
        if base_jql and filters:
            return f"{base_jql} AND {' AND '.join(filters)}"
        elif filters:
            return " AND ".join(filters)
        else:
            return base_jql

    def get_filtered_project_keys(self) -> List[str]:
        """Get project keys that match the current filters.

        Returns:
            List of project keys to process based on current filter configuration
        """
        if self.filter_projects:
            # Validate that filtered projects exist
            all_projects = self.get_all_projects()
            available_keys = {p.get("key") for p in all_projects if p.get("key")}

            valid_projects = []
            for project_key in self.filter_projects:
                if project_key in available_keys:
                    valid_projects.append(project_key)
                else:
                    self.logger.warning(
                        f"Filtered project '{project_key}' not found or not accessible"
                    )

            return valid_projects
        else:
            # Return all available projects
            all_projects = self.get_all_projects()
            return [
                project.get("key") for project in all_projects if project.get("key")
            ]

    def _ensure_output_directory(self):
        """Ensure the output directory structure exists."""
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            os.makedirs(
                os.path.join(self.output_dir, "issues_text_by_project"), exist_ok=True
            )
            self.logger.debug(f"Output directory structure created: {self.output_dir}")
        except Exception as e:
            self.logger.error(f"Failed to create output directory: {e}")

    def _save_text_file(self, content: str, filename: str, subfolder: str = "") -> str:
        """Save text content to a file in the output directory."""
        try:
            if subfolder:
                file_path = os.path.join(self.output_dir, subfolder, filename)
                os.makedirs(os.path.dirname(file_path), exist_ok=True)
            else:
                file_path = os.path.join(self.output_dir, filename)

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)

            self.logger.debug(f"Saved text data to: {file_path}")
            return file_path
        except Exception as e:
            self.logger.error(f"Failed to save text file {filename}: {e}")
            return ""

    def _format_issue_as_text(self, issue: Dict[str, Any]) -> str:
        """Format a single Jira issue as readable text."""
        try:
            fields = issue.get("fields", {})
            key = issue.get("key", "UNKNOWN")

            # Basic information
            summary = fields.get("summary", "No summary")
            description = fields.get("description", "No description")

            # Status and metadata
            status = fields.get("status", {}).get("name", "Unknown")
            priority = fields.get("priority", {}).get("name", "Unknown")
            issue_type = fields.get("issuetype", {}).get("name", "Unknown")
            resolution = (
                fields.get("resolution", {}).get("name", "Unresolved")
                if fields.get("resolution")
                else "Unresolved"
            )

            # People
            assignee = (
                fields.get("assignee", {}).get("displayName", "Unassigned")
                if fields.get("assignee")
                else "Unassigned"
            )
            reporter = (
                fields.get("reporter", {}).get("displayName", "Unknown")
                if fields.get("reporter")
                else "Unknown"
            )

            # Dates
            created = fields.get("created", "Unknown")
            updated = fields.get("updated", "Unknown")

            # Format dates for readability
            try:
                if created != "Unknown":
                    created_dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
                    created = created_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            except:
                pass

            try:
                if updated != "Unknown":
                    updated_dt = datetime.fromisoformat(updated.replace("Z", "+00:00"))
                    updated = updated_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            except:
                pass

            # Components and labels
            components = [comp.get("name", "") for comp in fields.get("components", [])]
            labels = fields.get("labels", [])

            # Build the text format
            text_content = f"""
================================================================================
ISSUE: {key}
================================================================================

SUMMARY: {summary}

TYPE: {issue_type}
STATUS: {status}
PRIORITY: {priority}
RESOLUTION: {resolution}

ASSIGNEE: {assignee}
REPORTER: {reporter}

CREATED: {created}
UPDATED: {updated}

DESCRIPTION:
{'-' * 40}
{description}
{'-' * 40}
"""

            # Add components if available
            if components:
                text_content += f"\nCOMPONENTS: {', '.join(components)}"

            # Add labels if available
            if labels:
                text_content += f"\nLABELS: {', '.join(labels)}"

            # Add comments if available
            comments_data = issue.get("comments_data", {})
            if comments_data and comments_data.get("total_comments", 0) > 0:
                text_content += (
                    f"\n\nCOMMENTS ({comments_data['total_comments']} total):"
                )
                text_content += "\n" + "=" * 50

                recent_comments = comments_data.get("recent_comments", [])
                for comment in recent_comments[-3:]:  # Show last 3 comments
                    author = comment.get("author", {}).get("displayName", "Unknown")
                    created = comment.get("created", "Unknown")
                    body = comment.get("body", "No content")

                    try:
                        if created != "Unknown":
                            created_dt = datetime.fromisoformat(
                                created.replace("Z", "+00:00")
                            )
                            created = created_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
                    except:
                        pass

                    text_content += f"\n\n[{author}] - {created}\n{body}\n{'-' * 30}"

            # Add linked issues if available - handle both formats
            linked_issues = issue.get("linked_issues_data", [])
            linked_issues_recursive = issue.get("linked_issues_recursive", [])

            # Use recursive format if available, otherwise use basic format
            if linked_issues_recursive:
                text_content += (
                    f"\n\nLINKED ISSUES ({len(linked_issues_recursive)} total):"
                )
                text_content += "\n" + "=" * 50

                for link in linked_issues_recursive:
                    link_type = link.get("link_type", "Unknown")
                    link.get("direction", "unknown")
                    description = link.get("description", "links to")
                    linked_issue = link.get("linked_issue", {})
                    linked_key = linked_issue.get("key", "Unknown")
                    linked_summary = linked_issue.get("summary", "No summary")
                    linked_status = linked_issue.get("status", "Unknown")

                    text_content += f"\n• {description} {linked_key} [{linked_status}]: {linked_summary}"

                    # Show nested linked issues if they exist (one level deep)
                    nested_links = linked_issue.get("linked_issues", [])
                    if nested_links:
                        for nested_link in nested_links[
                            :3
                        ]:  # Show first 3 nested links
                            nested_linked_issue = nested_link.get("linked_issue", {})
                            nested_key = nested_linked_issue.get("key", "Unknown")
                            nested_summary = nested_linked_issue.get(
                                "summary", "No summary"
                            )
                            nested_desc = nested_link.get("description", "links to")
                            text_content += f"\n    └─ {nested_desc} {nested_key}: {nested_summary[:50]}..."

            elif linked_issues:
                text_content += f"\n\nLINKED ISSUES ({len(linked_issues)} total):"
                text_content += "\n" + "=" * 50

                for link in linked_issues:
                    link_type = link.get("description", "links to")
                    linked_key = link.get("key", "Unknown")
                    linked_summary = link.get("summary", "No summary")
                    text_content += f"\n• {link_type} {linked_key}: {linked_summary}"

            text_content += "\n\n" + "=" * 80 + "\n"

            return text_content

        except Exception as e:
            self.logger.error(f"Error formatting issue as text: {e}")
            return f"ERROR: Could not format issue {issue.get('key', 'UNKNOWN')}: {str(e)}\n"

    def _save_issues_as_text(
        self, issues_data: Dict[str, Any], output_format: str = "individual"
    ) -> Dict[str, str]:
        """Save issues as text files.

        Args:
            issues_data: Dictionary containing project issues data
            output_format: 'individual' (one file per issue) or 'combined' (all issues in one file)

        Returns:
            Dictionary with file paths of saved files
        """
        saved_files = {}
        project_key = issues_data.get("project_key", "UNKNOWN")
        issues = issues_data.get("issues", [])

        if not issues:
            self.logger.warning(f"No issues found for project {project_key}")
            return saved_files

        try:
            # Create text subfolder
            text_subfolder = f"issues_text_by_project"

            if output_format == "individual":
                # Save each issue as a separate text file
                project_subfolder = os.path.join(text_subfolder, project_key)

                for issue in issues:
                    issue_key = issue.get("key", "UNKNOWN")
                    # Clean the issue key for filename (replace special characters)
                    safe_issue_key = (
                        issue_key.replace("/", "_").replace("\\", "_").replace(":", "_")
                    )

                    text_content = self._format_issue_as_text(issue)
                    filename = f"{safe_issue_key}.txt"

                    file_path = self._save_text_file(
                        text_content, filename, project_subfolder
                    )
                    if file_path:
                        saved_files[f"issue_{issue_key}"] = file_path

                self.logger.info(
                    f"Saved {len(issues)} individual issue text files for project {project_key}"
                )

                # Download linked issues as separate files if linked issues depth > 0
                if self.linked_issues_depth > 0:
                    linked_files = self._download_and_save_linked_issues(issues)
                    saved_files.update(linked_files)

            else:
                # Combined format - save all issues in one file
                all_text_content = []
                for issue in issues:
                    text_content = self._format_issue_as_text(issue)
                    all_text_content.append(text_content)

                combined_content = "\n".join(all_text_content)
                filename = f"{project_key}_all_issues.txt"

                file_path = self._save_text_file(
                    combined_content, filename, text_subfolder
                )
                if file_path:
                    saved_files[f"project_{project_key}_combined"] = file_path

                self.logger.info(
                    f"Saved combined issue text file for project {project_key}"
                )

                # Download linked issues for combined format too
                if self.linked_issues_depth > 0:
                    linked_files = self._download_and_save_linked_issues(issues)
                    saved_files.update(linked_files)

        except Exception as e:
            self.logger.error(
                f"Error saving issues as text for project {project_key}: {e}"
            )

        return saved_files

    def _download_and_save_linked_issues(self, issues: List[Dict]) -> Dict[str, str]:
        """Extract linked issue keys and download them as separate text files.

        Args:
            issues: List of issues with linked_issues_recursive data

        Returns:
            Dictionary with file paths of saved linked issue files
        """
        saved_files = {}
        linked_issue_keys = set()

        try:
            # Extract all linked issue keys from the issues
            for issue in issues:
                self._extract_linked_issue_keys(issue, linked_issue_keys)

            if not linked_issue_keys:
                self.logger.debug("No linked issues found to download")
                return saved_files

            self.logger.info(
                f"Found {len(linked_issue_keys)} linked issues to download"
            )

            # Download each linked issue
            downloaded_count = 0
            for linked_key in linked_issue_keys:
                try:
                    # Get full issue details
                    issue_details = self.get_issue_details(linked_key)
                    if not issue_details:
                        self.logger.warning(
                            f"Could not retrieve details for linked issue: {linked_key}"
                        )
                        continue

                    # Add comments and linked issues data (but don't go recursive to avoid infinite loops)
                    comments = self.get_issue_comments(linked_key)
                    issue_details["comments_data"] = {
                        "total_comments": len(comments),
                        "recent_comments": comments[-3:] if comments else [],
                    }

                    # Add basic linked issues (non-recursive to avoid loops)
                    basic_linked_issues = self.get_linked_issues(linked_key)
                    issue_details["linked_issues_data"] = basic_linked_issues

                    # Determine project folder for this linked issue
                    linked_project = (
                        issue_details.get("fields", {})
                        .get("project", {})
                        .get("key", "UNKNOWN")
                    )

                    # Save as text file in appropriate project folder
                    text_subfolder = f"issues_text_by_project"
                    project_subfolder = os.path.join(text_subfolder, linked_project)

                    safe_issue_key = (
                        linked_key.replace("/", "_")
                        .replace("\\", "_")
                        .replace(":", "_")
                    )
                    filename = f"{safe_issue_key}.txt"

                    text_content = self._format_issue_as_text(issue_details)
                    file_path = self._save_text_file(
                        text_content, filename, project_subfolder
                    )

                    if file_path:
                        saved_files[f"linked_issue_{linked_key}"] = file_path
                        downloaded_count += 1
                        self.logger.debug(
                            f"Downloaded linked issue: {linked_key} -> {file_path}"
                        )

                except Exception as e:
                    self.logger.warning(
                        f"Error downloading linked issue {linked_key}: {e}"
                    )
                    continue

            if downloaded_count > 0:
                self.logger.info(
                    f"Successfully downloaded {downloaded_count} linked issues as separate files"
                )

        except Exception as e:
            self.logger.error(f"Error in _download_and_save_linked_issues: {e}")

        return saved_files

    def _extract_linked_issue_keys(
        self, issue: Dict, linked_keys: set, visited: set = None
    ) -> None:
        """Recursively extract all linked issue keys from an issue's linked_issues_recursive data.

        Args:
            issue: Issue dictionary with linked_issues_recursive data
            linked_keys: Set to collect unique linked issue keys
            visited: Set to track visited issues and avoid infinite loops
        """
        if visited is None:
            visited = set()

        issue_key = issue.get("key", "")
        if issue_key in visited:
            return

        visited.add(issue_key)

        # Check both recursive and basic linked issues formats
        linked_issues_recursive = issue.get("linked_issues_recursive", [])
        linked_issues_data = issue.get("linked_issues_data", [])

        # Extract from recursive format
        for link in linked_issues_recursive:
            linked_issue = link.get("linked_issue", {})
            linked_key = linked_issue.get("key", "")
            if linked_key and linked_key != issue_key:  # Don't include self
                linked_keys.add(linked_key)
                # Recursively extract from nested linked issues
                self._extract_linked_issue_keys(linked_issue, linked_keys, visited)

        # Extract from basic format
        for link in linked_issues_data:
            linked_key = link.get("key", "")
            if linked_key and linked_key != issue_key:  # Don't include self
                linked_keys.add(linked_key)

    def _create_metadata_summary(self, project_keys: List[str]) -> str:
        """Create a text summary of Jira metadata."""
        try:
            summary = f"""
JIRA METADATA SUMMARY
===============================================================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Jira URL: {self.jira_url}
Selected Projects: {', '.join(project_keys)}

ISSUE TYPES:
{'-' * 40}
"""
            issue_types = self.get_issue_types()
            for itype in issue_types:
                summary += f"• {itype.get('name', 'Unknown')}: {itype.get('description', 'No description')}\n"

            summary += f"\nPRIORITIES:\n{'-' * 40}\n"
            priorities = self.get_priorities()
            for priority in priorities:
                summary += f"• {priority.get('name', 'Unknown')}\n"

            summary += f"\nSTATUSES:\n{'-' * 40}\n"
            statuses = self.get_statuses()
            for status in statuses:
                summary += f"• {status.get('name', 'Unknown')}\n"

            summary += f"\nCUSTOM FIELDS:\n{'-' * 40}\n"
            custom_fields = self.get_custom_fields()
            custom_only = [f for f in custom_fields if f.get("custom", False)]
            for field in custom_only[:20]:  # Limit to first 20
                field_type = field.get("schema", {}).get("type", "Unknown")
                summary += f"• {field.get('name', 'Unknown')} ({field_type})\n"

            if len(custom_only) > 20:
                summary += f"... and {len(custom_only) - 20} more custom fields\n"

            summary += f"\n{'-' * 80}\n"

            return summary

        except Exception as e:
            self.logger.error(f"Error creating metadata summary: {e}")
            return f"Error creating metadata summary: {str(e)}\n"

    def _create_projects_summary(self, selected_projects: List[Dict]) -> str:
        """Create a text summary of selected projects."""
        try:
            summary = f"""
SELECTED PROJECTS SUMMARY
===============================================================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Total Projects: {len(selected_projects)}

"""
            for project in selected_projects:
                key = project.get("key", "Unknown")
                name = project.get("name", "Unknown")
                description = project.get("description", "No description")
                project_type = project.get("projectTypeKey", "Unknown")
                lead = (
                    project.get("lead", {}).get("displayName", "Unknown")
                    if project.get("lead")
                    else "Unknown"
                )

                summary += f"PROJECT: {key}\n"
                summary += f"Name: {name}\n"
                summary += f"Type: {project_type}\n"
                summary += f"Lead: {lead}\n"
                summary += f"Description: {description}\n"
                summary += f"{'-' * 60}\n"

            summary += f"\n{'-' * 80}\n"

            return summary

        except Exception as e:
            self.logger.error(f"Error creating projects summary: {e}")
            return f"Error creating projects summary: {str(e)}\n"

    def _create_pull_summary(
        self,
        project_keys: List[str],
        total_projects: int,
        saved_files: List[str],
        max_issues: int,
        text_format: str,
    ) -> str:
        """Create a text summary of the data pull operation."""
        try:
            summary = f"""
JIRA DATA PULL SUMMARY
===============================================================================
Pull Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Jira URL: {self.jira_url}
Username: {self.username}

CONFIGURATION:
{'-' * 40}
Selected Projects: {', '.join(project_keys)}
Total Projects Processed: {total_projects}
Max Issues Per Project: {max_issues}
Text Format: {text_format}

SAVED FILES:
{'-' * 40}
Total Files: {len(saved_files)}
"""
            for i, file_key in enumerate(saved_files, 1):
                summary += f"{i:3d}. {file_key}\n"

            summary += f"""
OUTPUT DIRECTORY: {self.output_dir}

FILE STRUCTURE:
{'-' * 40}
{self.output_dir}/
├── metadata_summary.txt           # Jira metadata overview
├── projects_summary.txt           # Selected projects info
├── pull_summary.txt              # This summary file
└── issues_text_by_project/       # Issue text files
"""

            if text_format == "individual":
                summary += """    ├── PROJECT1/
    │   ├── PROJECT1-123.txt
    │   └── PROJECT1-124.txt
    └── PROJECT2/
        ├── PROJECT2-456.txt
        └── PROJECT2-789.txt"""
            else:
                summary += """    ├── PROJECT1_all_issues.txt
    └── PROJECT2_all_issues.txt"""

            summary += f"\n\n{'-' * 80}\n"

            return summary

        except Exception as e:
            self.logger.error(f"Error creating pull summary: {e}")
            return f"Error creating pull summary: {str(e)}\n"

    def get_all_projects(self) -> List[Dict]:
        """Get all accessible projects."""
        response = self._api_request("project")
        return response if response else []

    def get_project_metadata(self, project_key: str) -> Optional[Dict]:
        """Get detailed metadata for a specific project."""
        return self._api_request(f"project/{project_key}")

    def get_issue_types(self) -> List[Dict]:
        """Get all issue types."""
        response = self._api_request("issuetype")
        return response if response else []

    def get_priorities(self) -> List[Dict]:
        """Get all priorities."""
        response = self._api_request("priority")
        return response if response else []

    def get_statuses(self) -> List[Dict]:
        """Get all statuses."""
        response = self._api_request("status")
        return response if response else []

    def get_resolutions(self) -> List[Dict]:
        """Get all resolutions."""
        response = self._api_request("resolution")
        return response if response else []

    def get_custom_fields(self) -> List[Dict]:
        """Get all custom fields."""
        response = self._api_request("field")
        return response if response else []

    def get_users(self, max_results: int = 50) -> List[Dict]:
        """Get users (limited for performance)."""
        params = {"maxResults": max_results}
        response = self._api_request("user/search", params={"username": "%"})
        return response if response else []

    def search_issues(
        self,
        jql: str,
        fields: List[str] = None,
        max_results: int = 50,
        expand: List[str] = None,
    ) -> Optional[Dict]:
        """Search for issues using JQL with enhanced fields including descriptions, comments, and links."""
        default_fields = [
            "summary",
            "description",
            "status",
            "assignee",
            "created",
            "updated",
            "priority",
            "issuetype",
            "project",
            "reporter",
            "labels",
            "components",
            "fixVersions",
            "issuelinks",
        ]

        params = {
            "jql": jql,
            "maxResults": max_results,
            "fields": ",".join(fields) if fields else ",".join(default_fields),
        }

        # Add expand parameter for comments and other detailed information
        default_expand = ["changelog", "renderedFields"]
        if expand:
            default_expand.extend(expand)
        params["expand"] = ",".join(default_expand)

        return self._api_request("search", params)

    def get_project_versions(self, project_key: str) -> List[Dict]:
        """Get versions for a project."""
        response = self._api_request(f"project/{project_key}/versions")
        return response if response else []

    def get_project_components(self, project_key: str) -> List[Dict]:
        """Get components for a project."""
        response = self._api_request(f"project/{project_key}/components")
        return response if response else []

    def get_comprehensive_metadata(self) -> Dict[str, Any]:
        """Get comprehensive metadata from Jira with focus on content and relationships."""
        self.logger.info("Fetching comprehensive Jira metadata...")

        # Check cache first
        if (
            self.cache_timestamp
            and datetime.now() - self.cache_timestamp < self.cache_duration
            and self.metadata_cache
        ):
            self.logger.debug("Using cached metadata")
            return self.metadata_cache

        metadata = {
            "projects": self.get_all_projects(),
            "issue_types": self.get_issue_types(),
            "priorities": self.get_priorities(),
            "statuses": self.get_statuses(),
            "resolutions": self.get_resolutions(),
            "custom_fields": self.get_custom_fields(),
            "users_sample": self.get_users(20),  # Limited sample
            "recent_issues_sample": self.get_recent_issues_with_details(),
            "timestamp": datetime.now().isoformat(),
        }

        # Cache the results
        self.metadata_cache = metadata
        self.cache_timestamp = datetime.now()

        return metadata

    def get_recent_issues_with_details(
        self, days: int = 30, max_results: int = 20
    ) -> List[Dict]:
        """Get recent issues with descriptions, comments, and links."""
        jql = f"updated >= -{days}d ORDER BY updated DESC"
        search_results = self.search_issues(jql, max_results=max_results)

        if not search_results or not search_results.get("issues"):
            return []

        detailed_issues = []
        for issue in search_results["issues"]:
            issue_key = issue.get("key", "")
            fields = issue.get("fields", {})

            # Get additional details
            comments = self.get_issue_comments(issue_key)
            linked_issues = self.get_linked_issues(issue_key)

            detailed_issue = {
                "key": issue_key,
                "summary": fields.get("summary", "No summary"),
                "description": fields.get("description", "No description"),
                "status": fields.get("status", {}).get("name", "Unknown"),
                "priority": fields.get("priority", {}).get("name", "Unknown"),
                "assignee": (
                    fields.get("assignee", {}).get("displayName", "Unassigned")
                    if fields.get("assignee")
                    else "Unassigned"
                ),
                "reporter": (
                    fields.get("reporter", {}).get("displayName", "Unknown")
                    if fields.get("reporter")
                    else "Unknown"
                ),
                "created": fields.get("created", "Unknown"),
                "updated": fields.get("updated", "Unknown"),
                "labels": fields.get("labels", []),
                "components": [c.get("name", "") for c in fields.get("components", [])],
                "comments_count": len(comments),
                "recent_comments": comments[-3:] if comments else [],  # Last 3 comments
                "linked_issues": linked_issues,
                "project": fields.get("project", {}).get("key", "Unknown"),
            }

            detailed_issues.append(detailed_issue)

        return detailed_issues

    def pull_all_jira_data(
        self, max_issues_per_project: int = 1000, text_format: str = "individual"
    ) -> Dict[str, str]:
        """Pull all accessible Jira data and store locally as text files.

        Args:
            max_issues_per_project: Maximum number of issues to fetch per project
            text_format: 'individual' (one file per issue) or 'combined' (all issues in one file)

        Returns:
            Dictionary with file paths of saved data
        """
        # Get all projects and call the new selective method
        projects = self.get_all_projects()
        project_keys = [
            project.get("key") for project in projects if project.get("key")
        ]
        return self.pull_projects_data(
            project_keys, max_issues_per_project, text_format
        )

    def pull_project_data(
        self, project_key: str, max_issues: int = 1000, text_format: str = "individual"
    ) -> Dict[str, str]:
        """Pull data for a single specific project.

        Args:
            project_key: The key of the project to download (e.g., 'PROJ')
            max_issues: Maximum number of issues to fetch for the project
            text_format: 'individual' (one file per issue) or 'combined' (all issues in one file)

        Returns:
            Dictionary with file paths of saved data
        """
        return self.pull_projects_data([project_key], max_issues, text_format)

    def pull_projects_data(
        self,
        project_keys: List[str],
        max_issues_per_project: int = 1000,
        text_format: str = "individual",
    ) -> Dict[str, str]:
        """Pull data for specific projects and store locally as text files.

        Args:
            project_keys: List of project keys to download (e.g., ['PROJ1', 'PROJ2'])
            max_issues_per_project: Maximum number of issues to fetch per project
            text_format: 'individual' (one file per issue) or 'combined' (all issues in one file)

        Returns:
            Dictionary with file paths of saved data
        """
        self.logger.info(
            f"Starting Jira data pull for {len(project_keys)} project(s): {', '.join(project_keys)}"
        )
        saved_files = {}

        try:
            # Ensure authentication
            if not self._ensure_authenticated():
                self.logger.error("Failed to authenticate with Jira")
                return saved_files

            # 1. Save basic metadata summary as text
            self.logger.info("Fetching basic metadata...")
            metadata_summary = self._create_metadata_summary(project_keys)
            saved_files["metadata"] = self._save_text_file(
                metadata_summary, "metadata_summary.txt"
            )

            # 2. Get project information for selected projects only
            self.logger.info(
                f"Fetching information for selected projects: {', '.join(project_keys)}"
            )
            selected_projects = []

            # Validate project keys exist
            all_projects = self.get_all_projects()
            available_keys = {p.get("key"): p for p in all_projects if p.get("key")}

            for project_key in project_keys:
                if project_key in available_keys:
                    selected_projects.append(available_keys[project_key])
                else:
                    self.logger.warning(
                        f"Project key '{project_key}' not found or not accessible"
                    )

            if not selected_projects:
                self.logger.error("No valid projects found for the specified keys")
                return saved_files

            # Save project information as text
            projects_summary = self._create_projects_summary(selected_projects)
            saved_files["projects"] = self._save_text_file(
                projects_summary, "projects_summary.txt"
            )

            # 3. For each selected project, fetch issues and save as text
            for i, project in enumerate(selected_projects, 1):
                project_key = project.get("key", "UNKNOWN")
                self.logger.info(
                    f"Processing project {i}/{len(selected_projects)}: {project_key}"
                )

                try:
                    # Get all issues for this project with comprehensive details
                    self.logger.info(f"Fetching issues for project {project_key}...")
                    issues_data = self._fetch_all_project_issues(
                        project_key, max_issues_per_project
                    )

                    if issues_data["issues"]:
                        # Save issues as text files
                        text_files = self._save_issues_as_text(issues_data, text_format)
                        saved_files.update(text_files)

                        self.logger.info(
                            f"Saved {len(issues_data['issues'])} issues for {project_key} ({text_format} text format)"
                        )
                    else:
                        self.logger.warning(
                            f"No issues found for project {project_key}"
                        )

                except Exception as e:
                    self.logger.error(f"Error processing project {project_key}: {e}")
                    continue

            # 4. Create summary file
            summary_content = self._create_pull_summary(
                project_keys,
                len(selected_projects),
                list(saved_files.keys()),
                max_issues_per_project,
                text_format,
            )
            saved_files["summary"] = self._save_text_file(
                summary_content, "pull_summary.txt"
            )

            self.logger.info(
                f"✅ Jira data pull completed! Processed {len(selected_projects)} projects, saved {len(saved_files)} files to {self.output_dir}"
            )
            return saved_files

        except Exception as e:
            self.logger.error(f"Error during data pull: {e}")
            return saved_files

    def _fetch_all_project_issues(
        self, project_key: str, max_issues: int, include_linked_issues: bool = True
    ) -> Dict[str, Any]:
        """Fetch all issues for a specific project with comprehensive details and filtering.

        Args:
            project_key: The project key to fetch issues for
            max_issues: Maximum number of issues to fetch
            include_linked_issues: Whether to include recursive linked issues (default: True)
        """
        try:
            # Fetch issues in batches
            all_issues = []
            start_at = 0
            batch_size = 50  # Jira API limit

            while start_at < max_issues:
                # Build filtered JQL query
                base_jql = f"project = {project_key} ORDER BY created DESC"
                filtered_jql = self._build_filtered_jql(base_jql)

                # Use the API directly to get paginated results
                params = {
                    "jql": filtered_jql,
                    "startAt": start_at,
                    "maxResults": min(batch_size, max_issues - start_at),
                    "fields": "summary,description,status,assignee,reporter,created,updated,priority,issuetype,labels,components,fixVersions,issuelinks,project,resolution",
                    "expand": "changelog,renderedFields",
                }

                response = self._api_request("search", params)
                if not response:
                    break

                issues = response.get("issues", [])
                if not issues:
                    break

                # Process each issue to add comments and enhanced linked issues details
                for issue in issues:
                    issue_key = issue.get("key", "")
                    if issue_key:
                        # Add comments count and recent comments
                        comments = self.get_issue_comments(issue_key)
                        issue["comments_data"] = {
                            "total_comments": len(comments),
                            "recent_comments": (
                                comments[-5:] if comments else []
                            ),  # Last 5 comments
                        }

                        # Add linked issues with recursive details if enabled
                        if include_linked_issues and self.linked_issues_depth > 0:
                            # Use the new recursive method for comprehensive linked issue data
                            linked_issues_tree = self.get_linked_issues_recursive(
                                issue_key, self.linked_issues_depth
                            )
                            issue["linked_issues_recursive"] = linked_issues_tree.get(
                                "linked_issues", []
                            )
                        else:
                            # Use basic linked issues method
                            linked_issues = self.get_linked_issues(issue_key)
                            issue["linked_issues_data"] = linked_issues

                all_issues.extend(issues)
                start_at += len(issues)

                # Break if we got fewer results than requested (end of data)
                if len(issues) < batch_size:
                    break

                self.logger.debug(f"Fetched {start_at} issues for {project_key}...")

            return {
                "project_key": project_key,
                "total_issues": len(all_issues),
                "issues": all_issues,
                "filtering_applied": {
                    "projects": self.filter_projects,
                    "statuses": self.filter_statuses,
                    "linked_issues_depth": (
                        self.linked_issues_depth if include_linked_issues else 0
                    ),
                },
                "jql_used": filtered_jql,
                "timestamp": datetime.now().isoformat(),
            }

        except Exception as e:
            self.logger.error(f"Error fetching issues for project {project_key}: {e}")
            return {
                "project_key": project_key,
                "total_issues": 0,
                "issues": [],
                "error": str(e),
                "filtering_applied": {
                    "projects": self.filter_projects,
                    "statuses": self.filter_statuses,
                },
                "timestamp": datetime.now().isoformat(),
            }

    def _fetch_recent_activity(
        self, project_filter: str = None, days: int = 30
    ) -> Dict[str, Any]:
        """Fetch recent activity across specified projects.

        Args:
            project_filter: JQL filter for projects (e.g., "project = PROJ1 OR project = PROJ2")
            days: Number of days to look back for recent activity
        """
        try:
            if project_filter:
                jql = (
                    f"updated >= -{days}d AND ({project_filter}) ORDER BY updated DESC"
                )
            else:
                jql = f"updated >= -{days}d ORDER BY updated DESC"

            search_results = self.search_issues(jql, max_results=200)

            activity_data = {
                "timeframe_days": days,
                "total_recent_issues": (
                    search_results.get("total", 0) if search_results else 0
                ),
                "issues": search_results.get("issues", []) if search_results else [],
                "timestamp": datetime.now().isoformat(),
            }

            return activity_data

        except Exception as e:
            self.logger.error(f"Error fetching recent activity: {e}")
            return {"error": str(e), "issues": []}

    def load_local_data(self, data_type: str, project_key: str = None) -> Optional[Any]:
        """Load locally stored Jira data.

        Args:
            data_type: Type of data to load ('metadata', 'projects', 'issues', 'recent_activity', etc.)
            project_key: Project key for project-specific data

        Returns:
            Loaded data or None if not found
        """
        try:
            if data_type == "metadata":
                return self._load_json_file("metadata.json")
            elif data_type == "custom_fields":
                return self._load_json_file("custom_fields.json")
            elif data_type == "users":
                return self._load_json_file("users.json")
            elif data_type == "projects":
                return self._load_json_file("projects.json")
            elif data_type == "recent_activity":
                return self._load_json_file("recent_activity.json")
            elif data_type == "project_details" and project_key:
                return self._load_json_file(f"{project_key}_details.json", "projects")
            elif data_type == "project_issues" and project_key:
                return self._load_json_file(
                    f"{project_key}_issues.json", "issues_by_project"
                )
            elif data_type == "summary":
                return self._load_json_file("data_summary.json")
            else:
                self.logger.warning(f"Unknown data type: {data_type}")
                return None

        except Exception as e:
            self.logger.error(f"Error loading local data {data_type}: {e}")
            return None

    def get_local_data_summary(self) -> Dict[str, Any]:
        """Get summary of locally stored data."""
        summary = self.load_local_data("summary")
        if not summary:
            return {"status": "No local data found", "files": []}

        # Check file sizes and modification times
        file_info = {}
        for file_type in summary.get("saved_files", []):
            try:
                if "project_" in file_type and "_issues" in file_type:
                    project_key = file_type.replace("project_", "").replace(
                        "_issues", ""
                    )
                    file_path = os.path.join(
                        self.output_dir,
                        "issues_by_project",
                        f"{project_key}_issues.json",
                    )
                elif "project_" in file_type and "_details" in file_type:
                    project_key = file_type.replace("project_", "").replace(
                        "_details", ""
                    )
                    file_path = os.path.join(
                        self.output_dir, "projects", f"{project_key}_details.json"
                    )
                else:
                    file_path = os.path.join(self.output_dir, f"{file_type}.json")

                if os.path.exists(file_path):
                    stat = os.stat(file_path)
                    file_info[file_type] = {
                        "size_mb": round(stat.st_size / (1024 * 1024), 2),
                        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    }
            except Exception as e:
                self.logger.debug(f"Could not get info for {file_type}: {e}")

        return {
            "status": "Local data available",
            "pull_timestamp": summary.get("pull_timestamp"),
            "total_projects": summary.get("total_projects"),
            "jira_url": summary.get("jira_url"),
            "file_info": file_info,
        }

    def export_metadata_to_file(self, filename: str = None) -> str:
        """Export metadata summary to a text file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"jira_metadata_summary_{timestamp}.txt"

        metadata = self.get_comprehensive_metadata()

        with open(filename, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("JIRA METADATA SUMMARY\n")
            f.write("=" * 80 + "\n\n")

            # Basic info
            f.write(f"Jira URL: {metadata.get('jira_url', 'Unknown')}\n")
            f.write(
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}\n\n"
            )

            # Projects
            projects = metadata.get("projects", [])
            f.write(f"📁 PROJECTS ({len(projects)} total)\n")
            f.write("-" * 50 + "\n")
            for project in projects:
                f.write(f"Key: {project.get('key', 'N/A')}\n")
                f.write(f"Name: {project.get('name', 'Unknown')}\n")
                f.write(f"Type: {project.get('projectTypeKey', 'Unknown')}\n")
                if project.get("description"):
                    f.write(f"Description: {project['description']}\n")
                if project.get("lead"):
                    f.write(f"Lead: {project['lead'].get('displayName', 'Unknown')}\n")
                f.write("-" * 30 + "\n")

            # Issue Types
            issue_types = metadata.get("issue_types", [])
            f.write(f"\n📋 ISSUE TYPES ({len(issue_types)} total)\n")
            f.write("-" * 50 + "\n")
            for issue_type in issue_types:
                f.write(
                    f"• {issue_type.get('name', 'Unknown')}: {issue_type.get('description', 'No description')}\n"
                )

            # Statuses
            statuses = metadata.get("statuses", [])
            f.write(f"\n🔄 STATUSES ({len(statuses)} total)\n")
            f.write("-" * 50 + "\n")
            for status in statuses:
                f.write(
                    f"• {status.get('name', 'Unknown')}: {status.get('description', 'No description')}\n"
                )

            # Priorities
            priorities = metadata.get("priorities", [])
            f.write(f"\n⚡ PRIORITIES ({len(priorities)} total)\n")
            f.write("-" * 50 + "\n")
            for priority in priorities:
                f.write(
                    f"• {priority.get('name', 'Unknown')}: {priority.get('description', 'No description')}\n"
                )

            # Recent Issues
            recent_issues = metadata.get("recent_issues_sample", [])
            f.write(
                f"\n📊 RECENT ISSUES SAMPLE ({len(recent_issues)} issues from last 30 days)\n"
            )
            f.write("-" * 50 + "\n")
            for issue in recent_issues:
                f.write(f"\nIssue: {issue.get('key', 'Unknown')}\n")
                f.write(f"Summary: {issue.get('summary', 'No summary')}\n")
                f.write(
                    f"Status: {issue.get('status', 'Unknown')} | Priority: {issue.get('priority', 'Unknown')}\n"
                )
                f.write(f"Assignee: {issue.get('assignee', 'Unassigned')}\n")
                if (
                    issue.get("description")
                    and issue.get("description") != "No description"
                ):
                    desc_preview = (
                        issue["description"][:200] + "..."
                        if len(issue["description"]) > 200
                        else issue["description"]
                    )
                    f.write(f"Description: {desc_preview}\n")
                f.write("-" * 25 + "\n")

            f.write(f"\n" + "=" * 80 + "\n")
            f.write("End of Jira Metadata Summary\n")
            f.write("=" * 80 + "\n")

        self.logger.info(f"Metadata summary exported to: {filename}")
        return filename

    def print_metadata_summary(self):
        """Print a summary of Jira metadata to console."""
        metadata = self.get_comprehensive_metadata()

        print("\n" + "=" * 60)
        print("JIRA METADATA SUMMARY")
        print("=" * 60)

        # Projects
        projects = metadata.get("projects", [])
        print(f"\n📁 Projects: {len(projects)} found")
        for project in projects[:10]:  # Show first 10
            print(f"  • {project.get('key', 'N/A')}: {project.get('name', 'Unknown')}")
            if project.get("description"):
                desc = (
                    project["description"][:100] + "..."
                    if len(project["description"]) > 100
                    else project["description"]
                )
                print(f"    Description: {desc}")
        if len(projects) > 10:
            print(f"  ... and {len(projects) - 10} more projects")

        # Recent Issues with Details
        recent_issues = metadata.get("recent_issues_sample", [])
        print(f"\n📋 Recent Issues (Last 30 Days): {len(recent_issues)} found")
        for issue in recent_issues[:5]:  # Show first 5
            print(
                f"\n  • {issue.get('key', 'Unknown')}: {issue.get('summary', 'No summary')}"
            )
            print(
                f"    Status: {issue.get('status', 'Unknown')} | Priority: {issue.get('priority', 'Unknown')}"
            )
            print(f"    Assignee: {issue.get('assignee', 'Unassigned')}")

            # Show description preview
            desc = issue.get("description", "")
            if desc and desc != "No description":
                desc_preview = desc[:150] + "..." if len(desc) > 150 else desc
                print(f"    Description: {desc_preview}")

            # Show comments count
            comments_count = issue.get("comments_count", 0)
            if comments_count > 0:
                print(f"    Comments: {comments_count} comments")
                recent_comments = issue.get("recent_comments", [])
                if recent_comments:
                    latest_comment = recent_comments[-1]
                    comment_body = latest_comment.get("body", "")
                    comment_preview = (
                        comment_body[:100] + "..."
                        if len(comment_body) > 100
                        else comment_body
                    )
                    author = latest_comment.get("author", {}).get(
                        "displayName", "Unknown"
                    )
                    print(f"      Latest: {author}: {comment_preview}")

            # Show linked issues
            linked_issues = issue.get("linked_issues", [])
            if linked_issues:
                print(f"    Linked Issues: {len(linked_issues)} links")
                for link in linked_issues[:2]:  # Show first 2 links
                    print(
                        f"      {link.get('description', 'links to')} {link.get('key', 'Unknown')}: {link.get('summary', 'No summary')[:50]}"
                    )

        if len(recent_issues) > 5:
            print(f"  ... and {len(recent_issues) - 5} more recent issues")

        # Issue Types
        issue_types = metadata.get("issue_types", [])
        print(f"\n🎯 Issue Types: {len(issue_types)} found")
        for itype in issue_types[:10]:
            print(
                f"  • {itype.get('name', 'Unknown')} ({itype.get('description', 'No description')})"
            )

        # Priorities
        priorities = metadata.get("priorities", [])
        print(f"\n⚡ Priorities: {len(priorities)} found")
        for priority in priorities:
            print(f"  • {priority.get('name', 'Unknown')}")

        # Statuses
        statuses = metadata.get("statuses", [])
        print(f"\n📊 Statuses: {len(statuses)} found")
        for status in statuses[:10]:
            print(f"  • {status.get('name', 'Unknown')}")

        # Custom Fields
        custom_fields = metadata.get("custom_fields", [])
        custom_only = [f for f in custom_fields if f.get("custom", False)]
        print(f"\n🔧 Custom Fields: {len(custom_only)} found")
        for field in custom_only[:10]:
            print(
                f"  • {field.get('name', 'Unknown')} ({field.get('schema', {}).get('type', 'Unknown type')})"
            )

        print("\n" + "=" * 60)

    def close(self):
        """Clean up resources."""
        if self.driver:
            try:
                self.driver.quit()
            except:
                pass
            self.driver = None

        if hasattr(self.session, "close"):
            self.session.close()


def main():
    """Example usage of JiraClient."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Jira Client - Pull and manage Jira data as text files with SSO authentication"
    )
    parser.add_argument(
        "--export", action="store_true", help="Export metadata summary to text file"
    )
    parser.add_argument(
        "--summary", action="store_true", help="Print metadata summary to console"
    )
    parser.add_argument("--search", help="Search issues with JQL query")
    parser.add_argument("--project", help="Get metadata for specific project")
    parser.add_argument(
        "--pull-all",
        action="store_true",
        help="Pull data for ALL projects and save as text files",
    )
    parser.add_argument(
        "--pull-project",
        help="Pull data for a specific project as text (e.g., --pull-project PROJ1)",
    )
    parser.add_argument(
        "--pull-projects",
        nargs="+",
        help="Pull data for multiple projects as text (e.g., --pull-projects PROJ1 PROJ2 PROJ3)",
    )
    parser.add_argument(
        "--pull-env-project",
        action="store_true",
        help="Pull data for project specified in JIRA_DEFAULT_PROJECT env var as text",
    )
    parser.add_argument(
        "--pull-env-projects",
        action="store_true",
        help="Pull data for projects specified in JIRA_DEFAULT_PROJECTS env var as text",
    )
    parser.add_argument(
        "--list-projects",
        action="store_true",
        help="List all available project keys and current environment configuration",
    )
    parser.add_argument(
        "--local-summary",
        action="store_true",
        help="Show summary of local text files and data",
    )
    parser.add_argument(
        "--max-issues",
        type=int,
        help="Maximum issues per project for data pull operations (default from env or 1000)",
    )
    parser.add_argument(
        "--text-format",
        choices=["individual", "combined"],
        default="individual",
        help="Text output format: individual (one file per issue) or combined (all issues in one file)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    # New filtering and linked issues options
    parser.add_argument(
        "--filter-projects",
        nargs="+",
        help="Filter by specific project keys (e.g., --filter-projects PROJ1 PROJ2)",
    )
    parser.add_argument(
        "--filter-statuses",
        nargs="+",
        help='Filter by specific status names (e.g., --filter-statuses "In Progress" "Done")',
    )
    parser.add_argument(
        "--linked-issues-depth",
        type=int,
        default=3,
        help="Maximum depth for recursive linked issue retrieval (default: 3)",
    )
    parser.add_argument(
        "--no-linked-issues",
        action="store_true",
        help="Disable recursive linked issue retrieval for faster processing",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Load environment variables
    load_dotenv()

    jira_url = os.getenv("JIRA_URL")
    jira_username = os.getenv("JIRA_USERNAME")
    jira_api_token = os.getenv("JIRA_API_TOKEN")

    # Load project configuration from environment
    env_default_project = os.getenv("JIRA_DEFAULT_PROJECT")
    env_default_projects = os.getenv("JIRA_DEFAULT_PROJECTS")
    env_max_issues = int(os.getenv("JIRA_DEFAULT_MAX_ISSUES", "1000"))

    # Load filtering configuration from environment
    env_filter_projects = os.getenv("JIRA_FILTER_PROJECTS")
    env_filter_statuses = os.getenv("JIRA_FILTER_STATUSES")
    env_linked_issues_depth = int(os.getenv("JIRA_LINKED_ISSUES_DEPTH", "3"))

    # Set max_issues default if not provided via command line
    if args.max_issues is None:
        args.max_issues = env_max_issues

    # Set filtering defaults from environment if not provided via command line
    filter_projects = args.filter_projects
    if not filter_projects and env_filter_projects:
        filter_projects = [
            p.strip() for p in env_filter_projects.split(",") if p.strip()
        ]

    filter_statuses = args.filter_statuses
    if not filter_statuses and env_filter_statuses:
        filter_statuses = [
            s.strip() for s in env_filter_statuses.split(",") if s.strip()
        ]

    linked_issues_depth = args.linked_issues_depth
    if (
        linked_issues_depth == 3 and env_linked_issues_depth != 3
    ):  # Command line default was used
        linked_issues_depth = env_linked_issues_depth

    if args.no_linked_issues:
        linked_issues_depth = 0

    if not jira_url or not jira_username:
        print("Error: Please set JIRA_URL and JIRA_USERNAME in your .env file")
        return

    # Initialize client with filtering options
    client = JiraClient(
        jira_url,
        jira_username,
        jira_api_token,
        filter_projects=filter_projects,
        filter_statuses=filter_statuses,
        linked_issues_depth=linked_issues_depth,
    )

    try:
        if args.local_summary:
            print("📊 Local Jira Data Summary")
            print("=" * 40)

            # Check if output directory exists and has files
            if os.path.exists(client.output_dir):
                files = []
                for root, dirs, filenames in os.walk(client.output_dir):
                    for filename in filenames:
                        if filename.endswith(".txt"):
                            file_path = os.path.join(root, filename)
                            size_mb = os.path.getsize(file_path) / (1024 * 1024)
                            modified = datetime.fromtimestamp(
                                os.path.getmtime(file_path)
                            ).strftime("%Y-%m-%d %H:%M:%S")
                            files.append((filename, size_mb, modified))

                if files:
                    print(f"Output Directory: {client.output_dir}")
                    print(f"Total Text Files: {len(files)}")
                    print("\nLocal Files:")
                    for filename, size_mb, modified in files:
                        print(
                            f"  • {filename}: {size_mb:.2f} MB (modified: {modified})"
                        )
                else:
                    print("No text files found in output directory")
            else:
                print("No local data found - output directory doesn't exist")
            return

        if args.list_projects:
            print("📋 Available Jira Projects:")
            print("=" * 50)
            projects = client.get_all_projects()
            if projects:
                for project in projects:
                    key = project.get("key", "N/A")
                    name = project.get("name", "Unknown")
                    project_type = project.get("projectTypeKey", "Unknown")
                    print(f"  🔹 {key}: {name} ({project_type})")
                print(f"\nTotal: {len(projects)} projects found")
                print("\nUsage examples:")
                print(
                    f"  • Single project:    python jira_client.py --pull-project {projects[0].get('key', 'PROJ1')}"
                )
                print(
                    f"  • Multiple projects: python jira_client.py --pull-projects {projects[0].get('key', 'PROJ1')} {projects[1].get('key', 'PROJ2') if len(projects) > 1 else 'PROJ2'}"
                )
                print(f"  • All projects:      python jira_client.py --pull-all")
                print(
                    f"  • From env (single): python jira_client.py --pull-env-project"
                )
                print(
                    f"  • From env (multi):  python jira_client.py --pull-env-projects"
                )

                # Show current environment configuration
                if env_default_project or env_default_projects:
                    print(f"\n🔧 Current Environment Configuration:")
                    if env_default_project:
                        print(f"  • JIRA_DEFAULT_PROJECT: {env_default_project}")
                    if env_default_projects:
                        print(f"  • JIRA_DEFAULT_PROJECTS: {env_default_projects}")
                    print(f"  • JIRA_DEFAULT_MAX_ISSUES: {env_max_issues}")
            else:
                print("No projects found or unable to access projects")
            return

        if args.pull_env_project:
            if not env_default_project:
                print("❌ Error: JIRA_DEFAULT_PROJECT environment variable not set")
                print("Please set JIRA_DEFAULT_PROJECT in your .env file")
                return

            print(
                f"🔄 Starting Jira data pull for environment project: {env_default_project}"
            )
            print(f"📁 Output directory: {client.output_dir}")
            print(f"📊 Max issues: {args.max_issues}")

            saved_files = client.pull_project_data(
                env_default_project, args.max_issues, args.text_format
            )

            print(
                f"\n✅ Data pull completed for project {env_default_project} ({args.text_format} text format)!"
            )
            print(f"📁 Files saved to: {client.output_dir}")
            print(f"📊 Total files: {len(saved_files)}")

            # Show summary of what was saved
            for file_type, file_path in saved_files.items():
                if file_path and os.path.exists(file_path):
                    size_mb = os.path.getsize(file_path) / (1024 * 1024)
                    print(f"  • {file_type}: {size_mb:.2f} MB")

            return

        if args.pull_env_projects:
            if not env_default_projects:
                print("❌ Error: JIRA_DEFAULT_PROJECTS environment variable not set")
                print(
                    "Please set JIRA_DEFAULT_PROJECTS in your .env file (comma-separated)"
                )
                return

            # Parse comma-separated project keys
            project_keys = [
                key.strip() for key in env_default_projects.split(",") if key.strip()
            ]

            if not project_keys:
                print("❌ Error: No valid project keys found in JIRA_DEFAULT_PROJECTS")
                return

            print(
                f"🔄 Starting Jira data pull for environment projects: {', '.join(project_keys)}"
            )
            print(f"📁 Output directory: {client.output_dir}")
            print(f"📊 Max issues per project: {args.max_issues}")

            saved_files = client.pull_projects_data(
                project_keys, args.max_issues, args.text_format
            )

            print(
                f"\n✅ Data pull completed for {len(project_keys)} projects ({args.text_format} text format)!"
            )
            print(f"📁 Files saved to: {client.output_dir}")
            print(f"📊 Total files: {len(saved_files)}")

            # Show summary of what was saved
            for file_type, file_path in saved_files.items():
                if file_path and os.path.exists(file_path):
                    size_mb = os.path.getsize(file_path) / (1024 * 1024)
                    print(f"  • {file_type}: {size_mb:.2f} MB")

            return

        if args.pull_project:
            print(f"🔄 Starting Jira data pull for project: {args.pull_project}")
            print(f"📁 Output directory: {client.output_dir}")
            print(f"📊 Max issues: {args.max_issues}")

            saved_files = client.pull_project_data(
                args.pull_project, args.max_issues, args.text_format
            )

            print(
                f"\n✅ Data pull completed for project {args.pull_project} ({args.text_format} text format)!"
            )
            print(f"📁 Files saved to: {client.output_dir}")
            print(f"📊 Total files: {len(saved_files)}")

            # Show summary of what was saved
            for file_type, file_path in saved_files.items():
                if file_path and os.path.exists(file_path):
                    size_mb = os.path.getsize(file_path) / (1024 * 1024)
                    print(f"  • {file_type}: {size_mb:.2f} MB")

            return

        if args.pull_projects:
            print(
                f"🔄 Starting Jira data pull for projects: {', '.join(args.pull_projects)}"
            )
            print(f"📁 Output directory: {client.output_dir}")
            print(f"📊 Max issues per project: {args.max_issues}")

            saved_files = client.pull_projects_data(
                args.pull_projects, args.max_issues, args.text_format
            )

            print(
                f"\n✅ Data pull completed for {len(args.pull_projects)} projects ({args.text_format} text format)!"
            )
            print(f"📁 Files saved to: {client.output_dir}")
            print(f"📊 Total files: {len(saved_files)}")

            # Show summary of what was saved
            for file_type, file_path in saved_files.items():
                if file_path and os.path.exists(file_path):
                    size_mb = os.path.getsize(file_path) / (1024 * 1024)
                    print(f"  • {file_type}: {size_mb:.2f} MB")

            return

        if args.pull_all:
            print("🔄 Starting comprehensive Jira data pull for ALL projects...")
            print(f"📁 Output directory: {client.output_dir}")
            print(f"📊 Max issues per project: {args.max_issues}")
            print("⚠️  This may take several minutes depending on data size")

            saved_files = client.pull_all_jira_data(args.max_issues, args.text_format)

            print(f"\n✅ Data pull completed ({args.text_format} text format)!")
            print(f"📁 Files saved to: {client.output_dir}")
            print(f"📊 Total files: {len(saved_files)}")

            # Show summary of what was saved
            for file_type, file_path in saved_files.items():
                if file_path and os.path.exists(file_path):
                    size_mb = os.path.getsize(file_path) / (1024 * 1024)
                    print(f"  • {file_type}: {size_mb:.2f} MB")

            return

        if args.export:
            filename = client.export_metadata_to_file()
            print(f"✅ Metadata exported to: {filename}")

        if args.summary:
            client.print_metadata_summary()

        if args.search:
            print(f"\n🔍 Searching issues: {args.search}")
            results = client.search_issues(args.search)
            if results and results.get("issues"):
                print(f"Found {len(results['issues'])} issues:")
                for issue in results["issues"][:10]:
                    print(f"  • {issue['key']}: {issue['fields']['summary']}")
            else:
                print("No issues found")

        if args.project:
            print(f"\n📁 Project metadata for: {args.project}")
            project_meta = client.get_project_metadata(args.project)
            if project_meta:
                print(f"  Name: {project_meta.get('name')}")
                print(f"  Key: {project_meta.get('key')}")
                print(f"  Lead: {project_meta.get('lead', {}).get('displayName')}")
                print(
                    f"  Description: {project_meta.get('description', 'No description')}"
                )
            else:
                print(f"Project {args.project} not found or not accessible")

        # Default action if no specific command given - use environment configuration
        if not any(
            [
                args.export,
                args.summary,
                args.search,
                args.project,
                args.pull_all,
                args.pull_project,
                args.pull_projects,
                args.pull_env_project,
                args.pull_env_projects,
                args.list_projects,
                args.local_summary,
            ]
        ):
            print("🚀 Jira Client - Auto Mode (Environment-Based)")
            print("=" * 60)

            # Auto-determine best action based on environment configuration
            default_action_performed = False

            # Priority 1: If specific projects are configured, pull them
            if env_default_projects:
                project_keys = [
                    key.strip()
                    for key in env_default_projects.split(",")
                    if key.strip()
                ]
                if project_keys:
                    print(
                        f"🎯 Auto-pulling configured projects: {', '.join(project_keys)}"
                    )
                    print(f"📁 Output directory: {client.output_dir}")
                    print(f"📊 Max issues per project: {env_max_issues}")
                    print(
                        f"🔧 Using environment filters: {filter_projects or 'None'} (projects), {filter_statuses or 'None'} (statuses)"
                    )
                    print()

                    saved_files = client.pull_projects_data(
                        project_keys, env_max_issues, args.text_format
                    )

                    print(
                        f"\n✅ Auto data pull completed for {len(project_keys)} projects!"
                    )
                    print(f"📁 Files saved to: {client.output_dir}")
                    print(f"📊 Total files: {len(saved_files)}")
                    default_action_performed = True

            # Priority 2: If single project is configured, pull it
            elif env_default_project:
                print(f"🎯 Auto-pulling configured project: {env_default_project}")
                print(f"📁 Output directory: {client.output_dir}")
                print(f"📊 Max issues: {env_max_issues}")
                print(
                    f"🔧 Using environment filters: {filter_projects or 'None'} (projects), {filter_statuses or 'None'} (statuses)"
                )
                print()

                saved_files = client.pull_project_data(
                    env_default_project, env_max_issues, args.text_format
                )

                print(
                    f"\n✅ Auto data pull completed for project {env_default_project}!"
                )
                print(f"📁 Files saved to: {client.output_dir}")
                print(f"📊 Total files: {len(saved_files)}")
                default_action_performed = True

            # Priority 3: If filters are configured, show filtered summary
            elif filter_projects or filter_statuses:
                print(
                    "🎯 Auto-generating filtered summary based on environment configuration"
                )
                print(
                    f"🔧 Project filters: {', '.join(filter_projects) if filter_projects else 'None'}"
                )
                print(
                    f"🔧 Status filters: {', '.join(filter_statuses) if filter_statuses else 'None'}"
                )
                print()

                client.print_metadata_summary()
                print(
                    f"\n💡 Tip: Set JIRA_DEFAULT_PROJECT or JIRA_DEFAULT_PROJECTS to auto-pull data"
                )
                default_action_performed = True

            # Priority 4: No specific configuration, show summary and guidance
            if not default_action_performed:
                print(
                    "📋 No specific project configuration found - showing system summary"
                )
                print()

                # Show quick summary
                client.print_metadata_summary()

                print("\n" + "=" * 60)
                print("🔧 Quick Setup Guide:")
                print("Add to your .env file to enable auto-mode:")
                print()
                print("# For single project auto-pull:")
                print("JIRA_DEFAULT_PROJECT=YOUR_PROJECT_KEY")
                print()
                print("# For multiple projects auto-pull:")
                print("JIRA_DEFAULT_PROJECTS=PROJ1,PROJ2,PROJ3")
                print()
                print("# Optional filtering:")
                print("JIRA_FILTER_PROJECTS=BACKEND,FRONTEND")
                print("JIRA_FILTER_STATUSES=In Progress,Done")
                print("JIRA_DEFAULT_MAX_ISSUES=500")
                print()
                print("📋 Available Commands:")
                print("  --summary         : Print metadata summary")
                print("  --list-projects   : List all available projects")
                print("  --pull-all        : Pull data for ALL projects")
                print("  --local-summary   : Show local files summary")
                print()
                print("💡 With proper .env setup, just run: python jira_client.py")

            print(f"\n🔧 Current Environment Configuration:")
            print(f"  JIRA_DEFAULT_PROJECT: {env_default_project or '❌ Not set'}")
            print(f"  JIRA_DEFAULT_PROJECTS: {env_default_projects or '❌ Not set'}")
            print(f"  JIRA_DEFAULT_MAX_ISSUES: {env_max_issues}")
            print(f"  JIRA_FILTER_PROJECTS: {env_filter_projects or '❌ Not set'}")
            print(f"  JIRA_FILTER_STATUSES: {env_filter_statuses or '❌ Not set'}")
            print(f"  JIRA_LINKED_ISSUES_DEPTH: {env_linked_issues_depth}")
            print()
            print("📄 All data is saved as human-readable text files")
            print("💡 For all options: python jira_client.py --help")

    finally:
        client.close()


if __name__ == "__main__":
    main()
