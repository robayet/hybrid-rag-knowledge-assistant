import json
import logging
import os
from typing import List, Optional

from O365 import Account


class EmailSenderOAuth:
    """Handles sending email summaries via Outlook Office 365 using OAuth2."""

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        tenant_id: str,
        from_email: str,
        to_email: str,
        subject_prefix: str = "Confluence Summary:",
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.tenant_id = tenant_id
        self.from_email = from_email
        self.to_email = to_email
        self.subject_prefix = subject_prefix
        self.logger = logging.getLogger(__name__)

        # Initialize O365 account
        self.account = Account((client_id, client_secret))
        self.mailbox = None

    def authenticate(self) -> bool:
        """Authenticate using OAuth2."""
        try:
            # Check if we have stored credentials
            if os.path.exists("o365_token.txt"):
                with open("o365_token.txt", "r") as f:
                    token_data = json.load(f)
                self.account.connection.load_token(token_data)
                self.logger.info("Loaded existing OAuth token")
            else:
                # First time authentication
                self.logger.info("First time authentication required")
                print("\n🔐 Office 365 OAuth2 Authentication Required")
                print("=" * 50)
                print("You need to authenticate with your Office 365 account.")
                print("A browser window will open for you to sign in.")
                print("After signing in, you'll be redirected to a local URL.")
                print("Copy the entire URL from your browser and paste it here.\n")

                # Start authentication flow
                if self.account.authenticate(scopes=["Mail.Send"]):
                    # Save token for future use
                    token_data = self.account.connection.token_backend.token
                    with open("o365_token.txt", "w") as f:
                        json.dump(token_data, f)
                    self.logger.info("Authentication successful, token saved")
                else:
                    self.logger.error("Authentication failed")
                    return False

            # Get mailbox
            self.mailbox = self.account.mailbox()
            return True

        except Exception as e:
            self.logger.error(f"Authentication error: {e}")
            return False

    def send_summary_email(
        self,
        page_title: str,
        summary: str,
        key_points: Optional[List[str]] = None,
        sentiment: Optional[dict] = None,
        pdf_path: Optional[str] = None,
        original_url: str = "",
    ) -> bool:
        """Send a summary email with optional attachments."""
        try:
            if not self.mailbox:
                if not self.authenticate():
                    return False

            # Create message
            message = self.mailbox.new_message()
            message.subject = f"{self.subject_prefix} {page_title}"
            message.to.add(self.to_email)

            # Create HTML body
            html_body = self._create_html_body(
                page_title, summary, key_points, sentiment, original_url
            )
            message.body = html_body

            # Attach PDF if provided
            if pdf_path and os.path.exists(pdf_path):
                self._attach_file(message, pdf_path)

            # Send email
            self.logger.info(f"Sending email to {self.to_email}")

            if message.send():
                self.logger.info("Email sent successfully")
                return True
            else:
                self.logger.error("Failed to send email")
                return False

        except Exception as e:
            self.logger.error(f"Error sending email: {e}")
            return False

    def _create_html_body(
        self,
        page_title: str,
        summary: str,
        key_points: Optional[List[str]] = None,
        sentiment: Optional[dict] = None,
        original_url: str = "",
    ) -> str:
        """Create HTML email body."""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .header {{ background-color: #0078d4; color: white; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; padding: 15px; border-left: 4px solid #0078d4; background-color: #f8f9fa; }}
                .key-points {{ margin: 10px 0; }}
                .key-points li {{ margin: 5px 0; }}
                .sentiment {{ display: inline-block; padding: 5px 10px; border-radius: 3px; margin: 5px; }}
                .sentiment.positive {{ background-color: #d4edda; color: #155724; }}
                .sentiment.negative {{ background-color: #f8d7da; color: #721c24; }}
                .sentiment.neutral {{ background-color: #d1ecf1; color: #0c5460; }}
                .footer {{ margin-top: 30px; padding: 15px; background-color: #f8f9fa; border-radius: 5px; font-size: 12px; color: #666; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>📄 Confluence Page Summary</h1>
                <h2>{page_title}</h2>
            </div>
        """

        if original_url:
            html += f'<p><strong>Source:</strong> <a href="{original_url}">{original_url}</a></p>'

        html += f"""
            <div class="section">
                <h3>📝 Summary</h3>
                <p>{summary.replace(chr(10), '<br>')}</p>
            </div>
        """

        if key_points:
            html += '<div class="section"><h3>🔑 Key Points</h3><ul class="key-points">'
            for point in key_points:
                html += f"<li>{point}</li>"
            html += "</ul></div>"

        if sentiment:
            sentiment_class = sentiment.get("sentiment", "neutral")
            html += f"""
                <div class="section">
                    <h3>📊 Sentiment Analysis</h3>
                    <p><strong>Sentiment:</strong> <span class="sentiment {sentiment_class}">{sentiment.get('sentiment', 'unknown')}</span></p>
                    <p><strong>Tone:</strong> {sentiment.get('tone', 'unknown')}</p>
                    <p><strong>Confidence:</strong> {sentiment.get('confidence', 'unknown')}</p>
                    <p><strong>Reasoning:</strong> {sentiment.get('reasoning', 'unknown')}</p>
                </div>
            """

        html += (
            """
            <div class="footer">
                <p>This summary was generated automatically using Ollama AI.</p>
                <p>Generated on: """
            + self._get_current_timestamp()
            + """</p>
            </div>
        </body>
        </html>
        """
        )

        return html

    def _attach_file(self, message, file_path: str):
        """Attach a file to the email."""
        try:
            message.attachments.add(file_path)
            self.logger.info(f"Attached file: {file_path}")
        except Exception as e:
            self.logger.error(f"Error attaching file {file_path}: {e}")

    def _get_current_timestamp(self) -> str:
        """Get current timestamp in a readable format."""
        from datetime import datetime

        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def test_connection(self) -> bool:
        """Test email connection."""
        try:
            return self.authenticate()
        except Exception as e:
            self.logger.error(f"Email connection test failed: {e}")
            return False
