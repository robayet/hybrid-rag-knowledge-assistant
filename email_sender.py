import logging
import os
import smtplib
from email import encoders
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List, Optional


class EmailSender:
    """Handles sending email summaries via Outlook Office 365."""

    def __init__(
        self,
        smtp_server: str,
        smtp_port: int,
        username: str,
        password: str,
        from_email: str,
        to_email: str,
        subject_prefix: str = "Confluence Summary:",
    ):
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.username = username
        self.password = password
        self.from_email = from_email
        self.to_email = to_email
        self.subject_prefix = subject_prefix
        self.logger = logging.getLogger(__name__)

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
            # Create message
            msg = MIMEMultipart()
            msg["From"] = self.from_email
            msg["To"] = self.to_email
            msg["Subject"] = f"{self.subject_prefix} {page_title}"

            # Create HTML body
            html_body = self._create_html_body(
                page_title, summary, key_points, sentiment, original_url
            )
            msg.attach(MIMEText(html_body, "html"))

            # Attach PDF if provided
            if pdf_path and os.path.exists(pdf_path):
                self._attach_file(msg, pdf_path, "application/pdf")

            # Send email
            self.logger.info(f"Sending email to {self.to_email}")

            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()  # Enable TLS
                server.login(self.username, self.password)

                text = msg.as_string()
                server.sendmail(self.from_email, self.to_email, text)

            self.logger.info("Email sent successfully")
            return True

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

    def _attach_file(self, msg: MIMEMultipart, file_path: str, content_type: str):
        """Attach a file to the email."""
        try:
            with open(file_path, "rb") as attachment:
                part = MIMEBase("application", "octet-stream")
                part.set_payload(attachment.read())

            encoders.encode_base64(part)
            part.add_header(
                "Content-Disposition",
                f"attachment; filename= {os.path.basename(file_path)}",
            )

            msg.attach(part)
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
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.username, self.password)
                self.logger.info("Email connection test successful")
                return True
        except Exception as e:
            self.logger.error(f"Email connection test failed: {e}")
            return False
