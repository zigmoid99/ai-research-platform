"""
Report Renderer — Markdown to PDF Conversion.

Converts the final markdown report into a styled PDF using
WeasyPrint with a custom HTML/CSS template.

Blueprint spec: Pandoc + XeLaTeX. MVP simplification: WeasyPrint
renders HTML/CSS to PDF — simpler dependency chain, easier styling,
and no LaTeX installation required.
"""

import re
from pathlib import Path

import structlog
from jinja2 import Environment, FileSystemLoader

logger = structlog.get_logger()

TEMPLATES_DIR = Path(__file__).parent / "templates"


async def render_pdf(
    markdown_content: str,
    output_path: str,
    vertical: str = "",
    week_id: str = "",
) -> str:
    """
    Render a markdown report to PDF.
    
    Args:
        markdown_content: The full markdown report text
        output_path: Where to save the PDF
        vertical: Vertical name (for header/footer)
        week_id: Week identifier (for header/footer)
        
    Returns:
        Path to the generated PDF
    """
    try:
        import markdown
        from weasyprint import HTML

        # Convert markdown to HTML
        html_body = markdown.markdown(
            markdown_content,
            extensions=["tables", "fenced_code", "toc"],
        )

        # Load HTML template
        env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)))
        template = env.get_template("report.html")

        full_html = template.render(
            title=f"AI Industry Intelligence — {vertical.title()} — {week_id}",
            vertical=vertical.title(),
            week_id=week_id,
            body=html_body,
        )

        # Render to PDF
        HTML(string=full_html).write_pdf(output_path)

        logger.info("pdf_rendered", output=output_path)
        return output_path

    except ImportError as e:
        logger.warning("pdf_render_deps_missing", error=str(e))
        # Fallback: save as HTML
        html_path = output_path.replace(".pdf", ".html")
        Path(html_path).write_text(f"<html><body>{markdown_content}</body></html>")
        logger.info("html_fallback_saved", output=html_path)
        return html_path
