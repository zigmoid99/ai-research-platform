"""
CLI Interface for the AI Research Platform.

Provides command-line access to run pipelines, generate reports,
and manage the platform.

Usage:
    python -m src.cli run --vertical finance
    python -m src.cli run --vertical finance --week 2026-W12
    python -m src.cli run-all
    python -m src.cli list-verticals
"""

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from src.config.settings import settings

app = typer.Typer(
    name="airp",
    help="AI Research Platform — Multi-Agent Industry Intelligence",
)
console = Console()


@app.command()
def run(
    vertical: str = typer.Option(..., "--vertical", "-v", help="Industry vertical to process"),
    week_id: str = typer.Option(None, "--week", "-w", help="Week ID (e.g., 2026-W12). Auto-generated if omitted."),
    output_dir: str = typer.Option(None, "--output", "-o", help="Output directory for reports"),
):
    """Run the full pipeline for a single industry vertical."""
    if vertical not in settings.verticals:
        console.print(f"[red]Unknown vertical: {vertical}[/red]")
        console.print(f"Available: {', '.join(settings.verticals)}")
        raise typer.Exit(1)

    console.print(Panel(
        f"[bold blue]AI Research Platform[/bold blue]\n"
        f"Vertical: [green]{vertical}[/green]\n"
        f"Week: [green]{week_id or 'auto'}[/green]",
        title="Pipeline Execution",
    ))

    async def _run():
        from src.agents.orchestrator import run_pipeline
        from src.report.renderer import render_pdf

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task(f"Processing {vertical}...", total=None)

            result = await run_pipeline(vertical, week_id)

            progress.update(task, description="Generating PDF...")

            # Save markdown report
            out_dir = Path(output_dir) if output_dir else settings.output_dir
            out_dir.mkdir(parents=True, exist_ok=True)

            wk = result.get("week_id", "unknown")
            md_path = out_dir / f"{vertical}_{wk}_report.md"
            md_path.write_text(result.get("final_report", "# No report generated"))

            # Render PDF
            pdf_path = out_dir / f"{vertical}_{wk}_report.pdf"
            try:
                await render_pdf(result.get("final_report", ""), str(pdf_path), vertical, wk)
                progress.update(task, description="Complete!")
            except Exception as e:
                console.print(f"[yellow]PDF rendering skipped: {e}[/yellow]")
                pdf_path = None

        # Print summary
        _print_summary(result, md_path, pdf_path)

    asyncio.run(_run())


@app.command("run-all")
def run_all(
    week_id: str = typer.Option(None, "--week", "-w", help="Week ID"),
):
    """Run the pipeline for all configured verticals."""
    console.print(Panel(
        f"[bold blue]AI Research Platform — Full Run[/bold blue]\n"
        f"Verticals: [green]{', '.join(settings.verticals)}[/green]",
        title="Multi-Vertical Execution",
    ))

    async def _run_all():
        from src.agents.orchestrator import run_pipeline
        results = {}
        for vertical in settings.verticals:
            console.print(f"\n[bold]Processing {vertical}...[/bold]")
            results[vertical] = await run_pipeline(vertical, week_id)
            console.print(f"[green]✓ {vertical} complete[/green]")

        console.print("\n[bold green]All verticals processed![/bold green]")
        for v, r in results.items():
            console.print(f"  {v}: {len(r.get('validated_sources', []))} sources, "
                         f"{len(r.get('case_studies', []))} case studies")

    asyncio.run(_run_all())


@app.command("list-verticals")
def list_verticals():
    """List all configured industry verticals."""
    table = Table(title="Configured Verticals")
    table.add_column("Vertical", style="cyan")
    table.add_column("Status", style="green")

    for v in settings.verticals:
        registry_path = settings.source_registries_dir / f"{v}.yaml"
        status = "✓ Configured" if registry_path.exists() else "✗ Missing registry"
        table.add_row(v, status)

    console.print(table)


def _print_summary(result: dict, md_path: Path, pdf_path: Path | None):
    """Print a summary of the pipeline results."""
    table = Table(title="Pipeline Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Vertical", result.get("vertical", "?"))
    table.add_row("Week", result.get("week_id", "?"))
    table.add_row("Status", result.get("status", "?"))
    table.add_row("Sources Collected", str(len(result.get("raw_sources", []))))
    table.add_row("Sources Validated", str(len(result.get("validated_sources", []))))
    table.add_row("Case Studies", str(len(result.get("case_studies", []))))
    table.add_row("Risk Flags", str(len(result.get("risks", []))))
    table.add_row("Report Words", str(len(result.get("final_report", "").split())))
    table.add_row("Markdown Report", str(md_path))
    if pdf_path:
        table.add_row("PDF Report", str(pdf_path))

    console.print(table)

    errors = result.get("errors", [])
    if errors:
        console.print(f"\n[yellow]Warnings/Errors ({len(errors)}):[/yellow]")
        for err in errors:
            console.print(f"  - [{err.get('agent', '?')}] {err.get('error', '?')}")


if __name__ == "__main__":
    app()
