# Chapter 6: Report Generation Pipeline

The pipeline's final tier converts structured data into something humans actually read. By the time `report_writer_node` runs, five upstream agents have produced `validated_sources`, `quantitative_data`, `case_studies`, `risks`, and `trend_analysis` — all typed, validated, and sitting in `PipelineState`. The report generation tier's job is to turn that accumulated state into a polished PDF without any further analysis.

This chapter covers two distinct problems: **content assembly** (having the report writer agent write coherent markdown from structured inputs) and **rendering** (converting that markdown into a professionally formatted PDF). These are separate concerns, and keeping them separate pays dividends in testability, flexibility, and developer experience.

---

## Why Report Rendering Is an Agent Output Problem

Most multi-agent pipelines treat output formatting as an afterthought — dump the final text somewhere and call it done. This platform treats it as a first-class architectural decision, and the separation between writing and rendering is the key design choice.

The report writer agent has one job: produce well-structured markdown from structured state. The renderer has one job: convert markdown to PDF. Neither knows anything about the other.

This separation matters for three reasons.

**Testability.** You can test the report writer against fixed state fixtures and assert on markdown structure without ever invoking WeasyPrint. You can test the renderer against fixed markdown strings without running any LLM calls. The two failure modes — bad content, bad formatting — are debuggable in isolation.

**Template flexibility.** Swapping from WeasyPrint to Pandoc, or from the current report template to a white-label version for a specific client, requires changing `renderer.py` and `report.html`. The report writer agent is untouched. Conversely, adding a new report section — say, a "Competitive Signals" block — requires changing only the prompt in `report_writer.py`. The renderer doesn't care about content structure.

**LLM output as an intermediate artifact.** The markdown file saved to disk by the CLI is a first-class artifact, not just a rendering intermediate. It can be version-controlled, diffed week over week, fed to other tools, and used as a regression test fixture. Treating markdown as an intermediate that exists solely to produce PDF would eliminate all of these use cases.

> **Blueprint vs. MVP:** The full blueprint specifies Pandoc + XeLaTeX as the rendering engine — academic-quality typesetting, full math support, extensive format-to-format conversion, and a mature ecosystem of LaTeX packages for complex layouts. The MVP uses WeasyPrint. The rationale: Pandoc + XeLaTeX requires a LaTeX distribution (~2GB), which complicates Docker images and local development setup on Windows. WeasyPrint renders HTML/CSS to PDF with no native dependencies beyond Python packages, CSS-based styling is immediately familiar to anyone who's worked on the web, and the output quality is entirely adequate for business intelligence reports. The production path to the blueprint is a single-file swap in `renderer.py`.

---

## The Report Writer Agent

`src/agents/report_writer.py` is the Report Assembly Tier (Layer 5) in the platform's architecture. It reads from six state fields and returns two: `final_report` (a markdown string) and a validation summary in `execution_log`.

```python
async def report_writer_node(state: PipelineState) -> dict:
    """
    LangGraph node: Assemble the final markdown report.
    
    Combines outputs from all prior agents into a standardized report.
    """
    vertical = state["vertical"]
    week_id = state.get("week_id", "Unknown")
    validated_sources = state.get("validated_sources", [])
    quant_data = state.get("quantitative_data", {})
    case_studies = state.get("case_studies", [])
    risks = state.get("risks", [])
    trend_analysis = state.get("trend_analysis", {})
```

Note what's absent: the agent doesn't read `raw_sources` or `rejected_sources`. It reads exclusively from the processed outputs of the validation and analysis tiers. This is intentional — the report writer should never have to re-evaluate whether a source is credible. That decision was made upstream.

### The System Prompt

The system prompt establishes the writer's persona and constraints before any data is introduced:

```python
REPORT_SYSTEM_PROMPT = """You are an expert industry intelligence report writer producing 
weekly AI adoption reports. Your writing must be:

1. NEUTRAL: Do not promote any vendor. Balance successes with failures.
2. QUANTITATIVE: Lead with numbers. Every claim needs a citation.
3. EVIDENCE-BASED: Only include information from the provided sources.
4. ACTIONABLE: Recommendations must be specific and implementable.
5. PROFESSIONAL: Write for C-suite executives and strategy teams.

Citation format: Use numbered references [1], [2], [3] inline. 
Every quantitative claim and every case study MUST have a citation.
Include full References section at the end in APA 7th edition format.

Never fabricate statistics or case studies. If data is insufficient, 
state "Data insufficient for this metric" rather than inventing numbers."""
```

Several design choices are worth calling out.

The `NEUTRAL` rule with its explicit "Balance successes with failures" instruction addresses a common LLM bias: models trained on marketing content tend to present AI deployments optimistically. The requirement for 40% challenges/failures (stated in the module docstring) counteracts this.

The `EVIDENCE-BASED` constraint — "Only include information from the provided sources" — is the primary hallucination guard. Without it, the model fills gaps in sparse input data with plausible-sounding but fabricated statistics. The complementary `"Never fabricate statistics"` line repeats the constraint in negative form, which has been shown to improve compliance.

The citation format instruction is specific and operational: numbered inline references, APA 7th edition, full References section. Vague instructions like "cite your sources" produce inconsistent results. Specific format requirements produce consistent ones.

### The Report Template in the User Prompt

The user prompt does something different from typical LLM prompts: it provides an explicit section-by-section template that the model must populate, not just describe. Each section heading comes with precise requirements:

```python
prompt = f"""Write a complete AI Industry Intelligence Report for the **{vertical.title()}** 
vertical, Week {week_id}.

Use ONLY the following data — do not add information not present here.

## INPUT DATA

### Quantitative Metrics
{metrics_text}

### Case Studies
{case_studies_text}

### Risk & Ethics Flags
{risks_text}

### Source List
{sources_list}

## REPORT TEMPLATE

Generate the report with these exact sections:

# AI Industry Intelligence — {vertical.title()} — Week {week_id}

## Executive Summary
Write 3-5 bullet points, each led with a quantitative finding.
Maximum 150 words total.

## Industry Snapshot
Current AI adoption metrics with inline citations [N].
Include a summary table of key metrics if there are 5+ metrics.

## Case Studies
For each case study (minimum 3), write a detailed 150-200 word narrative.
Include: company name, use case, technology, outcomes, timeline, citation.

## Technology Patterns
Most frequently mentioned AI models, frameworks, and tools.
Include frequency counts where available.

## Quantitative Analysis
Present a markdown table of all extracted metrics organized by category.
Columns: Metric | Value | Context | Source

## Recommendations
3-5 actionable next steps for {vertical} industry practitioners.
Each recommendation must be specific (not "consider adopting AI").

## Cautions & Risks
Summarize each identified risk with regulatory framework references.
Organize by severity (high → medium → low).

## Trend Analysis
Week-over-week and month-over-month changes on key metrics.
If no prior data exists, note "First report — baseline established."

## Data Sources & Methodology
List the data collection methods, API endpoints queried, date ranges.
Describe the multi-agent pipeline architecture briefly.

## References
Numbered APA 7th edition citations for every source referenced in the report.
Format: [N] Author/Organization. (Date). Title. Publication. URL"""
```

The structure here is a Jinja-like template — not executed by Jinja2, but written with the same compositional intent. The `{metrics_text}`, `{case_studies_text}`, `{risks_text}`, and `{sources_list}` slots are pre-formatted by helper functions before the f-string is assembled. The model sees a populated prompt, not a template with placeholders.

Two structural choices matter here. First, the `INPUT DATA` section comes before the `REPORT TEMPLATE` section. This establishes the data constraints before the model encounters the output requirements, making it harder for the model to reason about what it "should" find before being constrained to what actually exists. Second, section instructions are imperative and specific: "Write 150-200 word narrative" outperforms "write about case studies." Concrete constraints produce consistent output lengths.

---

## The `build_report_prompt` Helper Functions

The four helper functions — `_format_metrics`, `_format_case_studies`, `_format_risks`, `_format_sources_list` — transform raw dict/list data from `PipelineState` into structured text the LLM can reason over. Their design reflects a deliberate tradeoff.

### JSON Dump vs. Narrative Summary

You have two obvious options for serializing structured data into a prompt:

**Option A: JSON dump**
```python
prompt_data = json.dumps({
    "metrics": quant_data.get("metrics", []),
    "case_studies": case_studies,
    "risks": risks,
}, indent=2)
```

**Option B: Pre-formatted narrative text** (what this platform does)
```python
def _format_metrics(quant_data: dict) -> str:
    metrics = quant_data.get("metrics", [])
    if not metrics:
        return "No quantitative metrics extracted."

    lines = []
    for i, m in enumerate(metrics, 1):
        lines.append(
            f"{i}. **{m.get('metric_name', 'Unknown')}**: {m.get('value', 'N/A')} "
            f"(Context: {m.get('context', 'N/A')}) "
            f"[Source: {m.get('source_url', 'N/A')}]"
        )
    return "\n".join(lines)
```

The platform uses Option B for the core data blocks, and the reasoning is practical: pre-formatted text consumes fewer tokens than indented JSON, the model spends less "attention budget" parsing structure and more on the analytical task, and the formatting matches the style the model will reproduce in the report. A metric formatted as `**AI Adoption Rate in Fortune 500 Banks**: 42% (Context: Survey of 480 CIOs) [Source: https://...]` maps almost directly to a cited claim in the report.

The tradeoff: JSON dumps preserve full field fidelity and are trivially generated. Pre-formatted text requires maintenance when the data schema changes. For a stable schema like this platform's `QuantitativeMetric` structure, the token efficiency and output quality gains are worth the maintenance cost.

```python
def _format_case_studies(case_studies: list[dict]) -> str:
    if not case_studies:
        return "No case studies extracted."

    sections = []
    for i, cs in enumerate(case_studies, 1):
        sections.append(
            f"### Case Study {i}: {cs.get('company_name', 'Unknown')}\n"
            f"- Subsector: {cs.get('industry_subsector', 'N/A')}\n"
            f"- Use Case: {cs.get('use_case', 'N/A')}\n"
            f"- Tech Stack: {', '.join(cs.get('technology_stack', []))}\n"
            f"- Quantitative Outcomes: {', '.join(cs.get('outcomes_quantitative', []))}\n"
            f"- Qualitative Outcomes: {', '.join(cs.get('outcomes_qualitative', []))}\n"
            f"- Timeline: {cs.get('implementation_timeline', 'N/A')}\n"
            f"- Sources: {', '.join(cs.get('source_urls', []))}\n"
            f"- Summary: {cs.get('summary', 'N/A')}\n"
        )
    return "\n".join(sections)
```

The case study formatter uses markdown `###` headers inside the prompt. This is intentional: the model is being asked to produce a markdown report. Showing it pre-formatted markdown in the input primes it to use similar formatting in the output. The technique is a mild form of few-shot formatting guidance embedded in the data itself.

```python
def _format_risks(risks: list[dict]) -> str:
    if not risks:
        return "No specific risks identified."

    lines = []
    for i, r in enumerate(risks, 1):
        lines.append(
            f"{i}. [{r.get('severity', 'medium').upper()}] {r.get('risk_type', 'general')}: "
            f"{r.get('description', 'N/A')} "
            f"(Framework: {r.get('regulatory_framework', 'N/A')}) "
            f"[Sources: {', '.join(r.get('source_urls', []))}]"
        )
    return "\n".join(lines)
```

Severity is uppercased: `[HIGH]`, `[MEDIUM]`, `[LOW]`. This visual emphasis is preserved when the model incorporates risk descriptions into the report's "Cautions & Risks" section — without any additional instruction to prioritize high-severity items.

The sources list formatter caps at 30 sources — a pragmatic context window management decision. The report writer doesn't need every source in the reference pool; it needs the sources that were actually cited in the upstream data blocks.

```python
def _format_sources_list(sources: list[dict]) -> str:
    lines = []
    for i, s in enumerate(sources[:30], 1):
        lines.append(
            f"[{i}] {s.get('title', 'Unknown')}. {s.get('domain', '')}. "
            f"{s.get('date', s.get('publish_date', 'N/A'))}. {s.get('url', '')}"
        )
    return "\n".join(lines)
```

### Post-Generation Validation

After the LLM returns its markdown, `_validate_report` runs a lightweight quality check before the result is accepted:

```python
def _validate_report(report: str, case_studies: list, quant_data: dict) -> dict:
    word_count = len(report.split())
    has_references = "## References" in report or "## references" in report.lower()
    citation_count = report.count("[") - report.count("[]")  # Rough estimate

    required_sections = [
        "Executive Summary",
        "Industry Snapshot",
        "Case Studies",
        "Recommendations",
        "Cautions",
        "References",
    ]
    missing_sections = [s for s in required_sections if s.lower() not in report.lower()]

    return {
        "word_count": word_count,
        "has_references": has_references,
        "estimated_citations": citation_count,
        "missing_sections": missing_sections,
        "meets_min_length": word_count >= 1500,
    }
```

This isn't schema validation — the report is a markdown string, not structured data. It's a structural audit: required sections present, references included, minimum length met. The validation results go into `execution_log`, where they're visible in the CLI's summary table. Missing sections in the log are a signal to investigate the upstream data quality, not to retry the LLM call — if the case study extractor found zero named companies, the report's Case Studies section will be thin no matter how many retries you run.

---

## Markdown-to-PDF Rendering with WeasyPrint

`src/report/renderer.py` implements a three-stage pipeline:

```
markdown → HTML (python-markdown) → templated HTML (Jinja2) → PDF (WeasyPrint)
```

The full `render_pdf` function:

```python
async def render_pdf(
    markdown_content: str,
    output_path: str,
    vertical: str = "",
    week_id: str = "",
) -> str:
    try:
        import markdown
        from weasyprint import HTML

        # Stage 1: Convert markdown to HTML fragment
        html_body = markdown.markdown(
            markdown_content,
            extensions=["tables", "fenced_code", "toc"],
        )

        # Stage 2: Load HTML template and inject body
        env = Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)))
        template = env.get_template("report.html")

        full_html = template.render(
            title=f"AI Industry Intelligence — {vertical.title()} — {week_id}",
            vertical=vertical.title(),
            week_id=week_id,
            body=html_body,
        )

        # Stage 3: Render HTML to PDF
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
```

### Why Three Stages Beat Direct PDF Generation

Alternative approaches exist: `reportlab` for direct PDF construction, `fpdf2` for layout-based generation, or calling the WeasyPrint API directly with hand-written HTML strings. All of them collapse two or three of these stages. Here's why the three-stage pipeline is the right tradeoff for this use case.

**Markdown is the natural LLM output format.** The report writer agent returns markdown because that's what LLMs are trained to produce. Asking the model to produce valid HTML or ReportLab draw calls would require a different system prompt and constrain what markup the model can use. Accepting markdown and converting it preserves the agent's output as a first-class artifact.

**python-markdown handles conversion reliably.** The three extensions enabled matter: `tables` parses GFM-style pipe tables (essential — the Quantitative Analysis section is a table), `fenced_code` handles code blocks in methodology sections, and `toc` processes heading IDs that anchor the table of contents. The output is a clean HTML fragment — just body content, no `<html>` wrapper — which slots directly into the Jinja2 template's `{{ body }}` variable.

**Jinja2 separation keeps the template clean.** The `report.html` template is pure HTML/CSS with three template variables: `{{ title }}`, `{{ vertical }}`, `{{ week_id }}`, and `{{ body }}`. The template doesn't know anything about report content. Swapping the template — for a different brand, a different paper size, a different color scheme — requires no changes to `renderer.py`.

**WeasyPrint speaks CSS.** The styling lives entirely in the `<style>` block inside `report.html`. There's no separate API to learn, no rendering engine DSL, no coordinate system. CSS `@page` rules control headers, footers, and page numbers. CSS selectors control typography. Anyone who knows CSS can modify the report layout without touching Python.

---

## The HTML/CSS Template

`src/report/templates/report.html` is 139 lines. The CSS block is where the visual design lives.

### Page Setup and Running Headers/Footers

```css
@page {
    size: letter;
    margin: 1in;
    @top-center {
        content: "AI Industry Intelligence — {{ vertical }} — {{ week_id }}";
        font-size: 9pt;
        color: #666;
    }
    @bottom-center {
        content: "Page " counter(page) " of " counter(pages);
        font-size: 9pt;
        color: #666;
    }
    @bottom-right {
        content: "CONFIDENTIAL";
        font-size: 8pt;
        color: #999;
    }
}
```

CSS `@page` rules are the WeasyPrint superpower. The `@top-center`, `@bottom-center`, and `@bottom-right` margin boxes inject running content into every page — the vertical name and week ID in the header, page numbers in the footer, and a "CONFIDENTIAL" watermark in the bottom-right corner. The `counter(page)` and `counter(pages)` CSS functions handle pagination automatically. This alone justifies the WeasyPrint choice over raw HTML-to-PDF libraries that don't support CSS Paged Media.

The Jinja2 variables `{{ vertical }}` and `{{ week_id }}` appear directly inside the `@page` rule. Because the entire `report.html` file is a Jinja2 template, template variables work everywhere in the document — including inside CSS strings — not just in the body.

### Typography

```css
body {
    font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    font-size: 11pt;
    line-height: 1.6;
    color: #1a1a1a;
    max-width: 100%;
}

h1 {
    font-size: 22pt;
    color: #0d1b2a;
    border-bottom: 3px solid #1b4965;
    padding-bottom: 8px;
    margin-top: 36pt;
    page-break-before: auto;
}

h1:first-of-type {
    font-size: 26pt;
    text-align: center;
    border-bottom: none;
    margin-top: 72pt;
    margin-bottom: 36pt;
    page-break-before: avoid;
}

h2 {
    font-size: 16pt;
    color: #1b4965;
    border-bottom: 1px solid #bee9e8;
    padding-bottom: 4px;
    margin-top: 24pt;
}

h3 {
    font-size: 13pt;
    color: #415a77;
    margin-top: 16pt;
}
```

The `h1:first-of-type` rule creates a title page effect: the report title is centered with extra vertical space and no underline, while subsequent `h1` headings (which the LLM uses for major document breaks if any) get the standard treatment. The three-level heading hierarchy — `#0d1b2a` (near-black), `#1b4965` (navy), `#415a77` (medium blue) — creates visual hierarchy without aggressive color contrast.

`p { text-align: justify; }` is a deliberate choice for a professional report context. Justified text reads as more formal than left-aligned in print media. Combined with the 1in margins from `@page`, the result is a document that looks like it came from a professional services firm.

### Table Styling

```css
table {
    width: 100%;
    border-collapse: collapse;
    margin: 16pt 0;
    font-size: 10pt;
}

th {
    background-color: #1b4965;
    color: white;
    padding: 8px 12px;
    text-align: left;
    font-weight: 600;
}

td {
    padding: 6px 12px;
    border-bottom: 1px solid #dee2e6;
}

tr:nth-child(even) {
    background-color: #f8f9fa;
}
```

The Quantitative Analysis section of every report is a markdown table. The `python-markdown` `tables` extension converts it to a proper `<table>` element, and this CSS block transforms it into a presentable data table with navy header rows, alternating row shading, and cell padding. The `font-size: 10pt` for table content vs. `11pt` for body text is intentional — it allows wider tables to fit within the 1in margins without word-wrapping in cells.

### Blockquote Callout Styling

```css
blockquote {
    border-left: 4px solid #1b4965;
    padding: 8px 16px;
    margin: 16pt 0;
    background-color: #f0f7ff;
    font-style: italic;
}
```

The report writer agent uses `>` blockquotes for uncertainty flags — "Unconfirmed: adoption rate reported at 78% by vendor-sponsored study." In the rendered PDF, these become visually distinct callout boxes with a left border and light blue background. The blockquote styling is also used for any `> **Blueprint vs. MVP:**` callouts included in the markdown if you embed them in report content. The same CSS rule handles both patterns.

### Page Break Control

```css
/* Force page breaks before major sections */
h2:nth-of-type(n+3) {
    page-break-before: auto;
}
```

This rule lets WeasyPrint decide where to break before the third and subsequent `h2` headings. Without it, long sections would force major headings to the bottom of a page. The `page-break-before: avoid` on `h1:first-of-type` prevents the title from being split from the executive summary on the first page.

---

## Vertical-Specific Theming

The current template uses a single navy/blue color scheme (`#1b4965` as the primary accent). The platform's three verticals — finance, defense, pharma — could benefit from distinct visual identities that signal context at a glance.

The Jinja2 `{{ vertical }}` variable is already available in the template. A straightforward theming approach maps vertical names to CSS custom properties:

```html
<style>
    /* Vertical-specific theming via CSS custom properties */
    :root {
        {% if vertical == "Finance" %}
        --accent-primary: #1b4965;   /* Navy — financial services convention */
        --accent-secondary: #bee9e8;
        --heading-color: #0d1b2a;
        {% elif vertical == "Defense" %}
        --accent-primary: #3d5a3e;   /* Military green */
        --accent-secondary: #c8d8c9;
        --heading-color: #1a2b1a;
        {% elif vertical == "Pharma" %}
        --accent-primary: #6b3fa0;   /* Medical purple */
        --accent-secondary: #e8daf5;
        --heading-color: #2a1540;
        {% else %}
        --accent-primary: #1b4965;
        --accent-secondary: #bee9e8;
        --heading-color: #0d1b2a;
        {% endif %}
    }

    h2 { color: var(--accent-primary); }
    th { background-color: var(--accent-primary); }
    blockquote { border-left-color: var(--accent-primary); }
</style>
```

This approach keeps all theming logic inside the template file. `renderer.py` doesn't change — it already passes `vertical` to the Jinja2 context. The same CSS variable pattern extends to section ordering: if Defense reports should always lead with "Technology Patterns" rather than "Executive Summary," that reordering belongs in a vertical-specific template variant, not in the report writer's prompt.

For the MVP, a single template is sufficient. For a production deployment serving multiple enterprise clients with distinct branding requirements, the `env.get_template("report.html")` call in `renderer.py` becomes `env.get_template(f"report_{vertical}.html")` — each vertical gets its own template file, all sharing a base Jinja2 template via inheritance.

---

## CLI Integration

`src/cli.py` orchestrates the full flow from command invocation to final output files. The `run` command executes the complete pipeline:

```python
@app.command()
def run(
    vertical: str = typer.Option(..., "--vertical", "-v", help="Industry vertical to process"),
    week_id: str = typer.Option(None, "--week", "-w", help="Week ID (e.g., 2026-W12). Auto-generated if omitted."),
    output_dir: str = typer.Option(None, "--output", "-o", help="Output directory for reports"),
):
    """Run the full pipeline for a single industry vertical."""
```

Inside the async `_run()` closure, the sequence is:

```python
async def _run():
    from src.agents.orchestrator import run_pipeline
    from src.report.renderer import render_pdf

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(f"Processing {vertical}...", total=None)

        # 1. Run the full agent pipeline
        result = await run_pipeline(vertical, week_id)

        progress.update(task, description="Generating PDF...")

        # 2. Save markdown to disk
        out_dir = Path(output_dir) if output_dir else settings.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        wk = result.get("week_id", "unknown")
        md_path = out_dir / f"{vertical}_{wk}_report.md"
        md_path.write_text(result.get("final_report", "# No report generated"))

        # 3. Render PDF
        pdf_path = out_dir / f"{vertical}_{wk}_report.pdf"
        try:
            await render_pdf(result.get("final_report", ""), str(pdf_path), vertical, wk)
            progress.update(task, description="Complete!")
        except Exception as e:
            console.print(f"[yellow]PDF rendering skipped: {e}[/yellow]")
            pdf_path = None

    # 4. Print summary table
    _print_summary(result, md_path, pdf_path)
```

The sequencing here is deliberate. Step 2 saves markdown before step 3 attempts PDF rendering. If WeasyPrint fails for any reason, the markdown artifact is already on disk. The pipeline never exits without a human-readable output — either a PDF or a markdown file that any text editor can open.

The Rich progress spinner (`SpinnerColumn`) displays throughout the pipeline run. Since `run_pipeline` is async and can take 30-120 seconds depending on the number of sources and API latency, the spinner is the only signal that the process is alive. Indeterminate progress (no percentage, just a spinner) is the right choice when you can't meaningfully report partial completion across the agent stages.

### The Summary Table

After the pipeline completes, `_print_summary` renders a Rich table to the terminal:

```python
def _print_summary(result: dict, md_path: Path, pdf_path: Path | None):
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
```

This table serves a diagnostic function beyond just displaying output paths. "Sources Collected: 47 / Sources Validated: 12" is a signal that the fact-checker is being unusually aggressive — worth investigating. "Case Studies: 0" means the case study extractor found no named company deployments in the validated sources for this week — the report will have a thin Case Studies section and the prompt template's "minimum 3" requirement will surface in the LLM's output as "Data insufficient." The summary table makes these data quality issues visible without requiring you to open the report.

---

## Error Handling and Fallbacks

The renderer's `ImportError` fallback is worth examining carefully:

```python
except ImportError as e:
    logger.warning("pdf_render_deps_missing", error=str(e))
    # Fallback: save as HTML
    html_path = output_path.replace(".pdf", ".html")
    Path(html_path).write_text(f"<html><body>{markdown_content}</body></html>")
    logger.info("html_fallback_saved", output=html_path)
    return html_path
```

`ImportError` is caught, not a general `Exception`. This is intentional. WeasyPrint has native library dependencies (Cairo, Pango, libffi) that may not be installed on every development machine — particularly on macOS where they require Homebrew packages. The `ImportError` fallback handles exactly this case: the Python packages are present in the virtualenv, but the system libraries aren't.

The fallback saves an HTML file rather than abandoning output entirely. This is the right behavior for a local development workflow. The developer can open the HTML in a browser and see the content, even without the PDF. The file path returned is the HTML path — the CLI prints it in the summary table, so the developer knows exactly where to look.

The fallback HTML is intentionally minimal: `<html><body>{markdown_content}</body></html>`. It's the raw markdown, not the rendered HTML body from the Jinja2 template. The reasoning: the fallback triggers when dependencies are missing, which means even the python-markdown conversion might be at risk. Better to save the raw content reliably than to attempt partial rendering that might also fail.

In the CLI's `run` command, there's a second error boundary around the render step:

```python
try:
    await render_pdf(result.get("final_report", ""), str(pdf_path), vertical, wk)
    progress.update(task, description="Complete!")
except Exception as e:
    console.print(f"[yellow]PDF rendering skipped: {e}[/yellow]")
    pdf_path = None
```

This catches any exception — not just `ImportError` — and degrades gracefully to "PDF rendering skipped" with a yellow warning. The markdown is already saved. The pipeline run is not a failure just because the PDF renderer encountered an unexpected error. Yellow (warning) vs. red (error) in Rich's color scheme communicates this distinction visually: something didn't work perfectly, but the primary output is intact.

> **Blueprint vs. MVP:** The full blueprint specifies Pandoc + XeLaTeX for rendering. Pandoc supports direct markdown input (no python-markdown conversion step), LaTeX provides precision typographic control, and the ecosystem of LaTeX packages handles everything from chemical formulas to complex multi-column layouts. The migration path from WeasyPrint to Pandoc is a `renderer.py` replacement: the report writer agent's markdown output, the Jinja2 template structure, and the CLI orchestration are all unchanged. The only migration cost is building an equivalent `.tex` template to replace `report.html`, and installing a LaTeX distribution in the Docker image.

---

## Key Takeaways

- **Separate writing from rendering.** The report writer agent produces markdown; the renderer converts it to PDF. This separation makes both components independently testable and swappable.

- **The three-stage markdown → HTML → PDF pipeline earns its complexity.** Each stage solves a specific problem cleanly: markdown handles LLM output, python-markdown handles conversion, Jinja2 handles template injection, WeasyPrint handles typeset rendering. The alternative — direct PDF construction — conflates all four concerns into one opaque API.

- **Pre-format data before injecting into prompts.** Structured data (dicts, lists) should be converted to human-readable text by deterministic helpers before the LLM sees it. This reduces token usage, focuses the model's attention on analysis rather than parsing, and makes the prompt-to-output relationship easier to debug.

- **CSS `@page` rules are the right tool for document headers, footers, and pagination.** WeasyPrint's support for CSS Paged Media eliminates boilerplate that other PDF libraries require you to implement manually.

- **Graceful degradation is a developer experience feature.** The `ImportError` fallback in `renderer.py` means a missing system library produces a warning and an HTML file, not a crash. The try/except in `cli.py` means an unexpected render error produces a yellow warning, not a pipeline failure.

- **The CLI summary table is a data quality dashboard.** Source collection counts, validation pass rates, and case study counts tell you whether the upstream pipeline produced adequate input for a good report — before you open the PDF.

---

With reports generating reliably, the next challenge is ensuring they stay reliable. Chapter 7 covers testing strategies for multi-agent systems: how to write tests for LangGraph pipelines, mock LLM calls without sacrificing coverage, and build regression fixtures from real pipeline outputs.
