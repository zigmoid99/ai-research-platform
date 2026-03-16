"""
Risk & Ethics Agent — Analysis & Synthesis Tier (Layer 4).

Flags regulatory compliance concerns, algorithmic bias risks, workforce
displacement data, privacy issues, and governance gaps specific to each vertical.

Blueprint requirement: Risk flags must reference specific regulatory frameworks
(GDPR, HIPAA, SR 11-7, etc.) or documented incidents.
"""

import structlog

from src.models.state import PipelineState
from src.llm.provider import complete_json

logger = structlog.get_logger()

# Vertical-specific regulatory frameworks
VERTICAL_FRAMEWORKS = {
    "finance": [
        "SR 11-7 (Model Risk Management)",
        "GDPR (EU General Data Protection Regulation)",
        "CCPA (California Consumer Privacy Act)",
        "SEC AI Guidance",
        "FINRA Rules on Algorithmic Trading",
        "Fair Lending Laws (ECOA, FHA)",
        "Bank Secrecy Act / AML",
        "OCC Bulletin 2011-12",
        "EU AI Act",
    ],
    "defense": [
        "DoD AI Ethics Principles",
        "Directive 3000.09 (Autonomous Weapons Policy)",
        "ITAR (International Traffic in Arms Regulations)",
        "EAR (Export Administration Regulations)",
        "Executive Order on AI Safety",
        "NATO AI Strategy",
        "Geneva Conventions (applicability to autonomous systems)",
        "EU AI Act (military exemptions)",
    ],
    "pharma": [
        "FDA AI/ML SaMD Guidance",
        "21 CFR Part 11 (Electronic Records)",
        "HIPAA (Health Insurance Portability and Accountability Act)",
        "EU AI Act (medical devices classification)",
        "ICH E6(R2) GCP Guidelines",
        "GDPR (patient data)",
        "Clinical Trials Regulation (EU)",
        "Pharmacovigilance regulations",
    ],
}


async def risk_analysis_node(state: PipelineState) -> dict:
    """
    LangGraph node: Identify risks and ethical concerns from validated sources.
    """
    validated_sources = state.get("validated_sources", [])
    case_studies = state.get("case_studies", [])
    vertical = state["vertical"]
    frameworks = VERTICAL_FRAMEWORKS.get(vertical, [])

    logger.info("risk_analysis_start", vertical=vertical)

    if not validated_sources:
        return {"risks": [], "status": "risk_analysis_empty"}

    # Compile source content
    source_texts = []
    for src in validated_sources[:15]:
        content = src.get("content", src.get("summary", src.get("content_snippet", "")))
        source_texts.append(f"Source: {src.get('url', '')}\n{content[:1000]}\n")

    case_study_text = ""
    if case_studies:
        case_study_text = "\n\nCase Studies Found:\n" + "\n".join(
            f"- {cs.get('company_name', '?')}: {cs.get('use_case', '?')}"
            for cs in case_studies
        )

    prompt = f"""Analyze AI adoption in the {vertical} industry for regulatory, ethical,
and operational risks. Review both the source content and identified case studies.

Sources:
{chr(10).join(source_texts)}
{case_study_text}

Relevant regulatory frameworks for {vertical}:
{chr(10).join(f"- {fw}" for fw in frameworks)}

Identify risks in these categories:
1. regulatory: Non-compliance with specific regulations
2. bias: Algorithmic bias, fairness, and discrimination concerns
3. workforce: Job displacement, skill gap, workforce transition
4. privacy: Data protection, PII handling, consent issues
5. governance: Accountability gaps, oversight deficiencies, explainability
6. security: Cybersecurity, adversarial attacks, data integrity
7. reliability: Model drift, hallucination risks, failure modes

For each risk:
- Reference a SPECIFIC regulatory framework from the list above
- Rate severity as high/medium/low
- Identify affected subsectors
- Suggest a concrete mitigation strategy
- Cite the source URL where this risk was identified or implied

Respond as JSON:
{{
  "risks": [
    {{
      "risk_type": "regulatory",
      "description": "Banks deploying LLMs for credit decisions without SR 11-7 model validation",
      "regulatory_framework": "SR 11-7 (Model Risk Management)",
      "severity": "high",
      "affected_subsectors": ["retail banking", "lending"],
      "source_urls": ["https://..."],
      "mitigation_suggestion": "Implement model risk governance framework..."
    }}
  ]
}}

Aim for 5-8 distinct risks covering multiple categories."""

    try:
        result = await complete_json(
            prompt=prompt,
            system_prompt=(
                f"You are a risk and compliance specialist for the {vertical} industry "
                "with deep knowledge of AI regulation. Be specific about regulatory "
                "frameworks. Do not generate generic risks — tie each to evidence from sources."
            ),
        )

        risks = result.get("risks", [])

        logger.info("risk_analysis_complete", vertical=vertical, risks_found=len(risks))

        return {
            "risks": risks,
            "status": "risk_analysis_complete",
            "execution_log": [{
                "agent": "risk_analyst",
                "risks_found": len(risks),
                "risk_types": list(set(r.get("risk_type", "") for r in risks)),
                "high_severity": sum(1 for r in risks if r.get("severity") == "high"),
            }],
        }

    except Exception as e:
        logger.error("risk_analysis_failed", error=str(e)[:200])
        return {
            "risks": [],
            "status": "risk_analysis_failed",
            "errors": [{"agent": "risk_analyst", "error": str(e)[:200]}],
        }
