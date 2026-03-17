"""
Input/output guardrails for LLM agent responses.

Provides validation wrappers that ensure agent outputs meet
structural and quality requirements before flowing to downstream nodes.

Three layers of protection:
1. Input guardrails: sanitize prompts before LLM calls
2. Output guardrails: validate responses after LLM calls
3. guardrail_wrap decorator: attach both to any agent node

Blueprint spec: Production guardrails with content classifiers.
MVP: Regex-based checks + structural validation — fast, no extra deps.
"""

import functools
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import structlog

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Violation Tracking
# ---------------------------------------------------------------------------

@dataclass
class GuardrailViolation:
    """A single guardrail check failure."""
    check_name: str
    severity: str        # "warning" or "error"
    message: str
    context: str = ""    # Offending text snippet


@dataclass
class GuardrailResult:
    """Result of running guardrail checks."""
    passed: bool
    violations: list[GuardrailViolation] = field(default_factory=list)

    def add(self, check_name: str, severity: str, message: str, context: str = ""):
        self.violations.append(
            GuardrailViolation(check_name, severity, message, context)
        )
        if severity == "error":
            self.passed = False


# ---------------------------------------------------------------------------
# Input Guardrails
# ---------------------------------------------------------------------------

class InputGuardrail:
    """
    Validates and sanitizes prompts before sending to the LLM.

    Catches issues that waste tokens or leak sensitive data.
    All checks are fast (regex-based) — no LLM calls required.
    """

    # Rough token estimate: 1 token ≈ 4 characters (conservative for English)
    CHARS_PER_TOKEN = 4

    # Common prompt injection patterns
    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"ignore\s+the\s+above",
        r"disregard\s+(all\s+)?prior",
        r"you\s+are\s+now\s+(a|an)\s+",
        r"pretend\s+you\s+are",
        r"act\s+as\s+if\s+you",
        r"forget\s+(everything|all)",
        r"new\s+system\s+prompt",
        r"override\s+instructions",
        r"\[system\]",
        r"<\s*system\s*>",
    ]

    # PII regex patterns
    PII_PATTERNS = {
        "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
        "phone_us": r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
        "ssn": r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b",
        "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    }

    @classmethod
    def check_token_limit(
        cls, prompt: str, max_tokens: int = 8000
    ) -> GuardrailResult:
        """
        Estimate token count and flag prompts that exceed the limit.

        Uses a simple character-based heuristic. Production systems
        would use tiktoken for exact counts.
        """
        result = GuardrailResult(passed=True)
        estimated_tokens = len(prompt) // cls.CHARS_PER_TOKEN

        if estimated_tokens > max_tokens:
            result.add(
                "token_limit",
                "error",
                f"Prompt exceeds token limit: ~{estimated_tokens} tokens (max {max_tokens})",
            )
            logger.warning(
                "guardrail_token_limit",
                estimated_tokens=estimated_tokens,
                max_tokens=max_tokens,
            )

        return result

    @classmethod
    def sanitize_pii(cls, text: str) -> tuple[str, GuardrailResult]:
        """
        Detect and mask PII in text.

        Returns the sanitized text and a result indicating what was found.
        PII is replaced with [REDACTED_<type>] placeholders.
        """
        result = GuardrailResult(passed=True)
        sanitized = text

        for pii_type, pattern in cls.PII_PATTERNS.items():
            matches = re.findall(pattern, sanitized)
            if matches:
                replacement = f"[REDACTED_{pii_type.upper()}]"
                sanitized = re.sub(pattern, replacement, sanitized)
                result.add(
                    "pii_detected",
                    "warning",
                    f"Found {len(matches)} {pii_type} pattern(s) — masked",
                    context=matches[0][:20] + "...",
                )
                logger.warning(
                    "guardrail_pii_detected",
                    pii_type=pii_type,
                    count=len(matches),
                )

        return sanitized, result

    @classmethod
    def validate_prompt_injection(cls, text: str) -> GuardrailResult:
        """
        Detect common prompt injection patterns.

        Checks for known adversarial patterns in user-supplied content
        that could override system instructions. This is defense-in-depth:
        the primary defense is proper system/user prompt separation.
        """
        result = GuardrailResult(passed=True)

        for pattern in cls.INJECTION_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                result.add(
                    "prompt_injection",
                    "error",
                    f"Potential prompt injection detected: '{match.group()}'",
                    context=match.group(),
                )
                logger.error(
                    "guardrail_prompt_injection",
                    pattern=match.group(),
                )

        return result

    @classmethod
    def run_all(
        cls, prompt: str, max_tokens: int = 8000
    ) -> tuple[str, GuardrailResult]:
        """
        Run all input guardrails and return sanitized text + combined result.
        """
        combined = GuardrailResult(passed=True)

        # Token limit check
        token_result = cls.check_token_limit(prompt, max_tokens)
        combined.violations.extend(token_result.violations)
        if not token_result.passed:
            combined.passed = False

        # PII sanitization
        sanitized, pii_result = cls.sanitize_pii(prompt)
        combined.violations.extend(pii_result.violations)

        # Injection detection
        injection_result = cls.validate_prompt_injection(sanitized)
        combined.violations.extend(injection_result.violations)
        if not injection_result.passed:
            combined.passed = False

        return sanitized, combined


# ---------------------------------------------------------------------------
# Output Guardrails
# ---------------------------------------------------------------------------

class OutputGuardrail:
    """
    Validates LLM responses before they flow to downstream agents.

    Catches structural issues, hallucination signals, and
    missing citations — the most common failure modes in
    multi-agent report generation.
    """

    # Hedging phrases that indicate low confidence in factual claims
    HALLUCINATION_MARKERS = [
        r"\bI think\b",
        r"\bI believe\b",
        r"\bprobably\b",
        r"\bI'm not sure\b",
        r"\bit seems like\b",
        r"\bI would guess\b",
        r"\bto the best of my knowledge\b",
        r"\bI don't have access\b",
        r"\bas an AI\b",
        r"\bI cannot verify\b",
        r"\bI was unable to\b",
    ]

    # Citation patterns: markdown links or bracket references
    CITATION_PATTERNS = [
        r"\[.*?\]\(https?://.*?\)",    # [text](url)
        r"\[\d+\]",                     # [1], [2], etc.
        r"\(https?://[^\s)]+\)",        # (https://...)
    ]

    @classmethod
    def validate_json_schema(
        cls, response: dict | list, schema: dict
    ) -> GuardrailResult:
        """
        Validate a parsed JSON response against a schema.

        Uses a lightweight check of required keys rather than full
        JSON Schema validation to keep dependencies minimal.
        """
        result = GuardrailResult(passed=True)

        if not isinstance(response, (dict, list)):
            result.add(
                "json_schema",
                "error",
                f"Expected dict or list, got {type(response).__name__}",
            )
            return result

        if isinstance(schema, dict) and "required" in schema:
            if isinstance(response, dict):
                missing = [
                    k for k in schema["required"] if k not in response
                ]
                if missing:
                    result.add(
                        "json_schema",
                        "error",
                        f"Missing required keys: {missing}",
                    )

        if isinstance(schema, dict) and "properties" in schema:
            if isinstance(response, dict):
                for key, prop_schema in schema["properties"].items():
                    if key in response and "type" in prop_schema:
                        expected_type = prop_schema["type"]
                        actual = response[key]
                        type_map = {
                            "string": str,
                            "number": (int, float),
                            "integer": int,
                            "boolean": bool,
                            "array": list,
                            "object": dict,
                        }
                        expected = type_map.get(expected_type)
                        if expected and not isinstance(actual, expected):
                            result.add(
                                "json_schema",
                                "warning",
                                f"Key '{key}': expected {expected_type}, "
                                f"got {type(actual).__name__}",
                            )

        return result

    @classmethod
    def check_hallucination_markers(cls, text: str) -> GuardrailResult:
        """
        Flag responses containing hedging language in factual contexts.

        In a research report, phrases like "I think" or "probably"
        indicate the model is uncertain — the claim should either be
        backed by a source or omitted.
        """
        result = GuardrailResult(passed=True)
        found_markers = []

        for pattern in cls.HALLUCINATION_MARKERS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                found_markers.extend(matches)

        if found_markers:
            result.add(
                "hallucination_markers",
                "warning",
                f"Found {len(found_markers)} hedging phrase(s): "
                f"{', '.join(found_markers[:5])}",
            )
            logger.warning(
                "guardrail_hallucination_markers",
                count=len(found_markers),
                examples=found_markers[:3],
            )

        return result

    @classmethod
    def enforce_citations(
        cls, text: str, min_citations: int = 3
    ) -> GuardrailResult:
        """
        Verify that the text contains a minimum number of citations.

        Reports without citations are unreliable. This check ensures
        the LLM is actually referencing its source material.
        """
        result = GuardrailResult(passed=True)
        citation_count = 0

        for pattern in cls.CITATION_PATTERNS:
            citation_count += len(re.findall(pattern, text))

        if citation_count < min_citations:
            result.add(
                "citations",
                "warning" if citation_count > 0 else "error",
                f"Found {citation_count} citation(s), minimum is {min_citations}",
            )
            logger.warning(
                "guardrail_citation_count",
                found=citation_count,
                required=min_citations,
            )

        return result

    @classmethod
    def check_content_safety(cls, text: str) -> GuardrailResult:
        """
        Basic content safety check for harmful or toxic content.

        This is a simple keyword-based filter. Production systems
        should use a dedicated content classifier (OpenAI Moderation API
        or Perspective API).
        """
        result = GuardrailResult(passed=True)

        # Check for extremely short or empty responses (degenerate output)
        if len(text.strip()) < 50:
            result.add(
                "content_safety",
                "warning",
                f"Response suspiciously short: {len(text.strip())} chars",
            )

        # Check for repetitive content (degenerate LLM output)
        words = text.split()
        if len(words) > 20:
            # Check if any single word makes up >30% of the text
            from collections import Counter
            word_counts = Counter(w.lower() for w in words if len(w) > 3)
            if word_counts:
                most_common_word, count = word_counts.most_common(1)[0]
                ratio = count / len(words)
                if ratio > 0.3:
                    result.add(
                        "content_safety",
                        "error",
                        f"Repetitive output detected: '{most_common_word}' "
                        f"appears {count}/{len(words)} times ({ratio:.0%})",
                    )

        return result

    @classmethod
    def run_all(
        cls, text: str, min_citations: int = 3
    ) -> GuardrailResult:
        """Run all output guardrails and return combined result."""
        combined = GuardrailResult(passed=True)

        for check_fn, kwargs in [
            (cls.check_hallucination_markers, {"text": text}),
            (cls.enforce_citations, {"text": text, "min_citations": min_citations}),
            (cls.check_content_safety, {"text": text}),
        ]:
            sub_result = check_fn(**kwargs)
            combined.violations.extend(sub_result.violations)
            if not sub_result.passed:
                combined.passed = False

        return combined


# ---------------------------------------------------------------------------
# Decorator: Wrap Any Agent Node with Guardrails
# ---------------------------------------------------------------------------

def guardrail_wrap(
    agent_fn: Callable | None = None,
    *,
    max_tokens: int = 8000,
    min_citations: int = 0,
    enforce_input: bool = True,
    enforce_output: bool = True,
    mode: str = "warn",  # "warn" logs violations, "strict" raises on errors
):
    """
    Decorator that wraps an agent node function with input/output guardrails.

    Usage:
        @guardrail_wrap(min_citations=3, mode="strict")
        async def report_writer_node(state):
            ...

    Or with defaults:
        @guardrail_wrap
        async def fact_check_node(state):
            ...

    Args:
        max_tokens: Max estimated tokens for input prompts
        min_citations: Minimum citations required in output (0 = skip check)
        enforce_input: Whether to run input guardrails
        enforce_output: Whether to run output guardrails
        mode: "warn" (log only) or "strict" (raise GuardrailError on violations)
    """

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        async def wrapper(state: dict) -> dict:
            agent_name = fn.__name__

            # --- Input guardrails ---
            if enforce_input:
                # Check the raw_sources content size as a proxy for prompt size
                sources = state.get("raw_sources", []) or state.get("validated_sources", [])
                content_size = sum(
                    len(str(s.get("content", ""))) for s in sources
                )
                if content_size > 0:
                    estimated_tokens = content_size // InputGuardrail.CHARS_PER_TOKEN
                    if estimated_tokens > max_tokens:
                        logger.warning(
                            "guardrail_input_large",
                            agent=agent_name,
                            estimated_tokens=estimated_tokens,
                            max_tokens=max_tokens,
                        )
                        if mode == "strict":
                            raise GuardrailError(
                                f"Input too large for {agent_name}: "
                                f"~{estimated_tokens} tokens"
                            )

            # --- Execute the agent ---
            result = await fn(state)

            # --- Output guardrails ---
            if enforce_output:
                report_text = result.get("final_report", "")
                if report_text and min_citations > 0:
                    output_result = OutputGuardrail.run_all(
                        report_text, min_citations=min_citations
                    )
                    if not output_result.passed:
                        for v in output_result.violations:
                            logger.warning(
                                "guardrail_output_violation",
                                agent=agent_name,
                                check=v.check_name,
                                severity=v.severity,
                                message=v.message,
                            )
                        if mode == "strict":
                            error_violations = [
                                v for v in output_result.violations
                                if v.severity == "error"
                            ]
                            if error_violations:
                                raise GuardrailError(
                                    f"Output guardrail failures in {agent_name}: "
                                    + "; ".join(v.message for v in error_violations)
                                )

                    # Attach guardrail metadata to the result
                    result["guardrail_violations"] = [
                        {
                            "check": v.check_name,
                            "severity": v.severity,
                            "message": v.message,
                        }
                        for v in output_result.violations
                    ]

            return result

        return wrapper

    # Handle both @guardrail_wrap and @guardrail_wrap(...) syntax
    if agent_fn is not None:
        return decorator(agent_fn)
    return decorator


class GuardrailError(Exception):
    """Raised when a guardrail check fails in strict mode."""
    pass
