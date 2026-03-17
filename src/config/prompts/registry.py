"""
Prompt Registry — Versioned prompt management for agents.

Loads agent prompts from YAML configuration files, supporting
multiple versions per agent for A/B testing and iteration.

Usage:
    from src.config.prompts.registry import PromptRegistry
    
    registry = PromptRegistry()
    prompt = registry.get_prompt("source_scout")
    prompt_v2 = registry.get_prompt("source_scout", version="v2")

Design: Prompts live in YAML files (one per agent) rather than
hardcoded in Python. This enables:
- Non-engineers to review and edit prompts
- Version control with meaningful diffs
- A/B testing different prompt versions
- Prompt auditing for compliance (defense vertical)
"""

from pathlib import Path
from typing import Any

import yaml
import structlog

logger = structlog.get_logger()

PROMPTS_DIR = Path(__file__).parent


class PromptRegistry:
    """
    Loads and manages versioned prompts for all agents.

    Prompts are stored as YAML files in src/config/prompts/.
    Each file defines a default version and optional variants.
    """

    def __init__(self, prompts_dir: Path | None = None):
        """
        Args:
            prompts_dir: Directory containing prompt YAML files.
                        Defaults to the package directory.
        """
        self.prompts_dir = prompts_dir or PROMPTS_DIR
        self._cache: dict[str, dict] = {}
        self._load_all()

    def _load_all(self):
        """Load all prompt YAML files from the prompts directory."""
        for yaml_path in self.prompts_dir.glob("*.yaml"):
            try:
                data = yaml.safe_load(yaml_path.read_text())
                if data and "agent" in data:
                    agent_name = data["agent"]
                    self._cache[agent_name] = data
                    logger.debug("prompt_loaded", agent=agent_name, path=str(yaml_path))
            except Exception as e:
                logger.error("prompt_load_error", path=str(yaml_path), error=str(e))

        logger.info("prompt_registry_initialized", agents=list(self._cache.keys()))

    def get_prompt(
        self, agent_name: str, version: str = "v1"
    ) -> dict[str, Any]:
        """
        Get a prompt configuration for an agent.

        Args:
            agent_name: The agent name (e.g., "source_scout")
            version: Prompt version (default "v1", or "v2", etc.)

        Returns:
            Dict with at minimum "system_prompt" key. May also include
            "user_prompt_template", "temperature", "model" overrides.

        Raises:
            KeyError: If agent or version not found.
        """
        if agent_name not in self._cache:
            raise KeyError(
                f"No prompts found for agent '{agent_name}'. "
                f"Available: {list(self._cache.keys())}"
            )

        data = self._cache[agent_name]

        # Check if requesting a variant version
        if version != "v1" and "variants" in data:
            if version in data["variants"]:
                variant = data["variants"][version]
                # Merge variant over base — variant fields override base
                result = {
                    "system_prompt": data.get("system_prompt", ""),
                    "version": version,
                    "agent": agent_name,
                }
                result.update(variant)
                return result
            else:
                raise KeyError(
                    f"Version '{version}' not found for agent '{agent_name}'. "
                    f"Available: {self.list_versions(agent_name)}"
                )

        # Return the base (v1) version
        return {
            "agent": agent_name,
            "version": data.get("version", "v1"),
            "system_prompt": data.get("system_prompt", ""),
            "user_prompt_template": data.get("user_prompt_template", ""),
            "temperature": data.get("temperature"),
            "model": data.get("model"),
        }

    def list_agents(self) -> list[str]:
        """List all agents that have registered prompts."""
        return sorted(self._cache.keys())

    def list_versions(self, agent_name: str) -> list[str]:
        """List all available versions for an agent."""
        if agent_name not in self._cache:
            return []

        versions = ["v1"]
        data = self._cache[agent_name]
        if "variants" in data:
            versions.extend(sorted(data["variants"].keys()))
        return versions

    def get_changelog(self, agent_name: str, version: str) -> str:
        """Get the changelog entry for a specific version."""
        if agent_name not in self._cache:
            return ""
        data = self._cache[agent_name]
        if version == "v1":
            return data.get("changelog", "Initial version")
        variants = data.get("variants", {})
        if version in variants:
            return variants[version].get("changelog", "")
        return ""

    def reload(self):
        """Force-reload all prompts from disk."""
        self._cache.clear()
        self._load_all()
        logger.info("prompt_registry_reloaded")


# Singleton instance for convenience
_registry: PromptRegistry | None = None


def get_registry() -> PromptRegistry:
    """Get or create the singleton PromptRegistry."""
    global _registry
    if _registry is None:
        _registry = PromptRegistry()
    return _registry
