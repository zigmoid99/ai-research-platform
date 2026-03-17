"""Tests for the prompt registry."""

import pytest
from pathlib import Path

from src.config.prompts.registry import PromptRegistry


@pytest.fixture
def registry():
    """Create a PromptRegistry pointing at the actual prompts directory."""
    prompts_dir = Path(__file__).parent.parent / "src" / "config" / "prompts"
    return PromptRegistry(prompts_dir)


class TestPromptLoading:
    """Test basic prompt loading functionality."""

    def test_loads_agents(self, registry):
        agents = registry.list_agents()
        assert len(agents) >= 3
        assert "source_scout" in agents
        assert "fact_checker" in agents
        assert "report_writer" in agents

    def test_get_default_prompt(self, registry):
        prompt = registry.get_prompt("source_scout")
        assert "system_prompt" in prompt
        assert len(prompt["system_prompt"]) > 50
        assert prompt["version"] == "v1"
        assert prompt["agent"] == "source_scout"

    def test_get_v2_prompt(self, registry):
        prompt = registry.get_prompt("source_scout", version="v2")
        assert prompt["version"] == "v2"
        assert "system_prompt" in prompt
        assert len(prompt["system_prompt"]) > 50
        # V2 should be different from v1
        v1 = registry.get_prompt("source_scout", version="v1")
        assert prompt["system_prompt"] != v1["system_prompt"]

    def test_missing_agent_raises(self, registry):
        with pytest.raises(KeyError, match="No prompts found"):
            registry.get_prompt("nonexistent_agent")

    def test_missing_version_raises(self, registry):
        with pytest.raises(KeyError, match="Version"):
            registry.get_prompt("source_scout", version="v99")


class TestVersionListing:
    """Test version enumeration."""

    def test_list_versions(self, registry):
        versions = registry.list_versions("source_scout")
        assert "v1" in versions
        assert "v2" in versions

    def test_list_versions_missing_agent(self, registry):
        versions = registry.list_versions("nonexistent")
        assert versions == []


class TestChangelog:
    """Test changelog retrieval."""

    def test_v1_changelog(self, registry):
        changelog = registry.get_changelog("source_scout", "v1")
        assert len(changelog) > 0

    def test_v2_changelog(self, registry):
        changelog = registry.get_changelog("source_scout", "v2")
        assert "CRAAP" in changelog

    def test_missing_changelog(self, registry):
        changelog = registry.get_changelog("nonexistent", "v1")
        assert changelog == ""


class TestRegistryReload:
    """Test registry reload functionality."""

    def test_reload_preserves_data(self, registry):
        agents_before = registry.list_agents()
        registry.reload()
        agents_after = registry.list_agents()
        assert agents_before == agents_after


class TestPromptContent:
    """Test that prompt content is well-formed."""

    def test_all_prompts_have_system_prompt(self, registry):
        for agent in registry.list_agents():
            prompt = registry.get_prompt(agent)
            assert "system_prompt" in prompt, f"{agent} missing system_prompt"
            assert len(prompt["system_prompt"].strip()) > 0, f"{agent} has empty system_prompt"

    def test_report_writer_mentions_citations(self, registry):
        prompt = registry.get_prompt("report_writer")
        assert "cit" in prompt["system_prompt"].lower(), (
            "Report writer prompt should mention citations"
        )

    def test_fact_checker_mentions_credibility(self, registry):
        prompt = registry.get_prompt("fact_checker")
        assert "credibility" in prompt["system_prompt"].lower(), (
            "Fact checker prompt should mention credibility"
        )
