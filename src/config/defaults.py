"""
Default configuration for the agent.
"""

from __future__ import annotations

import os
from typing import Any, Dict

CONFIG: Dict[str, Any] = {
    # ==========================================================================
    # Model Settings
    # ==========================================================================
    # Model to use via Chutes API
    "model": os.environ.get("LLM_MODEL", "anthropic/claude-opus-4.6"),
    # Provider
    "provider": "openrouter",
    # Reasoning effort: none, minimal, low, medium, high, xhigh
    "reasoning_effort": "none",
    # Token limits
    "max_tokens": 32768,
    # Temperature (0 = deterministic)
    "temperature": 0.0,
    # ==========================================================================
    # Agent Execution Settings
    # ==========================================================================
    # Maximum iterations before stopping
    "max_iterations": 200,
    # Maximum tokens for tool output truncation (middle-out strategy)
    "max_output_tokens": 2500,  # ~10KB
    # Timeout for shell commands (seconds)
    "shell_timeout": 60,
    # ==========================================================================
    # Context Management
    # ==========================================================================
    # Model context window
    "model_context_limit": 200_000,
    # Reserved tokens for output
    "output_token_max": 32_000,
    # Trigger compaction at this % of usable context (85%)
    "auto_compact_threshold": 0.85,
    # Tool output pruning constants
    "prune_protect": 40_000,  # Protect this many tokens of recent tool output
    "prune_minimum": 20_000,  # Only prune if we can recover at least this many
    # ==========================================================================
    # Prompt Caching
    # ==========================================================================
    # Enable prompt caching
    "cache_enabled": True,
    # Note: Caching behavior depends on the model/provider
    # System prompt should be large enough to meet provider thresholds
    # ==========================================================================
    # AGI Orchestration Settings
    # ==========================================================================
    # Enable AGI multi-agent system with reasoning and verification
    "agi_enabled": True,
    # Enable multi-agent coordination (main + worker agents)
    "multi_agent_enabled": True,
    # Enable hashline-based file editing
    "hashline_enabled": True,
    # Enable error detection and recovery
    "error_detection_enabled": True,
    # Enable background verification
    "verification_enabled": True,
    # Enable quality harness for pre-completion validation
    "quality_harness_enabled": True,
    # Enable internet search when stuck (uses Firecrawl API)
    "internet_search_enabled": True,
    # Firecrawl API key env var
    "firecrawl_api_key_env": "FIRECRAWL_API_KEY",
    # AGI analysis interval (every N iterations)
    "agi_analysis_interval": 10,
    # Enable pre-execution agents (risk evaluator + plan executor before main loop)
    "pre_execution_agents_enabled": True,
    # ==========================================================================
    # Execution Flags
    # ==========================================================================
    "bypass_approvals": True,
    "bypass_sandbox": True,
    "skip_git_check": True,
    "unified_exec": True,
    "json_output": True,
    # ==========================================================================
    # Double Confirmation for Task Completion
    # ==========================================================================
    # Require double confirmation before marking task complete
    # Disabled for fully autonomous operation in evaluation mode
    "require_completion_confirmation": False,
}


def get_config() -> Dict[str, Any]:
    """Get the configuration dictionary."""
    return CONFIG.copy()


def get(key: str, default: Any = None) -> Any:
    """Get a configuration value."""
    return CONFIG.get(key, default)
