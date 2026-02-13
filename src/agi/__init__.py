"""
AGI Multi-Agent System for SuperAgent.

This module provides a multi-level reasoning system with:
1. Main reasoning agent (Kimi K2.5) with multi-step planning
2. Background verification agents (Qwen for fast validation)
3. Error detection and recovery agents
4. Risk assessment at each phase
5. Self-improvement through reasoning function calls
6. Multi-agent coordination system with specialized workers
7. Internet search when stuck
8. Quality harness validation
9. Hashline-based file editing
"""

from .orchestrator import AGIOrchestrator, create_agi_orchestrator
from .phases import Phase, PhaseResult
from .reasoning import ReasoningEngine, ReasoningContext
from .verification import VerificationAgent
from .errors import ErrorDetector, RecoveryStrategy
from .quality_harness import QualityHarness, validate_before_completion
from .internet_search import InternetSearchAgent
from .multi_agent import (
    MultiAgentCoordinator,
    MultiAgentAGISystem,
    AgentRole,
    AgentStatus,
    AgentMessage,
    Subtask,
    SubtaskType,
    MessagePriority,
    SharedContext,
    MainAgentWorker,
    VerificationAgentWorker,
    AnalysisAgentWorker,
    SafetyAgentWorker,
    create_multi_agent_system,
)

__all__ = [
    # Core orchestration
    "AGIOrchestrator",
    "create_agi_orchestrator",
    "Phase",
    "PhaseResult",
    "ReasoningEngine",
    "ReasoningContext",
    "VerificationAgent",
    "ErrorDetector",
    "RecoveryStrategy",
    # Quality and search
    "QualityHarness",
    "validate_before_completion",
    "InternetSearchAgent",

    # Multi-agent components
    "MultiAgentCoordinator",
    "MultiAgentAGISystem",
    "AgentRole",
    "AgentStatus",
    "AgentMessage",
    "Subtask",
    "SubtaskType",
    "MessagePriority",
    "SharedContext",
    "MainAgentWorker",
    "VerificationAgentWorker",
    "AnalysisAgentWorker",
    "SafetyAgentWorker",
    "create_multi_agent_system",
]
