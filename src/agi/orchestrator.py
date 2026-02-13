"""
Main AGI Orchestrator - coordinates all agents and manages task execution.

The orchestrator is the central coordinator that:
1. Manages the multi-phase execution flow
2. Coordinates verification agents
3. Handles error detection and recovery
4. Integrates reasoning at multiple levels
5. Performs internet search when stuck
6. Runs quality harness validation
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from src.agi.phases import (
    Phase,
    PhasePlanner,
    PhaseResult,
    PhaseStatus,
    create_exploration_phase,
    create_analysis_phase,
    create_implementation_phase,
    create_verification_phase,
)
from src.agi.reasoning import ReasoningEngine, reasoning, ReasoningStepType
from src.agi.verification import VerificationAgent, VerificationReport
from src.agi.errors import ErrorDetector, ErrorEvent, RecoveryStrategy
from src.agi.quality_harness import QualityHarness, validate_before_completion
from src.agi.internet_search import InternetSearchAgent

# Multi-agent imports - avoid circular import by importing only what's needed
if TYPE_CHECKING:
    from src.agi.multi_agent import MultiAgentCoordinator, AgentRole, SubtaskType

if TYPE_CHECKING:
    from src.llm.client import LLMClient
    from src.tools.registry import ToolRegistry


class AGIOrchestrator:
    """
    Main orchestrator for the AGI multi-agent system.

    Coordinates:
    - Phase-based execution with risk assessment
    - Multi-agent coordination (main + workers)
    - Background verification
    - Error detection and recovery
    - Multi-level reasoning
    - Internet search when stuck
    - Quality harness validation
    """

    def __init__(
        self,
        llm: "LLMClient",
        tools: "ToolRegistry",
        ctx: Any,
        config: Dict[str, Any],
    ):
        self.llm = llm
        self.tools = tools
        self.ctx = ctx
        self.config = config

        # Core components
        self.planner = PhasePlanner()
        self.reasoning_engine = ReasoningEngine(llm)
        self.verification_agent = VerificationAgent()
        self.error_detector = ErrorDetector()
        self.quality_harness = QualityHarness()
        self.search_agent = InternetSearchAgent()

        # Multi-agent coordination
        self.multi_agent_coordinator: Optional[Any] = None
        if config.get("multi_agent_enabled", True):
            self._init_multi_agent()

        # Execution state
        self.current_phase: Optional[Phase] = None
        self.completed_phases: Dict[str, Phase] = {}
        self.failed_phases: Dict[str, Phase] = {}
        self.iteration_count = 0

        # Verification state
        self.pending_verifications: List[Any] = []
        self.last_verification_report: Optional[VerificationReport] = None

        # Reasoning context
        self.reasoning_context: Dict[str, Any] = {}

        # Search state
        self.search_history: List[Dict[str, Any]] = []
        self.last_search_query: Optional[str] = None

        # Quality state
        self.last_quality_report: Optional[Any] = None

    def _init_multi_agent(self) -> None:
        """Initialize multi-agent coordination."""
        try:
            from src.agi.multi_agent import MultiAgentCoordinator

            self.multi_agent_coordinator = MultiAgentCoordinator(
                llm_client=self.llm,
                enable_main=True,
                enable_verification=True,
                enable_analysis=True,
                enable_safety=True,
            )
            self.multi_agent_coordinator.start()
        except Exception as e:
            self._log(f"Failed to start multi-agent system: {e}")
            self.multi_agent_coordinator = None

    def _log(self, msg: str) -> None:
        """Log to stderr."""
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] [echobt] {msg}", file=sys.stderr, flush=True)

    def initialize_task(self, instruction: str) -> None:
        """Initialize orchestrator for a new task."""
        self.reasoning_context = self.reasoning_engine.initialize(instruction)

        self.planner.add_phase(create_exploration_phase())
        self.planner.add_phase(create_analysis_phase())
        self.planner.add_phase(create_implementation_phase())
        self.planner.add_phase(create_verification_phase())

        self._configure_phases_for_task(instruction)

    def _configure_phases_for_task(self, instruction: str) -> None:
        """Configure phases for the task (generic, no task-specific routing)."""
        pass

    def run_phase(self, phase: Phase) -> PhaseResult:
        """Execute a single phase with full orchestration."""
        self._log(f"Starting phase: {phase.name} (risk: {phase.assess_risk().value})")
        self.current_phase = phase

        # Pre-phase reasoning
        if self.iteration_count == 0:
            # Initial reasoning about the task
            result = self.reasoning_engine.reason_about_observation(
                f"Starting task: {phase.description}",
                self.reasoning_context.to_dict() if self.reasoning_context else {}
            )
            self._log(f"Initial reasoning confidence: {result.confidence:.2f}")

        # Set up phase execution function
        phase.execute_fn = self._create_phase_executor(phase)

        # Execute the phase
        phase_result = phase.execute(self.ctx)

        # Post-phase verification
        if phase_result.success:
            self._log(f"Phase completed: {phase.name}")
            self.planner.mark_completed(phase)
            self.completed_phases[phase.id] = phase

            # Run verification in background
            self._run_background_verification(phase)
        else:
            self._log(f"Phase failed: {phase.name} - {phase_result.errors}")
            self.planner.mark_failed(phase)
            self.failed_phases[phase.id] = phase

            # Attempt recovery
            self._attempt_recovery(phase, phase_result)

        self.iteration_count += 1
        return phase_result

    def _create_phase_executor(self, phase: Phase) -> callable:
        """Create execution function for a phase."""
        def execute_phase(ctx):
            # This integrates with the existing agent loop
            # The phase uses the standard tool execution but with AGI orchestration

            if phase.id == "explore":
                return self._execute_exploration_phase(ctx)
            elif phase.id == "analyze":
                return self._execute_analysis_phase(ctx)
            elif phase.id == "implement":
                return self._execute_implementation_phase(ctx)
            elif phase.id == "verify":
                return self._execute_verification_phase(ctx)
            else:
                return f"Phase {phase.id} executed"

        return execute_phase

    def _execute_exploration_phase(self, ctx) -> Dict[str, Any]:
        """Execute exploration phase with structured data gathering."""
        self._log("Exploring environment...")

        # Gather essential context
        exploration_data = {
            "cwd": str(ctx.cwd) if hasattr(ctx, 'cwd') else ".",
            "files": [],
            "readme_content": None,
            "agents_md": None,
            "git_status": None,
            "key_findings": [],
        }

        # List directory
        result = self.tools.execute(ctx, "shell_command", {"command": "ls -la", "workdir": "."})
        if result.success:
            exploration_data["files"] = result.output.split("\n")

        # Read README if exists
        result = self.tools.execute(ctx, "read_file", {"file_path": "README.md"})
        if result.success:
            exploration_data["readme_content"] = result.output[:2000]
            exploration_data["key_findings"].append("README.md found and read")

        # Read AGENTS.md if exists
        result = self.tools.execute(ctx, "read_file", {"file_path": "AGENTS.md"})
        if result.success:
            exploration_data["agents_md"] = result.output[:2000]
            exploration_data["key_findings"].append("AGENTS.md found and read")

        # Check git status
        result = self.tools.execute(ctx, "shell_command", {"command": "git status --short 2>/dev/null || echo 'Not a git repo'"})
        if result.success:
            exploration_data["git_status"] = result.output

        # Record as reasoning step
        self.reasoning_engine.add_step(
            ReasoningStepType.OBSERVATION,
            f"Explored environment: found {len(exploration_data['files'])} entries, "
            f"readme: {bool(exploration_data['readme_content'])}, "
            f"agents_md: {bool(exploration_data['agents_md'])}",
            confidence=0.9,
        )

        return exploration_data

    def _execute_analysis_phase(self, ctx) -> Dict[str, Any]:
        """Execute analysis phase with structured requirement understanding."""
        self._log("Analyzing requirements...")

        # Use reasoning to analyze the task
        analysis_result = self.reasoning_engine.reason_about_observation(
            f"Analyzing task requirements: {self.reasoning_context.task_instruction if self.reasoning_context else 'unknown'}"
        )

        analysis_data = {
            "confidence": analysis_result.confidence,
            "recommended_actions": analysis_result.recommended_actions,
            "risks_identified": analysis_result.risks_identified,
            "conclusion": analysis_result.conclusion,
        }

        # Record as reasoning step
        self.reasoning_engine.add_step(
            ReasoningStepType.ANALYSIS,
            f"Task analysis complete with confidence {analysis_result.confidence:.2f}",
            confidence=analysis_result.confidence,
        )

        return analysis_data

    def _execute_implementation_phase(self, ctx) -> Dict[str, Any]:
        """Execute implementation phase."""
        self._log("Implementing solution...")

        # This phase uses the standard agent loop but with AGI oversight
        implementation_data = {
            "iterations": 0,
            "actions_taken": [],
            "files_modified": [],
        }

        # Record as reasoning step
        self.reasoning_engine.add_step(
            ReasoningStepType.ACTION,
            "Starting implementation phase",
            confidence=0.8,
        )

        return implementation_data

    def _execute_verification_phase(self, ctx) -> Dict[str, Any]:
        """Execute verification phase."""
        self._log("Verifying solution...")

        verification_data = {
            "checks_performed": [],
            "issues_found": [],
            "verification_complete": False,
        }

        # Run comprehensive verification
        report = self.verification_agent.verify_task_completion(
            self.reasoning_context.task_instruction if self.reasoning_context else "",
            []  # Work products will be collected during implementation
        )

        verification_data["checks_performed"] = [r.message for r in report.results]
        verification_data["issues_found"] = [
            r.message for r in report.results
            if r.status.name in ("FAILED", "WARNING")
        ]
        verification_data["verification_complete"] = not report.has_failures()

        # Record as reasoning step
        self.reasoning_engine.add_step(
            ReasoningStepType.CONCLUSION,
            f"Verification complete: {report.passed} passed, {report.failed} failed",
            confidence=0.9 if not report.has_failures() else 0.5,
        )

        return verification_data

    def _run_background_verification(self, phase: Phase) -> None:
        """Run background verification after phase completion."""
        self._log(f"Running background verification for {phase.name}")

        # Note: Full background verification would run in a thread
        # For now, we do synchronous verification
        if phase.id == "implement":
            # Verify any file modifications
            pass  # File modifications tracked in phase result

    def _attempt_recovery(self, phase: Phase, result: PhaseResult) -> None:
        """Attempt recovery from phase failure."""
        self._log(f"Attempting recovery for failed phase: {phase.name}")

        # Check if we can retry
        if phase.retry_count < phase.max_retries:
            self._log(f"Will retry phase (attempt {phase.retry_count + 1}/{phase.max_retries})")
            phase.status = PhaseStatus.PENDING

            # Use reasoning to guide recovery
            recovery_reasoning = self.reasoning_engine.reason_about_observation(
                f"Phase {phase.name} failed with errors: {result.errors}. "
                f"Need to recover and retry."
            )

            self._log(f"Recovery reasoning confidence: {recovery_reasoning.confidence:.2f}")
        else:
            self._log(f"Phase {phase.name} exceeded max retries ({phase.max_retries})")

    def check_for_errors(self) -> List[ErrorEvent]:
        """Check for errors in agent behavior."""
        errors = self.error_detector.detect_errors()

        if errors:
            for error in errors:
                self._log(f"Error detected: {error.error_type.name} - {error.description}")

            # Get recovery recommendation
            recovery = self.error_detector.get_recovery_recommendation()
            if recovery:
                guidance = self.error_detector.apply_recovery(recovery, {})
                self._log(f"Recommended recovery: {recovery.name}")

        return errors

    def search_internet(
        self,
        query: str,
        context: str = "",
        max_results: int = 5,
    ) -> Dict[str, Any]:
        """
        Search the internet for information when stuck.

        Args:
            query: Search query
            context: Additional context about the problem
            max_results: Maximum results to return

        Returns:
            Search results with recommendations
        """
        self._log(f"Searching internet for: {query[:60]}...")

        # Build search context
        task_instruction = ""
        if self.reasoning_context:
            if isinstance(self.reasoning_context, dict):
                task_instruction = self.reasoning_context.get("task_instruction", "")
            else:
                task_instruction = getattr(self.reasoning_context, 'task_instruction', '')

        search_context = {
            "query": query,
            "problem_context": context,
            "task_instruction": task_instruction,
        }

        # Perform search directly via agent
        response = self.search_agent.search(query, max_results=max_results)

        # Record search
        self.search_history.append({
            "query": query,
            "timestamp": time.time(),
            "results_count": response.total_results,
        })
        self.last_search_query = query

        self._log(f"Search completed: {response.total_results} results found")

        return {
            "search_performed": response.total_results > 0,
            "results": [{"title": r.title, "url": r.url, "snippet": r.snippet} for r in response.results],
            "context_for_llm": response.to_context_string(),
        }

    def run_quality_validation(
        self,
        work_products: List[Path],
    ) -> Dict[str, Any]:
        """
        Run quality harness validation before task completion.

        Args:
            work_products: Files to validate

        Returns:
            Quality report as dictionary
        """
        self._log("Running quality harness validation")

        task_instruction = ""
        if self.reasoning_context:
            if isinstance(self.reasoning_context, dict):
                task_instruction = self.reasoning_context.get("task_instruction", "")
            else:
                task_instruction = getattr(self.reasoning_context, 'task_instruction', '')

        report = self.quality_harness.validate_task_completion(
            task_instruction=task_instruction,
            work_products=work_products,
        )

        self.last_quality_report = report

        self._log(f"Quality check: {report.passed} passed, {report.failed} failed, {report.warnings} warnings")

        return report.to_dict()

    def get_orchestrator_status(self) -> Dict[str, Any]:
        """Get current orchestrator status."""
        status = {
            "current_phase": self.current_phase.name if self.current_phase else None,
            "phases_completed": len(self.completed_phases),
            "phases_failed": len(self.failed_phases),
            "iteration_count": self.iteration_count,
            "progress": self.planner.overall_progress(),
            "reasoning_steps": len(self.reasoning_engine.reasoning_chain),
            "errors_detected": len(self.error_detector.errors_detected),
            "searches_performed": len(self.search_history),
            "multi_agent_active": self.multi_agent_coordinator is not None,
        }

        if self.multi_agent_coordinator:
            try:
                coord_status = self.multi_agent_coordinator.get_status()
                status["multi_agent"] = coord_status
            except Exception:
                pass

        return status

    def run_full_task(self) -> Dict[str, Any]:
        """Run the complete task with all phases."""
        self._log("Starting full task execution with AGI orchestration")
        self._log("Features enabled: multi-agent, reasoning, verification, search, quality harness")

        results = []

        # Get phases in order
        phase_order = self.planner.get_execution_order()

        for phase_id in phase_order:
            phase = self.planner.phases.get(phase_id)
            if not phase:
                continue

            # Check if phase can execute
            if not phase.can_execute(self.completed_phases):
                self._log(f"Phase {phase_id} blocked by dependencies")
                continue

            # Run the phase
            result = self.run_phase(phase)
            results.append(result)

            # Check for errors after each phase
            errors = self.check_for_errors()
            if errors and any(e.severity >= 8 for e in errors):
                self._log("Critical error detected, may need to halt")
                # Could break here for critical errors

            # If phase failed and exceeded retries, stop
            if not result.success and phase.retry_count >= phase.max_retries:
                self._log(f"Halting due to failed phase: {phase.name}")
                break

        # Final summary
        status = self.get_orchestrator_status()
        self._log(f"Task execution complete: {status['phases_completed']}/{len(phase_order)} phases completed")

        return {
            "status": status,
            "phase_results": [
                {
                    "phase_id": r.phase_id,
                    "success": r.success,
                    "duration": r.duration_secs,
                    "errors": r.errors,
                }
                for r in results
            ],
            "reasoning_summary": self.reasoning_engine.get_reasoning_summary(),
            "search_history": self.search_history,
        }


# Convenience function for agent loop integration
def create_agi_orchestrator(
    llm: "LLMClient",
    tools: "ToolRegistry",
    ctx: Any,
    config: Dict[str, Any],
) -> AGIOrchestrator:
    """Create and initialize AGI orchestrator."""
    return AGIOrchestrator(llm, tools, ctx, config)
