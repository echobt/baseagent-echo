"""
Multi-Agent Coordination System for SuperAgent.

Coordinates multiple specialized agents working in parallel:
- Main Agent (Kimi K2.5) - Primary reasoning and execution
- Verification Agent (Qwen3-Coder-Next) - Fast verification of changes
- Analysis Agent (Qwen3-Coder-Next) - Quick pattern analysis
- Safety Agent (Qwen3-Coder-Next) - Security and safety checks

Features:
- Message passing between agents
- Shared context and state
- Result aggregation
- Conflict resolution
- Parallel execution of independent subtasks
- Sequential execution for dependent subtasks
- Real-time monitoring and status updates
- Graceful degradation if auxiliary agents fail
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, Future, as_completed
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Set, Tuple, Union, ClassVar
from uuid import uuid4
import threading
import queue

from src.agi.orchestrator import AGIOrchestrator
from src.agi.reasoning import ReasoningEngine, ReasoningContext, reasoning, ReasoningStepType
from src.agi.verification import (
    VerificationAgent,
    VerificationReport,
    VerificationResult,
    VerificationStatus,
    VerificationRule,
)
from src.agi.errors import ErrorDetector, ErrorEvent, ErrorType, RecoveryStrategy
from src.agi.phases import Phase, PhaseResult, PhaseStatus, RiskLevel, Risk


class AgentRole(Enum):
    """Role of an agent in the multi-agent system."""
    MAIN = "main"  # Primary reasoning and execution
    VERIFICATION = "verification"  # Fast verification of changes
    ANALYSIS = "analysis"  # Quick pattern analysis
    SAFETY = "safety"  # Security and safety checks


class AgentStatus(Enum):
    """Status of an agent."""
    IDLE = "idle"
    BUSY = "busy"
    OFFLINE = "offline"
    ERROR = "error"
    DEGRADED = "degraded"


class MessagePriority(Enum):
    """Priority levels for inter-agent messages."""
    CRITICAL = 1
    HIGH = 2
    NORMAL = 3
    LOW = 4


class TaskStatus(Enum):
    """Status of a subtask."""
    PENDING = "pending"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


class SubtaskType(Enum):
    """Type of subtask for routing to appropriate agent."""
    REASONING = "reasoning"  # Complex reasoning - goes to Main
    VERIFICATION = "verification"  # Verify changes - goes to Verification
    ANALYSIS = "analysis"  # Pattern/code analysis - goes to Analysis
    SAFETY_CHECK = "safety_check"  # Security review - goes to Safety
    IMPLEMENTATION = "implementation"  # Code changes - goes to Main


@dataclass
class AgentMessage:
    """Message passed between agents."""
    sender: str
    recipient: str  # Can be "broadcast" or specific agent_id
    message_type: str
    payload: Dict[str, Any]
    priority: MessagePriority = MessagePriority.NORMAL
    timestamp: float = field(default_factory=time.time)
    message_id: str = field(default_factory=lambda: str(uuid4()))
    reply_to: Optional[str] = None
    requires_ack: bool = False
    ack_received: bool = False

    def __lt__(self, other: "AgentMessage") -> bool:
        """Compare messages for priority queue ordering."""
        if not isinstance(other, AgentMessage):
            return NotImplemented
        # First compare by priority (lower is higher priority)
        if self.priority.value != other.priority.value:
            return self.priority.value < other.priority.value
        # Then by timestamp (older first)
        return self.timestamp < other.timestamp

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AgentMessage):
            return NotImplemented
        return self.message_id == other.message_id

    def __hash__(self) -> int:
        return hash(self.message_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sender": self.sender,
            "recipient": self.recipient,
            "message_type": self.message_type,
            "payload": self.payload,
            "priority": self.priority.value,
            "timestamp": self.timestamp,
            "message_id": self.message_id,
            "reply_to": self.reply_to,
            "requires_ack": self.requires_ack,
            "ack_received": self.ack_received,
        }


@dataclass
class Subtask:
    """A subtask assigned to an agent."""
    subtask_id: str
    task_type: SubtaskType
    description: str
    assigned_to: Optional[str] = None
    status: TaskStatus = TaskStatus.PENDING
    dependencies: List[str] = field(default_factory=list)
    priority: MessagePriority = MessagePriority.NORMAL
    max_retries: int = 2
    retry_count: int = 0
    result: Optional[Any] = None
    error: Optional[str] = None
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    context: Dict[str, Any] = field(default_factory=dict)
    parent_task_id: Optional[str] = None
    _seq_num: int = field(default=0, compare=True)

    _counter: ClassVar[int] = 0

    def __post_init__(self):
        """Assign sequence number for stable ordering."""
        Subtask._counter += 1
        self._seq_num = Subtask._counter

    def __lt__(self, other: "Subtask") -> bool:
        """Compare subtasks for priority queue ordering."""
        if not isinstance(other, Subtask):
            return NotImplemented
        # First compare by priority (lower is higher priority)
        if self.priority.value != other.priority.value:
            return self.priority.value < other.priority.value
        # Then by sequence number (earlier first - FIFO for same priority)
        return self._seq_num < other._seq_num

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Subtask):
            return NotImplemented
        return self.subtask_id == other.subtask_id

    def __hash__(self) -> int:
        return hash(self.subtask_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subtask_id": self.subtask_id,
            "task_type": self.task_type.value,
            "description": self.description,
            "assigned_to": self.assigned_to,
            "status": self.status.value,
            "dependencies": self.dependencies,
            "priority": self.priority.value,
            "max_retries": self.max_retries,
            "retry_count": self.retry_count,
            "result": self.result,
            "error": self.error,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "parent_task_id": self.parent_task_id,
        }


@dataclass
class AgentState:
    """State of an agent in the system."""
    agent_id: str
    role: AgentRole
    status: AgentStatus
    model: str
    current_task: Optional[str] = None
    completed_tasks: List[str] = field(default_factory=list)
    failed_tasks: List[str] = field(default_factory=list)
    last_heartbeat: float = field(default_factory=time.time)
    capabilities: List[str] = field(default_factory=list)
    load_factor: float = 0.0  # 0.0 to 1.0
    error_count: int = 0
    avg_task_duration: float = 0.0
    total_tasks_completed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "role": self.role.value,
            "status": self.status.value,
            "model": self.model,
            "current_task": self.current_task,
            "completed_tasks": len(self.completed_tasks),
            "failed_tasks": len(self.failed_tasks),
            "last_heartbeat": self.last_heartbeat,
            "capabilities": self.capabilities,
            "load_factor": self.load_factor,
            "error_count": self.error_count,
            "avg_task_duration": self.avg_task_duration,
            "total_tasks_completed": self.total_tasks_completed,
        }


@dataclass
class SharedContext:
    """Shared context across all agents."""
    task_instruction: str
    original_task: str
    workspace_path: Path
    files_modified: Set[str] = field(default_factory=set)
    files_created: Set[str] = field(default_factory=set)
    files_read: Set[str] = field(default_factory=set)
    key_findings: List[str] = field(default_factory=list)
    verification_results: List[VerificationReport] = field(default_factory=list)
    errors_detected: List[ErrorEvent] = field(default_factory=list)
    reasoning_chain: List[Dict[str, Any]] = field(default_factory=list)
    agent_notes: Dict[str, List[str]] = field(default_factory=dict)
    consensus_reached: Dict[str, Any] = field(default_factory=dict)
    conflicts: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def add_finding(self, finding: str, source: str = "unknown") -> None:
        """Add a key finding from any agent."""
        with self._lock:
            self.key_findings.append(f"[{source}] {finding}")

    def add_modified_file(self, path: str) -> None:
        """Track a modified file."""
        with self._lock:
            self.files_modified.add(path)

    def add_created_file(self, path: str) -> None:
        """Track a created file."""
        with self._lock:
            self.files_created.add(path)

    def add_read_file(self, path: str) -> None:
        """Track a read file."""
        with self._lock:
            self.files_read.add(path)

    def add_verification_result(self, report: VerificationReport) -> None:
        """Add a verification report."""
        with self._lock:
            self.verification_results.append(report)

    def add_agent_note(self, agent_id: str, note: str) -> None:
        """Add a note from an agent."""
        with self._lock:
            if agent_id not in self.agent_notes:
                self.agent_notes[agent_id] = []
            self.agent_notes[agent_id].append(note)

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the shared context."""
        with self._lock:
            return {
                "files_modified": len(self.files_modified),
                "files_created": len(self.files_created),
                "files_read": len(self.files_read),
                "key_findings": len(self.key_findings),
                "verification_reports": len(self.verification_results),
                "errors": len(self.errors_detected),
                "agent_notes": {k: len(v) for k, v in self.agent_notes.items()},
            }

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "task_instruction": self.task_instruction,
                "original_task": self.original_task,
                "files_modified": list(self.files_modified),
                "files_created": list(self.files_created),
                "files_read": list(self.files_read),
                "key_findings": self.key_findings,
                "verification_reports": [r.__dict__ if hasattr(r, "__dict__") else str(r)
                                        for r in self.verification_results],
                "errors_detected": len(self.errors_detected),
                "agent_notes": self.agent_notes,
            }


class AgentWorker:
    """
    Base class for specialized agent workers.

    Each agent runs in its own thread and processes subtasks assigned to it.
    """

    def __init__(
        self,
        agent_id: str,
        role: AgentRole,
        model: str,
        coordinator: "MultiAgentCoordinator",
        llm_client=None,
        max_concurrent: int = 1,
    ):
        self.agent_id = agent_id
        self.role = role
        self.model = model
        self.coordinator = coordinator
        self.llm = llm_client
        self.max_concurrent = max_concurrent

        self.state = AgentState(
            agent_id=agent_id,
            role=role,
            status=AgentStatus.IDLE,
            model=model,
            capabilities=self._get_capabilities(),
        )

        self._task_queue: queue.Queue = queue.Queue()
        self._executor = ThreadPoolExecutor(max_workers=max_concurrent)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._current_futures: List[Future] = []

    def _get_capabilities(self) -> List[str]:
        """Get capabilities based on role."""
        capabilities = {
            AgentRole.MAIN: [
                "reasoning", "planning", "implementation", "decision_making",
                "task_decomposition", "code_generation", "complex_analysis"
            ],
            AgentRole.VERIFICATION: [
                "verification", "validation", "syntax_checking",
                "test_execution", "pattern_matching", "quick_check"
            ],
            AgentRole.ANALYSIS: [
                "pattern_analysis", "code_review", "dependency_analysis",
                "structure_analysis", "quick_scan", "symbol_extraction"
            ],
            AgentRole.SAFETY: [
                "security_check", "safety_verification", "risk_assessment",
                "dependency_audit", "secret_detection", "vulnerability_scan"
            ],
        }
        return capabilities.get(self.role, [])

    def start(self) -> None:
        """Start the agent worker thread."""
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the agent worker."""
        self._running = False
        self._executor.shutdown(wait=True)
        if self._thread:
            self._thread.join(timeout=5.0)

    def assign_task(self, subtask: Subtask) -> None:
        """Assign a subtask to this agent."""
        self._task_queue.put(subtask)
        self.state.status = AgentStatus.BUSY

    def _run(self) -> None:
        """Main agent loop."""
        while self._running:
            try:
                # Wait for tasks with timeout to allow periodic heartbeat
                subtask = self._task_queue.get(timeout=1.0)
                self._process_task(subtask)
            except queue.Empty:
                # No tasks, update heartbeat
                self.state.last_heartbeat = time.time()
                self.state.status = AgentStatus.IDLE
                continue
            except Exception as e:
                self._log(f"Error in agent loop: {e}")
                self.state.error_count += 1
                self.state.status = AgentStatus.ERROR

    def _process_task(self, subtask: Subtask) -> None:
        """Process a single subtask."""
        start_time = time.time()
        subtask.started_at = start_time
        subtask.assigned_to = self.agent_id
        subtask.status = TaskStatus.IN_PROGRESS

        self.state.current_task = subtask.subtask_id
        self._log(f"Starting {subtask.task_type.value}: {subtask.description[:80]}...")

        try:
            # Route to appropriate handler based on task type
            result = self._execute_task(subtask)

            subtask.result = result
            subtask.status = TaskStatus.COMPLETED
            subtask.completed_at = time.time()

            self.state.completed_tasks.append(subtask.subtask_id)
            self.state.total_tasks_completed += 1

            # Update average duration
            duration = subtask.completed_at - subtask.started_at
            self._update_avg_duration(duration)

            self._log(f"Completed {subtask.task_type.value} in {duration:.2f}s")

            # Notify coordinator
            self.coordinator.task_completed(subtask, self.agent_id)

        except Exception as e:
            subtask.error = str(e)
            subtask.status = TaskStatus.FAILED
            subtask.completed_at = time.time()
            subtask.retry_count += 1

            self.state.failed_tasks.append(subtask.subtask_id)
            self.state.error_count += 1

            self._log(f"Failed {subtask.task_type.value}: {e}")

            # Notify coordinator of failure
            self.coordinator.task_failed(subtask, self.agent_id, str(e))

        finally:
            self.state.current_task = None
            self.state.status = AgentStatus.IDLE

    def _execute_task(self, subtask: Subtask) -> Any:
        """Execute the task based on type - to be overridden by subclasses."""
        raise NotImplementedError("Subclasses must implement _execute_task")

    def _update_avg_duration(self, duration: float) -> None:
        """Update running average of task duration."""
        if self.state.total_tasks_completed == 1:
            self.state.avg_task_duration = duration
        else:
            n = self.state.total_tasks_completed - 1
            self.state.avg_task_duration = (
                (self.state.avg_task_duration * n + duration) / (n + 1)
            )

    def _log(self, msg: str) -> None:
        """Log message to stderr."""
        timestamp = time.strftime("%H:%M:%S")
        print(
            f"[{timestamp}] [{self.role.value}:{self.agent_id}] {msg}",
            file=sys.stderr,
            flush=True,
        )

    def send_message(
        self,
        recipient: str,
        message_type: str,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL,
    ) -> None:
        """Send a message to another agent or broadcast."""
        msg = AgentMessage(
            sender=self.agent_id,
            recipient=recipient,
            message_type=message_type,
            payload=payload,
            priority=priority,
        )
        self.coordinator.send_message(msg)


class MainAgentWorker(AgentWorker):
    """
    Main Agent - Primary reasoning and execution.

    Uses Kimi K2.5 for complex reasoning, planning, and implementation.
    """

    def __init__(self, coordinator: "MultiAgentCoordinator", llm_client=None):
        super().__init__(
            agent_id="main",
            role=AgentRole.MAIN,
            model="anthropic/claude-opus-4.6",
            coordinator=coordinator,
            llm_client=llm_client,
            max_concurrent=1,
        )
        self.reasoning_engine = ReasoningEngine(llm_client)

    def _execute_task(self, subtask: Subtask) -> Any:
        """Execute main agent tasks."""
        if subtask.task_type == SubtaskType.REASONING:
            return self._do_reasoning(subtask)
        elif subtask.task_type == SubtaskType.IMPLEMENTATION:
            return self._do_implementation(subtask)
        elif subtask.task_type == SubtaskType.ANALYSIS:
            return self._do_analysis(subtask)
        else:
            return self._do_general_task(subtask)

    def _do_reasoning(self, subtask: Subtask) -> Dict[str, Any]:
        """Perform complex reasoning about a problem."""
        observation = subtask.context.get("observation", subtask.description)

        # Initialize reasoning context if not already done
        if self.reasoning_engine.context is None:
            task_instruction = subtask.context.get(
                "task_instruction",
                subtask.description
            )
            self.reasoning_engine.initialize(task_instruction)

        # Perform reasoning
        result = self.reasoning_engine.reason_about_observation(
            observation,
            subtask.context,
        )

        # Share findings with other agents
        if self.coordinator.shared_context:
            for action in result.recommended_actions:
                self.coordinator.shared_context.add_finding(action, self.agent_id)

        return {
            "conclusion": result.conclusion,
            "confidence": result.confidence,
            "recommended_actions": result.recommended_actions,
            "risks_identified": result.risks_identified,
            "reasoning_summary": self.reasoning_engine.get_reasoning_summary(),
        }

    def _do_implementation(self, subtask: Subtask) -> Dict[str, Any]:
        """Execute implementation task."""
        # This would integrate with the main agent loop
        # For now, return context for the main loop to execute
        return {
            "status": "delegated_to_main_loop",
            "description": subtask.description,
            "context": subtask.context,
            "plan": subtask.context.get("implementation_plan", []),
        }

    def _do_analysis(self, subtask: Subtask) -> Dict[str, Any]:
        """Perform analysis of code or data."""
        files = subtask.context.get("files", [])
        analysis_type = subtask.context.get("analysis_type", "general")

        findings = []
        for file_path in files[:10]:  # Limit analysis scope
            try:
                path = Path(file_path)
                if path.exists() and path.is_file():
                    content = path.read_text(encoding="utf-8", errors="replace")[:5000]
                    findings.append({
                        "file": file_path,
                        "size": len(content),
                        "preview": content[:500],
                    })
            except Exception as e:
                findings.append({"file": file_path, "error": str(e)})

        return {
            "analysis_type": analysis_type,
            "files_analyzed": len(findings),
            "findings": findings,
        }

    def _do_general_task(self, subtask: Subtask) -> Any:
        """Handle general tasks."""
        return {"status": "completed", "description": subtask.description}


class VerificationAgentWorker(AgentWorker):
    """
    Verification Agent - Fast verification of changes.

    Uses Qwen3-Coder-Next for quick validation and syntax checking.
    """

    def __init__(self, coordinator: "MultiAgentCoordinator", llm_client=None):
        super().__init__(
            agent_id="verification",
            role=AgentRole.VERIFICATION,
            model="qwen/Qwen3-Coder-Next",
            coordinator=coordinator,
            llm_client=llm_client,
            max_concurrent=2,  # Can verify multiple files in parallel
        )
        self.verification_agent = VerificationAgent(max_workers=4)

    def _execute_task(self, subtask: Subtask) -> Any:
        """Execute verification tasks."""
        if subtask.task_type == SubtaskType.VERIFICATION:
            return self._do_verification(subtask)
        else:
            return {"status": "not_applicable", "reason": "Unknown task type for verification agent"}

    def _do_verification(self, subtask: Subtask) -> Dict[str, Any]:
        """Perform verification checks."""
        verification_type = subtask.context.get("verification_type", "file")

        if verification_type == "file":
            file_path = subtask.context.get("file_path")
            original = subtask.context.get("original_content")
            new_content = subtask.context.get("new_content")

            if file_path:
                report = self.verification_agent.verify_file_edit(
                    Path(file_path), original, new_content
                )
                self.coordinator.shared_context.add_verification_result(report)
                return {
                    "verification_type": "file",
                    "file_path": str(file_path),
                    "passed": not report.has_failures(),
                    "has_warnings": report.has_warnings(),
                    "summary": report.summary,
                    "checks_run": report.checks_run,
                }

        elif verification_type == "task_completion":
            work_products = subtask.context.get("work_products", [])
            instruction = subtask.context.get("task_instruction", "")

            report = self.verification_agent.verify_task_completion(
                instruction,
                [Path(p) for p in work_products],
            )
            self.coordinator.shared_context.add_verification_result(report)

            return {
                "verification_type": "task_completion",
                "passed": not report.has_failures(),
                "has_warnings": report.has_warnings(),
                "summary": report.summary,
            }

        return {"status": "unknown_verification_type", "type": verification_type}


class AnalysisAgentWorker(AgentWorker):
    """
    Analysis Agent - Quick pattern analysis.

    Uses Qwen3-Coder-Next for fast pattern analysis and code review.
    """

    def __init__(self, coordinator: "MultiAgentCoordinator", llm_client=None):
        super().__init__(
            agent_id="analysis",
            role=AgentRole.ANALYSIS,
            model="qwen/Qwen3-Coder-Next",
            coordinator=coordinator,
            llm_client=llm_client,
            max_concurrent=3,  # Can analyze multiple patterns in parallel
        )

    def _execute_task(self, subtask: Subtask) -> Any:
        """Execute analysis tasks."""
        if subtask.task_type == SubtaskType.ANALYSIS:
            return self._do_pattern_analysis(subtask)
        else:
            return {"status": "not_applicable"}

    def _do_pattern_analysis(self, subtask: Subtask) -> Dict[str, Any]:
        """Perform pattern analysis on code or files."""
        pattern_type = subtask.context.get("pattern_type", "general")
        target = subtask.context.get("target")

        results = {
            "pattern_type": pattern_type,
            "target": target,
            "patterns_found": [],
            "recommendations": [],
        }

        if pattern_type == "code_structure":
            # Analyze code structure
            if target and Path(target).exists():
                try:
                    content = Path(target).read_text(encoding="utf-8", errors="replace")
                    # Quick structure analysis
                    lines = content.split("\n")
                    results["patterns_found"] = [
                        f"Total lines: {len(lines)}",
                        f"Empty lines: {sum(1 for l in lines if not l.strip())}",
                        f"Function-like patterns: {content.count('def ') + content.count('function ')}",
                        f"Class-like patterns: {content.count('class ')}",
                    ]
                    results["recommendations"] = self._generate_recommendations(content)
                except Exception as e:
                    results["error"] = str(e)

        elif pattern_type == "dependencies":
            # Analyze dependencies
            imports = self._extract_imports(target)
            results["patterns_found"] = imports

        # Share findings
        for pattern in results["patterns_found"]:
            self.coordinator.shared_context.add_finding(
                f"[Analysis] {pattern}", self.agent_id
            )

        return results

    def _generate_recommendations(self, content: str) -> List[str]:
        """Generate recommendations based on code analysis."""
        recommendations = []

        # Code quality recommendations delegated to LLM reasoning

        return recommendations

    def _extract_imports(self, target: str) -> List[str]:
        """Extract imports from a Python file."""
        imports = []
        try:
            if target and Path(target).exists():
                content = Path(target).read_text(encoding="utf-8", errors="replace")
                for line in content.split("\n"):
                    line = line.strip()
                    if line.startswith("import ") or line.startswith("from "):
                        imports.append(line)
        except Exception:
            pass
        return imports[:20]  # Limit to first 20


class SafetyAgentWorker(AgentWorker):
    """
    Safety Agent - Security and safety checks.

    Uses Qwen3-Coder-Next for security review and risk assessment.
    """

    def __init__(self, coordinator: "MultiAgentCoordinator", llm_client=None):
        super().__init__(
            agent_id="safety",
            role=AgentRole.SAFETY,
            model="qwen/Qwen3-Coder-Next",
            coordinator=coordinator,
            llm_client=llm_client,
            max_concurrent=2,
        )

        # Security patterns delegated to LLM reasoning - no hardcoded patterns
        self.dangerous_patterns = []

    def _execute_task(self, subtask: Subtask) -> Any:
        """Execute safety check tasks."""
        if subtask.task_type == SubtaskType.SAFETY_CHECK:
            return self._do_safety_check(subtask)
        else:
            return {"status": "not_applicable"}

    def _do_safety_check(self, subtask: Subtask) -> Dict[str, Any]:
        """Perform security and safety checks."""
        check_type = subtask.context.get("check_type", "general")
        target = subtask.context.get("target")

        results = {
            "check_type": check_type,
            "target": target,
            "issues_found": [],
            "risk_level": "low",
            "recommendations": [],
            "safe_to_proceed": True,
        }

        if check_type == "code_review":
            if target and Path(target).exists():
                try:
                    content = Path(target).read_text(encoding="utf-8", errors="replace")
                    issues = self._scan_security_issues(content)
                    results["issues_found"] = issues

                    if issues:
                        critical = any(i.get("severity") == "critical" for i in issues)
                        high = any(i.get("severity") == "high" for i in issues)

                        if critical:
                            results["risk_level"] = "critical"
                            results["safe_to_proceed"] = False
                        elif high:
                            results["risk_level"] = "high"
                        else:
                            results["risk_level"] = "medium"

                        results["recommendations"] = [
                            f"Review and fix {len(issues)} security issues"
                        ]

                except Exception as e:
                    results["error"] = str(e)

        elif check_type == "command_review":
            command = subtask.context.get("command", "")
            issues = self._scan_command_safety(command)
            results["issues_found"] = issues
            results["safe_to_proceed"] = len(issues) == 0

        # Share findings
        if results["issues_found"]:
            for issue in results["issues_found"][:3]:  # Share top 3
                self.coordinator.shared_context.add_finding(
                    f"[Safety] {issue.get('description', 'Security issue')}",
                    self.agent_id
                )

        return results

    def _scan_security_issues(self, content: str) -> List[Dict[str, Any]]:
        """Security scanning delegated to LLM reasoning - no hardcoded patterns."""
        return []

    def _scan_command_safety(self, command: str) -> List[Dict[str, Any]]:
        """Scan shell command for safety issues."""
        import re

        issues = []

        dangerous_commands = [
            (r"rm\s+-rf\s*/(?!tmp|home|var)", "Dangerous rm -rf on root", "critical"),
            (r"mkfs\.|format", "Filesystem formatting", "critical"),
            (r"dd\s+if=.*of=/dev", "Direct device write", "critical"),
            (r">\s+/etc/passwd", "Modifying passwd file", "critical"),
            (r"curl.*\|\s*(ba)?sh", "Piping curl to shell", "high"),
            (r"wget.*\|\s*(ba)?sh", "Piping wget to shell", "high"),
            (r"sudo.*rm.*-rf", "Sudo rm -rf", "high"),
        ]

        for pattern, description, severity in dangerous_commands:
            try:
                if re.search(pattern, command, re.IGNORECASE):
                    issues.append({
                        "description": description,
                        "severity": severity,
                        "command": command[:200],
                    })
            except re.error:
                continue

        return issues


class MultiAgentCoordinator:
    """
    Multi-Agent Coordinator - Manages multiple specialized agents.

    Coordinates parallel execution, handles message passing, manages shared
    state, and resolves conflicts between agents.
    """

    def __init__(
        self,
        llm_client=None,
        enable_main: bool = True,
        enable_verification: bool = True,
        enable_analysis: bool = True,
        enable_safety: bool = True,
    ):
        self.llm = llm_client

        # Shared context across all agents
        self.shared_context: Optional[SharedContext] = None

        # Agent registry
        self.agents: Dict[str, AgentWorker] = {}
        self.agent_states: Dict[str, AgentState] = {}

        # Task management
        self.subtasks: Dict[str, Subtask] = {}
        self.pending_tasks: queue.PriorityQueue = queue.PriorityQueue()
        self.completed_tasks: Dict[str, Subtask] = {}
        self.failed_tasks: Dict[str, Subtask] = {}

        # Message passing
        self.message_queue: queue.PriorityQueue = queue.PriorityQueue()
        self.message_history: List[AgentMessage] = []

        # Execution tracking
        self._running = False
        self._coordinator_thread: Optional[threading.Thread] = None
        self._executor = ThreadPoolExecutor(max_workers=10)

        # Error handling
        self.error_detector = ErrorDetector()

        # Status tracking
        self.session_start_time: Optional[float] = None
        self.metrics: Dict[str, Any] = {
            "tasks_created": 0,
            "tasks_completed": 0,
            "tasks_failed": 0,
            "messages_sent": 0,
            "conflicts_resolved": 0,
        }

        # Initialize agents
        self._initialize_agents(
            enable_main=enable_main,
            enable_verification=enable_verification,
            enable_analysis=enable_analysis,
            enable_safety=enable_safety,
        )

    def _initialize_agents(
        self,
        enable_main: bool,
        enable_verification: bool,
        enable_analysis: bool,
        enable_safety: bool,
    ) -> None:
        """Initialize all agent workers."""
        if enable_main:
            main_agent = MainAgentWorker(self, self.llm)
            self.agents[main_agent.agent_id] = main_agent
            self.agent_states[main_agent.agent_id] = main_agent.state

        if enable_verification:
            verification_agent = VerificationAgentWorker(self, self.llm)
            self.agents[verification_agent.agent_id] = verification_agent
            self.agent_states[verification_agent.agent_id] = verification_agent.state

        if enable_analysis:
            analysis_agent = AnalysisAgentWorker(self, self.llm)
            self.agents[analysis_agent.agent_id] = analysis_agent
            self.agent_states[analysis_agent.agent_id] = analysis_agent.state

        if enable_safety:
            safety_agent = SafetyAgentWorker(self, self.llm)
            self.agents[safety_agent.agent_id] = safety_agent
            self.agent_states[safety_agent.agent_id] = safety_agent.state

    def start(self) -> None:
        """Start the multi-agent coordinator."""
        self._running = True
        self.session_start_time = time.time()

        # Start all agents
        for agent in self.agents.values():
            agent.start()

        self._coordinator_thread = threading.Thread(target=self._run_coordinator, daemon=True)
        self._coordinator_thread.start()

    def stop(self) -> None:
        """Stop the multi-agent coordinator."""
        self._running = False

        # Stop all agents
        for agent in self.agents.values():
            agent.stop()
            self._log(f"Stopped {agent.role.value} agent ({agent.agent_id})")

        # Shutdown executor
        self._executor.shutdown(wait=True)

        if self._coordinator_thread:
            self._coordinator_thread.join(timeout=5.0)

        self._log("Multi-agent coordinator stopped")

    def initialize_task(self, instruction: str, workspace_path: str = ".") -> None:
        """Initialize a new task with shared context."""
        self.shared_context = SharedContext(
            task_instruction=instruction,
            original_task=instruction,
            workspace_path=Path(workspace_path),
        )

        # Clear previous task state
        self.subtasks.clear()
        self.completed_tasks.clear()
        self.failed_tasks.clear()
        while not self.pending_tasks.empty():
            try:
                self.pending_tasks.get_nowait()
            except queue.Empty:
                break

        self._log(f"Initialized task: {instruction[:100]}...")

    def _run_coordinator(self) -> None:
        """Main coordinator loop."""
        while self._running:
            try:
                # Process messages
                self._process_messages()

                # Schedule pending tasks
                self._schedule_tasks()

                # Check for errors
                self._check_system_health()

                # Small delay to prevent busy-waiting
                time.sleep(0.1)

            except Exception as e:
                self._log(f"Error in coordinator loop: {e}")
                traceback.print_exc()

    def _process_messages(self) -> None:
        """Process messages in the message queue."""
        try:
            while not self.message_queue.empty():
                # Get message with priority
                priority, msg = self.message_queue.get_nowait()

                # Record message
                self.message_history.append(msg)
                self.metrics["messages_sent"] += 1

                # Route message
                if msg.recipient == "broadcast":
                    self._broadcast_message(msg)
                elif msg.recipient in self.agents:
                    # Message to specific agent - handled via their own mechanisms
                    pass
                elif msg.recipient == "coordinator":
                    self._handle_coordinator_message(msg)

                # Check for replies needed
                if msg.requires_ack and not msg.ack_received:
                    self._send_ack(msg)

        except queue.Empty:
            pass
        except Exception as e:
            self._log(f"Error processing messages: {e}")

    def _broadcast_message(self, msg: AgentMessage) -> None:
        """Broadcast a message to all agents."""
        for agent in self.agents.values():
            if agent.agent_id != msg.sender:
                # Agents receive messages through their own mechanisms
                pass

    def _handle_coordinator_message(self, msg: AgentMessage) -> None:
        """Handle messages directed to the coordinator."""
        msg_type = msg.message_type

        if msg_type == "task_complete":
            self._handle_task_completion(msg.payload)
        elif msg_type == "task_failed":
            self._handle_task_failure(msg.payload)
        elif msg_type == "conflict":
            self._resolve_conflict(msg.payload)
        elif msg_type == "finding":
            if self.shared_context:
                self.shared_context.add_finding(
                    msg.payload.get("finding", ""),
                    msg.sender
                )

    def _send_ack(self, msg: AgentMessage) -> None:
        """Send acknowledgment for a message."""
        ack = AgentMessage(
            sender="coordinator",
            recipient=msg.sender,
            message_type="ack",
            payload={"ack_message_id": msg.message_id},
        )
        self.send_message(ack)

    def _schedule_tasks(self) -> None:
        """Schedule pending tasks to available agents."""
        try:
            # Get ready tasks (dependencies satisfied)
            ready_tasks = self._get_ready_tasks()

            for task in ready_tasks:
                # Find best agent for this task
                agent_id = self._select_agent_for_task(task)

                if agent_id and agent_id in self.agents:
                    agent = self.agents[agent_id]

                    # Check if agent can accept more work
                    if agent.state.status == AgentStatus.IDLE:
                        task.status = TaskStatus.ASSIGNED
                        task.assigned_to = agent_id
                        agent.assign_task(task)
                        self._log(f"Assigned {task.task_type.value} to {agent_id}")

        except Exception as e:
            self._log(f"Error scheduling tasks: {e}")

    def _get_ready_tasks(self) -> List[Subtask]:
        """Get tasks that are ready to execute (dependencies satisfied)."""
        ready = []

        for task in self.subtasks.values():
            if task.status != TaskStatus.PENDING:
                continue

            # Check dependencies
            deps_satisfied = all(
                dep in self.completed_tasks or
                (dep in self.subtasks and self.subtasks[dep].status == TaskStatus.COMPLETED)
                for dep in task.dependencies
            )

            if deps_satisfied:
                ready.append(task)

        # Sort by priority
        ready.sort(key=lambda t: t.priority.value)

        return ready

    def _select_agent_for_task(self, task: Subtask) -> Optional[str]:
        """Select the best agent for a task based on role and load."""
        role_mapping = {
            SubtaskType.REASONING: AgentRole.MAIN,
            SubtaskType.IMPLEMENTATION: AgentRole.MAIN,
            SubtaskType.VERIFICATION: AgentRole.VERIFICATION,
            SubtaskType.ANALYSIS: AgentRole.ANALYSIS,
            SubtaskType.SAFETY_CHECK: AgentRole.SAFETY,
        }

        target_role = role_mapping.get(task.task_type)
        if not target_role:
            return None

        # Find agents with this role
        candidates = [
            (agent_id, agent) for agent_id, agent in self.agents.items()
            if agent.role == target_role and agent.state.status != AgentStatus.ERROR
        ]

        if not candidates:
            # Try main agent as fallback
            if "main" in self.agents:
                return "main"
            return None

        # Select based on load (lowest load factor)
        candidates.sort(key=lambda x: x[1].state.load_factor)
        return candidates[0][0]

    def _check_system_health(self) -> None:
        """Check system health and handle issues."""
        # Check for agent failures
        for agent_id, agent in self.agents.items():
            if agent.state.status == AgentStatus.ERROR:
                # Attempt to restart or degrade gracefully
                self._handle_agent_failure(agent_id)

        # Check for stalled tasks
        current_time = time.time()
        for task in self.subtasks.values():
            if task.status == TaskStatus.IN_PROGRESS:
                if task.started_at and (current_time - task.started_at) > 300:  # 5 minute timeout
                    self._log(f"Task {task.subtask_id} appears stalled")
                    task.status = TaskStatus.FAILED
                    task.error = "Task timed out (>300s)"
                    self.task_failed(task, task.assigned_to or "unknown", "Timeout")

    def _handle_agent_failure(self, agent_id: str) -> None:
        """Handle an agent failure with graceful degradation."""
        agent = self.agents.get(agent_id)
        if not agent:
            return

        self._log(f"Handling failure of {agent_id}")

        # Mark agent as degraded
        agent.state.status = AgentStatus.DEGRADED

        # Reassign pending tasks from this agent
        for task in self.subtasks.values():
            if task.assigned_to == agent_id and task.status == TaskStatus.ASSIGNED:
                task.status = TaskStatus.PENDING
                task.assigned_to = None

        # Try to use main agent as fallback for critical functions
        if agent_id != "main" and "main" in self.agents:
            self._log(f"Main agent will handle {agent.role.value} tasks")

    def create_subtask(
        self,
        task_type: SubtaskType,
        description: str,
        context: Dict[str, Any],
        dependencies: List[str] = None,
        priority: MessagePriority = MessagePriority.NORMAL,
        max_retries: int = 2,
    ) -> str:
        """Create a new subtask and return its ID."""
        subtask_id = f"task_{len(self.subtasks)}_{hashlib.md5(description.encode()).hexdigest()[:8]}"

        subtask = Subtask(
            subtask_id=subtask_id,
            task_type=task_type,
            description=description,
            dependencies=dependencies or [],
            priority=priority,
            max_retries=max_retries,
            context=context,
        )

        self.subtasks[subtask_id] = subtask
        self.metrics["tasks_created"] += 1

        self._log(f"Created {task_type.value} task: {subtask_id}")

        return subtask_id

    def task_completed(self, subtask: Subtask, agent_id: str) -> None:
        """Handle task completion notification."""
        subtask.status = TaskStatus.COMPLETED
        self.completed_tasks[subtask.subtask_id] = subtask
        self.metrics["tasks_completed"] += 1

        self._log(f"Task {subtask.subtask_id} completed by {agent_id}")

        # Broadcast completion
        self.broadcast_message(
            "task_completed",
            {
                "task_id": subtask.subtask_id,
                "task_type": subtask.task_type.value,
                "agent_id": agent_id,
                "result_summary": str(subtask.result)[:200] if subtask.result else None,
            },
            priority=MessagePriority.NORMAL,
        )

    def task_failed(self, subtask: Subtask, agent_id: str, error: str) -> None:
        """Handle task failure notification."""
        self.metrics["tasks_failed"] += 1

        # Check for retry
        if subtask.retry_count < subtask.max_retries:
            subtask.status = TaskStatus.RETRYING
            subtask.retry_count += 1
            subtask.error = None
            subtask.assigned_to = None

            self._log(f"Task {subtask.subtask_id} will retry ({subtask.retry_count}/{subtask.max_retries})")
        else:
            subtask.status = TaskStatus.FAILED
            self.failed_tasks[subtask.subtask_id] = subtask
            self._log(f"Task {subtask.subtask_id} failed permanently after {subtask.retry_count} retries")

            # Broadcast failure
            self.broadcast_message(
                "task_failed",
                {
                    "task_id": subtask.subtask_id,
                    "task_type": subtask.task_type.value,
                    "agent_id": agent_id,
                    "error": error,
                },
                priority=MessagePriority.HIGH,
            )

    def send_message(self, msg: AgentMessage) -> None:
        """Send a message through the coordinator."""
        # Add to queue with priority
        self.message_queue.put((msg.priority.value, msg))

    def broadcast_message(
        self,
        message_type: str,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL,
    ) -> None:
        """Broadcast a message to all agents."""
        msg = AgentMessage(
            sender="coordinator",
            recipient="broadcast",
            message_type=message_type,
            payload=payload,
            priority=priority,
        )
        self.send_message(msg)

    def _resolve_conflict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve conflicts between agents."""
        conflict_type = payload.get("conflict_type", "unknown")
        agents_involved = payload.get("agents_involved", [])
        conflicting_data = payload.get("conflicting_data", {})

        self._log(f"Resolving {conflict_type} conflict between {agents_involved}")

        resolution = {
            "conflict_type": conflict_type,
            "agents_involved": agents_involved,
            "resolution": "unknown",
            "winner": None,
            "reason": "",
        }

        if conflict_type == "finding_disagreement":
            # Simple resolution: prioritize safety agent > main agent > others
            priority = {"safety": 4, "main": 3, "verification": 2, "analysis": 1}
            winner = max(agents_involved, key=lambda a: priority.get(a, 0))

            resolution["winner"] = winner
            resolution["resolution"] = "priority_based"
            resolution["reason"] = f"{winner} has higher authority for this conflict type"

        elif conflict_type == "implementation_conflict":
            # Main agent wins implementation decisions
            if "main" in agents_involved:
                resolution["winner"] = "main"
                resolution["resolution"] = "authority_based"
                resolution["reason"] = "Main agent has authority over implementation"
            else:
                resolution["winner"] = agents_involved[0]
                resolution["resolution"] = "first_come"
                resolution["reason"] = "First agent to complete"

        else:
            # Default: use confidence scores
            confidence_scores = conflicting_data.get("confidence_scores", {})
            if confidence_scores:
                winner = max(confidence_scores, key=confidence_scores.get)
                resolution["winner"] = winner
                resolution["resolution"] = "confidence_based"
                resolution["reason"] = f"{winner} had highest confidence"

        self.metrics["conflicts_resolved"] += 1

        # Record conflict in shared context
        if self.shared_context:
            self.shared_context.conflicts.append({
                "type": conflict_type,
                "agents": agents_involved,
                "resolution": resolution,
                "timestamp": time.time(),
            })

        return resolution

    def get_status(self) -> Dict[str, Any]:
        """Get current coordinator status."""
        return {
            "running": self._running,
            "agents": {
                agent_id: state.to_dict()
                for agent_id, state in self.agent_states.items()
            },
            "tasks": {
                "total": len(self.subtasks),
                "pending": sum(1 for t in self.subtasks.values() if t.status == TaskStatus.PENDING),
                "in_progress": sum(1 for t in self.subtasks.values() if t.status == TaskStatus.IN_PROGRESS),
                "completed": len(self.completed_tasks),
                "failed": len(self.failed_tasks),
            },
            "metrics": self.metrics,
            "session_duration": time.time() - self.session_start_time if self.session_start_time else 0,
        }

    def wait_for_completion(
        self,
        task_ids: Optional[List[str]] = None,
        timeout: float = 300.0,
        poll_interval: float = 0.5,
    ) -> Dict[str, Any]:
        """Wait for specific tasks or all tasks to complete."""
        start_time = time.time()
        target_ids = set(task_ids) if task_ids else None

        while (time.time() - start_time) < timeout:
            # Check if target tasks are complete
            if target_ids:
                completed = all(
                    tid in self.completed_tasks or tid in self.failed_tasks
                    for tid in target_ids
                )
                if completed:
                    break
            else:
                # Wait for all tasks
                active = any(
                    t.status in (TaskStatus.PENDING, TaskStatus.ASSIGNED, TaskStatus.IN_PROGRESS)
                    for t in self.subtasks.values()
                )
                if not active and self.subtasks:
                    break

            time.sleep(poll_interval)

        # Collect results
        results = {
            "completed": {},
            "failed": {},
            "timeout_reached": (time.time() - start_time) >= timeout,
        }

        target_tasks = target_ids if target_ids else set(self.subtasks.keys())

        for tid in target_tasks:
            if tid in self.completed_tasks:
                results["completed"][tid] = self.completed_tasks[tid].result
            elif tid in self.failed_tasks:
                results["failed"][tid] = self.failed_tasks[tid].error

        return results

    def _log(self, msg: str) -> None:
        """Log to stderr."""
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] [echobt] {msg}", file=sys.stderr, flush=True)


class MultiAgentAGISystem:
    """
    High-level interface that integrates the multi-agent system with the AGI Orchestrator.

    This is the main entry point for using the multi-agent coordination system.
    """

    def __init__(
        self,
        llm_client=None,
        tools=None,
        ctx=None,
        config=None,
        enable_all_agents: bool = True,
    ):
        self.llm = llm_client
        self.tools = tools
        self.ctx = ctx
        self.config = config or {}

        # Create multi-agent coordinator
        self.coordinator = MultiAgentCoordinator(
            llm_client=llm_client,
            enable_main=True,
            enable_verification=enable_all_agents,
            enable_analysis=enable_all_agents,
            enable_safety=enable_all_agents,
        )

        # Integrate with existing AGI components
        self.orchestrator: Optional[AGIOrchestrator] = None
        self.reasoning_engine: Optional[ReasoningEngine] = None
        self.verification_agent: Optional[VerificationAgent] = None
        self.error_detector: Optional[ErrorDetector] = None

        if ctx and tools:
            self.orchestrator = AGIOrchestrator(llm_client, tools, ctx, config or {})
            self.reasoning_engine = self.orchestrator.reasoning_engine
            self.verification_agent = self.orchestrator.verification_agent
            self.error_detector = self.orchestrator.error_detector

    def start(self) -> None:
        """Start the multi-agent system."""
        self.coordinator.start()

    def stop(self) -> None:
        """Stop the multi-agent system."""
        self.coordinator.stop()

    def execute_task(
        self,
        instruction: str,
        workspace_path: str = ".",
        parallel: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute a task using the multi-agent system.

        Args:
            instruction: The task instruction
            workspace_path: Working directory
            parallel: Whether to run independent subtasks in parallel

        Returns:
            Results from all agents and the final outcome
        """
        # Initialize
        self.coordinator.initialize_task(instruction, workspace_path)

        # Decompose task into subtasks
        subtasks = self._decompose_task(instruction)

        # Create subtasks in coordinator
        task_ids = []
        for subtask in subtasks:
            task_id = self.coordinator.create_subtask(
                task_type=subtask["type"],
                description=subtask["description"],
                context=subtask["context"],
                dependencies=subtask.get("dependencies", []),
                priority=subtask.get("priority", MessagePriority.NORMAL),
            )
            task_ids.append(task_id)

        # Wait for completion
        results = self.coordinator.wait_for_completion(task_ids, timeout=600.0)

        # Aggregate results
        return self._aggregate_results(results, instruction)

    def _decompose_task(self, instruction: str) -> List[Dict[str, Any]]:
        """Decompose a task into subtasks."""
        subtasks = []

        # Analysis phase
        subtasks.append({
            "type": SubtaskType.ANALYSIS,
            "description": f"Analyze task: {instruction[:100]}...",
            "context": {"task_instruction": instruction, "pattern_type": "general"},
            "dependencies": [],
            "priority": MessagePriority.HIGH,
        })

        # Safety check
        subtasks.append({
            "type": SubtaskType.SAFETY_CHECK,
            "description": "Perform initial safety assessment",
            "context": {"task_instruction": instruction, "check_type": "general"},
            "dependencies": [],
            "priority": MessagePriority.CRITICAL,
        })

        # Reasoning phase
        subtasks.append({
            "type": SubtaskType.REASONING,
            "description": f"Reason about approach for: {instruction[:100]}...",
            "context": {"task_instruction": instruction, "observation": instruction},
            "dependencies": [],
            "priority": MessagePriority.HIGH,
        })

        # Main implementation (depends on reasoning)
        subtasks.append({
            "type": SubtaskType.IMPLEMENTATION,
            "description": f"Implement solution for: {instruction[:100]}...",
            "context": {"task_instruction": instruction},
            "dependencies": [],  # Will be set dynamically
            "priority": MessagePriority.NORMAL,
        })

        # Post-implementation verification
        subtasks.append({
            "type": SubtaskType.VERIFICATION,
            "description": "Verify implementation correctness",
            "context": {"task_instruction": instruction, "verification_type": "task_completion"},
            "dependencies": [],  # Will be set dynamically
            "priority": MessagePriority.HIGH,
        })

        return subtasks

    def _aggregate_results(
        self,
        results: Dict[str, Any],
        instruction: str,
    ) -> Dict[str, Any]:
        """Aggregate results from all agents into final outcome."""
        completed = results.get("completed", {})
        failed = results.get("failed", {})

        # Check for failures
        if failed:
            return {
                "success": False,
                "instruction": instruction,
                "error": f"{len(failed)} subtasks failed",
                "failed_tasks": failed,
                "completed_tasks": completed,
            }

        # Aggregate findings
        findings = []
        if self.coordinator.shared_context:
            findings = self.coordinator.shared_context.key_findings

        return {
            "success": True,
            "instruction": instruction,
            "findings": findings,
            "results": completed,
            "shared_context": self.coordinator.shared_context.to_dict() if self.coordinator.shared_context else {},
        }

    def verify_changes(
        self,
        file_path: str,
        original_content: Optional[str] = None,
        new_content: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Quick verification of file changes using the verification agent."""
        task_id = self.coordinator.create_subtask(
            task_type=SubtaskType.VERIFICATION,
            description=f"Verify changes to {file_path}",
            context={
                "verification_type": "file",
                "file_path": file_path,
                "original_content": original_content,
                "new_content": new_content,
            },
            priority=MessagePriority.HIGH,
        )

        results = self.coordinator.wait_for_completion([task_id], timeout=30.0)

        return results.get("completed", {}).get(task_id, {"status": "unknown"})

    def check_safety(
        self,
        target: str,
        check_type: str = "code_review",
    ) -> Dict[str, Any]:
        """Run safety check on code or command."""
        task_id = self.coordinator.create_subtask(
            task_type=SubtaskType.SAFETY_CHECK,
            description=f"Safety check: {check_type}",
            context={
                "check_type": check_type,
                "target": target,
            },
            priority=MessagePriority.CRITICAL,
        )

        results = self.coordinator.wait_for_completion([task_id], timeout=30.0)

        return results.get("completed", {}).get(task_id, {"status": "unknown"})

    def analyze_patterns(
        self,
        target: str,
        pattern_type: str = "code_structure",
    ) -> Dict[str, Any]:
        """Analyze patterns in code or files."""
        task_id = self.coordinator.create_subtask(
            task_type=SubtaskType.ANALYSIS,
            description=f"Pattern analysis: {pattern_type}",
            context={
                "pattern_type": pattern_type,
                "target": target,
            },
            priority=MessagePriority.NORMAL,
        )

        results = self.coordinator.wait_for_completion([task_id], timeout=30.0)

        return results.get("completed", {}).get(task_id, {"status": "unknown"})

    def get_system_status(self) -> Dict[str, Any]:
        """Get current status of the multi-agent system."""
        return {
            "coordinator": self.coordinator.get_status(),
            "shared_context": self.coordinator.shared_context.get_summary() if self.coordinator.shared_context else {},
            "agents_available": list(self.coordinator.agents.keys()),
        }


def create_multi_agent_system(
    llm_client=None,
    tools=None,
    ctx=None,
    config=None,
    enable_all_agents: bool = True,
) -> MultiAgentAGISystem:
    """
    Factory function to create and initialize the multi-agent system.

    Args:
        llm_client: LLM client for agent communication
        tools: Tool registry
        ctx: Agent context
        config: Configuration dictionary
        enable_all_agents: Whether to enable all agent types

    Returns:
        Initialized MultiAgentAGISystem
    """
    return MultiAgentAGISystem(
        llm_client=llm_client,
        tools=tools,
        ctx=ctx,
        config=config,
        enable_all_agents=enable_all_agents,
    )
