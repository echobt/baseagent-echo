"""
Phase-based task execution with risk assessment.

Each task is broken into phases, with risk analysis and verification
at each step. This allows for structured multi-level reasoning.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Callable


class PhaseStatus(Enum):
    """Status of a phase."""
    PENDING = auto()
    IN_PROGRESS = auto()
    COMPLETED = auto()
    FAILED = auto()
    BLOCKED = auto()


class RiskLevel(Enum):
    """Risk assessment levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Risk:
    """Risk assessment for a phase."""
    level: RiskLevel
    description: str
    mitigation: str
    probability: float = 0.5  # 0.0 to 1.0
    impact: float = 0.5  # 0.0 to 1.0

    def score(self) -> float:
        """Calculate risk score."""
        return self.probability * self.impact


@dataclass
class VerificationCheckpoint:
    """A verification point within a phase."""
    name: str
    verify_fn: Callable[[], bool]
    description: str
    passed: bool = False
    result: Any = None


@dataclass
class PhaseResult:
    """Result of executing a phase."""
    success: bool
    phase_id: str
    duration_secs: float
    output: Any = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Phase:
    """A single phase of task execution."""
    id: str
    name: str
    description: str
    status: PhaseStatus = PhaseStatus.PENDING
    risks: List[Risk] = field(default_factory=list)
    checkpoints: List[VerificationCheckpoint] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)  # Phase IDs this depends on
    max_duration_secs: float = 300.0
    retry_count: int = 0
    max_retries: int = 3
    warnings: List[str] = field(default_factory=list)

    # Execution tracking
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    execute_fn: Optional[Callable[[Any], Any]] = None
    context: Dict[str, Any] = field(default_factory=dict)

    def assess_risk(self) -> RiskLevel:
        """Calculate overall risk level for this phase."""
        if not self.risks:
            return RiskLevel.LOW

        max_score = max(risk.score() for risk in self.risks)

        if max_score >= 0.7:
            return RiskLevel.CRITICAL
        elif max_score >= 0.5:
            return RiskLevel.HIGH
        elif max_score >= 0.3:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    def can_execute(self, completed_phases: Dict[str, Phase]) -> bool:
        """Check if this phase can execute given completed phases."""
        if self.status != PhaseStatus.PENDING:
            return False

        for dep_id in self.dependencies:
            if dep_id not in completed_phases:
                return False
            if completed_phases[dep_id].status != PhaseStatus.COMPLETED:
                return False

        return True

    def execute(self, shared_context: Any) -> PhaseResult:
        """Execute this phase."""
        if not self.execute_fn:
            return PhaseResult(
                success=False,
                phase_id=self.id,
                duration_secs=0.0,
                errors=["No execute function defined"]
            )

        self.status = PhaseStatus.IN_PROGRESS
        self.started_at = time.time()

        try:
            # Run verifications first
            checkpoint_results = []
            for checkpoint in self.checkpoints:
                try:
                    checkpoint.passed = checkpoint.verify_fn()
                    checkpoint_results.append((checkpoint.name, checkpoint.passed))
                except Exception as e:
                    checkpoint.passed = False
                    checkpoint_results.append((checkpoint.name, False))
                    self.warnings.append(f"Checkpoint {checkpoint.name} failed: {e}")

            # Execute main phase function
            result = self.execute_fn(shared_context)

            self.completed_at = time.time()
            duration = self.completed_at - self.started_at
            self.status = PhaseStatus.COMPLETED

            return PhaseResult(
                success=True,
                phase_id=self.id,
                duration_secs=duration,
                output=result,
                metrics={
                    "checkpoints": checkpoint_results,
                    "risk_level": self.assess_risk().value,
                    "retries": self.retry_count,
                }
            )

        except Exception as e:
            self.completed_at = time.time()
            duration = self.completed_at - self.started_at
            self.status = PhaseStatus.FAILED
            self.retry_count += 1

            return PhaseResult(
                success=False,
                phase_id=self.id,
                duration_secs=duration,
                errors=[str(e)],
                metrics={
                    "risk_level": self.assess_risk().value,
                    "retries": self.retry_count,
                }
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "status": self.status.name,
            "risks": [
                {
                    "level": r.level.value,
                    "description": r.description,
                    "mitigation": r.mitigation,
                    "score": r.score(),
                }
                for r in self.risks
            ],
            "assessed_risk": self.assess_risk().value,
            "dependencies": self.dependencies,
            "retry_count": self.retry_count,
            "max_retries": self.max_retries,
        }


class PhasePlanner:
    """Plans and manages task phases."""

    def __init__(self):
        self.phases: Dict[str, Phase] = {}
        self.completed: Dict[str, Phase] = {}
        self.failed: Dict[str, Phase] = {}

    def add_phase(self, phase: Phase) -> None:
        """Add a phase to the plan."""
        self.phases[phase.id] = phase

    def get_ready_phases(self) -> List[Phase]:
        """Get phases that are ready to execute."""
        return [p for p in self.phases.values() if p.can_execute(self.completed)]

    def mark_completed(self, phase: Phase) -> None:
        """Mark a phase as completed."""
        self.phases[phase.id].status = PhaseStatus.COMPLETED
        self.completed[phase.id] = phase

    def mark_failed(self, phase: Phase) -> None:
        """Mark a phase as failed."""
        self.phases[phase.id].status = PhaseStatus.FAILED
        self.failed[phase.id] = phase

    def get_execution_order(self) -> List[str]:
        """Get phases in dependency order."""
        # Topological sort
        visited = set()
        order = []

        def visit(phase_id: str) -> None:
            if phase_id in visited:
                return
            visited.add(phase_id)

            phase = self.phases.get(phase_id)
            if phase:
                for dep in phase.dependencies:
                    visit(dep)
                order.append(phase_id)

        for phase_id in self.phases:
            visit(phase_id)

        return order

    def overall_progress(self) -> Dict[str, Any]:
        """Get overall planning progress."""
        total = len(self.phases)
        completed = len(self.completed)
        failed = len(self.failed)
        pending = total - completed - failed

        return {
            "total_phases": total,
            "completed": completed,
            "failed": failed,
            "pending": pending,
            "percent_complete": (completed / total * 100) if total > 0 else 0,
        }


def create_exploration_phase() -> Phase:
    """Create standard exploration phase."""
    return Phase(
        id="explore",
        name="Explore Environment",
        description="Gather initial context: directory structure, key files, system state",
        risks=[
            Risk(
                level=RiskLevel.LOW,
                description="Missing hidden files or configuration",
                mitigation="Use ls -la, check for dotfiles, read README/AGENTS.md",
                probability=0.2,
                impact=0.3,
            ),
            Risk(
                level=RiskLevel.MEDIUM,
                description="Corrupted or unreadable files",
                mitigation="Use encoding='replace' when reading, handle errors gracefully",
                probability=0.1,
                impact=0.5,
            ),
        ],
        max_duration_secs=60.0,
    )


def create_analysis_phase() -> Phase:
    """Create standard analysis phase."""
    return Phase(
        id="analyze",
        name="Analyze Requirements",
        description="Understand task requirements, constraints, and success criteria",
        dependencies=["explore"],
        risks=[
            Risk(
                level=RiskLevel.HIGH,
                description="Misunderstanding implicit requirements",
                mitigation="Re-read task carefully, look for hints in file names/comments",
                probability=0.3,
                impact=0.8,
            ),
            Risk(
                level=RiskLevel.MEDIUM,
                description="Hidden constraints not in task description",
                mitigation="Check for test files, configuration files, CI configs",
                probability=0.4,
                impact=0.6,
            ),
        ],
        max_duration_secs=120.0,
    )


def create_implementation_phase() -> Phase:
    """Create standard implementation phase."""
    return Phase(
        id="implement",
        name="Implement Solution",
        description="Execute the planned solution with iterative verification",
        dependencies=["analyze"],
        risks=[
            Risk(
                level=RiskLevel.HIGH,
                description="Implementation doesn't meet requirements",
                mitigation="Test incrementally, verify against requirements checklist",
                probability=0.3,
                impact=0.9,
            ),
            Risk(
                level=RiskLevel.MEDIUM,
                description="File corruption or data loss",
                mitigation="Use hashline editing, verify changes before proceeding",
                probability=0.15,
                impact=0.7,
            ),
            Risk(
                level=RiskLevel.MEDIUM,
                description="Infinite loops or excessive resource usage",
                mitigation="Set timeouts, monitor iteration counts, check for termination",
                probability=0.2,
                impact=0.6,
            ),
        ],
        max_duration_secs=600.0,
        max_retries=2,
    )


def create_verification_phase() -> Phase:
    """Create standard verification phase."""
    return Phase(
        id="verify",
        name="Verify Solution",
        description="Comprehensive verification that all requirements are met",
        dependencies=["implement"],
        risks=[
            Risk(
                level=RiskLevel.CRITICAL,
                description="Premature completion without full verification",
                mitigation="Run all tests, check output files, verify edge cases",
                probability=0.25,
                impact=1.0,
            ),
            Risk(
                level=RiskLevel.HIGH,
                description="Tests pass but solution is incomplete",
                mitigation="Check coverage, review requirements manually",
                probability=0.2,
                impact=0.8,
            ),
        ],
        max_duration_secs=180.0,
    )
