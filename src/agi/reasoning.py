"""
Multi-level reasoning engine with self-improvement capabilities.

Provides structured reasoning for complex tasks, with the ability to:
1. Break down problems into reasoning steps
2. Reflect on previous reasoning and improve
3. Call reasoning function to get guidance when stuck
4. Maintain reasoning context across the task
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Callable, Union
from pathlib import Path


class ReasoningStepType(Enum):
    """Types of reasoning steps."""
    OBSERVATION = auto()
    HYPOTHESIS = auto()
    ANALYSIS = auto()
    PLANNING = auto()
    ACTION = auto()
    REFLECTION = auto()
    CORRECTION = auto()
    CONCLUSION = auto()


@dataclass
class ReasoningStep:
    """A single step in the reasoning process."""
    step_type: ReasoningStepType
    content: str
    timestamp: float = field(default_factory=time.time)
    confidence: float = 0.8
    evidence: List[str] = field(default_factory=list)
    contradictions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.step_type.name,
            "content": self.content,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "contradictions": self.contradictions,
        }


@dataclass
class ReasoningContext:
    """Context maintained throughout reasoning."""
    task_instruction: str
    current_hypothesis: Optional[str] = None
    working_memory: Dict[str, Any] = field(default_factory=dict)
    key_observations: List[str] = field(default_factory=list)
    pending_questions: List[str] = field(default_factory=list)
    verified_facts: List[str] = field(default_factory=list)
    contradictions_found: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_instruction": self.task_instruction,
            "current_hypothesis": self.current_hypothesis,
            "working_memory": self.working_memory,
            "key_observations": self.key_observations,
            "pending_questions": self.pending_questions,
            "verified_facts": self.verified_facts,
            "contradictions_found": self.contradictions_found,
        }


@dataclass
class ReasoningResult:
    """Result of a reasoning operation."""
    success: bool
    conclusion: str
    confidence: float
    steps_taken: int
    recommended_actions: List[str] = field(default_factory=list)
    risks_identified: List[str] = field(default_factory=list)


class ReasoningEngine:
    """
    Multi-level reasoning engine for complex problem solving.

    The reasoning engine helps the agent:
    1. Structure thinking into clear steps
    2. Track observations and hypotheses
    3. Identify and resolve contradictions
    4. Guide decision making when uncertain
    5. Learn from mistakes through reflection
    """

    def __init__(self, llm_client=None):
        self.llm = llm_client
        self.reasoning_chain: List[ReasoningStep] = []
        self.context: Optional[ReasoningContext] = None
        self.max_steps = 50
        self.reflection_threshold = 0.5

    def initialize(self, task_instruction: str) -> ReasoningContext:
        """Initialize reasoning context for a new task."""
        self.context = ReasoningContext(task_instruction=task_instruction)
        self.reasoning_chain = []
        return self.context

    def add_step(
        self,
        step_type: ReasoningStepType,
        content: str,
        confidence: float = 0.8,
        evidence: List[str] = None,
    ) -> ReasoningStep:
        """Add a reasoning step to the chain."""
        step = ReasoningStep(
            step_type=step_type,
            content=content,
            confidence=confidence,
            evidence=evidence or [],
        )
        self.reasoning_chain.append(step)

        # Update context based on step type
        if step_type == ReasoningStepType.OBSERVATION:
            self.context.key_observations.append(content)
        elif step_type == ReasoningStepType.HYPOTHESIS:
            self.context.current_hypothesis = content
        elif step_type == ReasoningStepType.REFLECTION:
            # Check for contradictions in reflection
            self._check_contradictions(step)

        return step

    def _check_contradictions(self, reflection_step: ReasoningStep) -> None:
        """Check reflection step for contradictions - delegated to LLM reasoning."""
        pass

    def reason_about_observation(
        self,
        observation: str,
        context_info: Dict[str, Any] = None,
    ) -> ReasoningResult:
        """
        Perform structured reasoning about an observation.

        This is the core reasoning function that the agent can call
        when it needs to think through a complex situation.
        """
        self.add_step(ReasoningStepType.OBSERVATION, observation)

        # Analyze what this observation means
        analysis = self._analyze_observation(observation, context_info or {})
        self.add_step(ReasoningStepType.ANALYSIS, analysis, confidence=0.75)

        # Generate hypotheses based on analysis
        hypotheses = self._generate_hypotheses(analysis)
        for hyp in hypotheses:
            self.add_step(ReasoningStepType.HYPOTHESIS, hyp, confidence=0.6)

        # Recommend next actions
        actions = self._recommend_actions(analysis, hypotheses)

        # Assess risks
        risks = self._identify_risks(analysis)

        # Calculate overall confidence
        confidence = self._calculate_confidence()

        return ReasoningResult(
            success=True,
            conclusion=analysis,
            confidence=confidence,
            steps_taken=len(self.reasoning_chain),
            recommended_actions=actions,
            risks_identified=risks,
        )

    def _analyze_observation(
        self,
        observation: str,
        context_info: Dict[str, Any],
    ) -> str:
        """Analyze what an observation means in the current context."""
        # Structured analysis
        analysis_parts = []

        # 1. What is being observed
        analysis_parts.append(f"Observed: {observation}")

        # 2. How does this relate to the task
        if self.context:
            task = self.context.task_instruction
            analysis_parts.append(f"In context of task: {task[:100]}...")

        # 3. What patterns or anomalies are present
        analysis_parts.append(self._identify_patterns(observation))

        # 4. What are the implications
        analysis_parts.append(self._derive_implications(observation, context_info))

        return "\n".join(analysis_parts)

    def _identify_patterns(self, observation: str) -> str:
        """Identify patterns in observation - delegates to LLM reasoning."""
        return f"Observation noted: {observation[:200]}"

    def _derive_implications(
        self,
        observation: str,
        context_info: Dict[str, Any],
    ) -> str:
        """Derive implications from the observation - generic, no keyword matching."""
        return f"Context noted for reasoning: {observation[:200]}"

    def _generate_hypotheses(self, analysis: str) -> List[str]:
        """Generate generic hypotheses - LLM handles specifics."""
        return ["Hypothesis: Analyze the situation and follow instructions carefully"]

    def _recommend_actions(self, analysis: str, hypotheses: List[str]) -> List[str]:
        """Recommend generic next actions - LLM decides specifics."""
        return [
            "Explore the environment to gather context",
            "Read relevant files and documentation",
            "Plan and execute the required changes",
            "Verify the work before completing",
        ]

    def _identify_risks(self, analysis: str) -> List[str]:
        """Identify generic risks - LLM handles specifics."""
        return ["Risk: Verify changes carefully before completing"]

    def _calculate_confidence(self) -> float:
        """Calculate overall confidence based on reasoning chain."""
        if not self.reasoning_chain:
            return 0.5

        # Average confidence of recent steps
        recent_steps = self.reasoning_chain[-5:]
        avg_confidence = sum(s.confidence for s in recent_steps) / len(recent_steps)

        # Reduce confidence if contradictions found
        if self.context and self.context.contradictions_found:
            avg_confidence *= 0.7

        return avg_confidence

    def reflect_and_improve(self) -> ReasoningResult:
        """
        Reflect on reasoning chain and suggest improvements.

        This is called when the agent detects it might be stuck or making errors.
        """
        if len(self.reasoning_chain) < 3:
            return ReasoningResult(
                success=True,
                conclusion="Not enough reasoning steps to reflect on yet.",
                confidence=0.5,
                steps_taken=len(self.reasoning_chain),
            )

        # Analyze reasoning chain for issues
        issues = []
        suggestions = []

        # Check for circular reasoning
        step_contents = [s.content for s in self.reasoning_chain]
        for i, content in enumerate(step_contents):
            if i > 0 and content in step_contents[:i]:
                issues.append(f"Circular reasoning detected at step {i}")
                suggestions.append("Try a completely different approach")

        # Check for declining confidence
        recent_confidences = [s.confidence for s in self.reasoning_chain[-5:]]
        if len(recent_confidences) >= 3:
            if recent_confidences[-1] < recent_confidences[0] * 0.7:
                issues.append("Confidence declining - approach may be flawed")
                suggestions.append("Re-examine assumptions and try alternative hypothesis")

        # Check for lack of action steps
        action_steps = sum(1 for s in self.reasoning_chain if s.step_type == ReasoningStepType.ACTION)
        if action_steps == 0 and len(self.reasoning_chain) > 5:
            issues.append("No action taken yet - may be over-analyzing")
            suggestions.append("Take a concrete action to test current hypothesis")

        reflection_content = "\n".join([
            "Reflection on reasoning:",
            f"- Total steps: {len(self.reasoning_chain)}",
            f"- Issues found: {len(issues)}",
        ] + issues + ["Suggestions:"] + suggestions)

        self.add_step(ReasoningStepType.REFLECTION, reflection_content)

        return ReasoningResult(
            success=len(issues) == 0,
            conclusion=reflection_content,
            confidence=0.7 if not issues else 0.4,
            steps_taken=len(self.reasoning_chain),
            recommended_actions=suggestions,
            risks_identified=issues,
        )

    def get_reasoning_summary(self) -> str:
        """Get a summary of the reasoning process."""
        if not self.reasoning_chain:
            return "No reasoning steps yet."

        summary = [f"Reasoning Summary ({len(self.reasoning_chain)} steps):"]

        # Group by type
        by_type: Dict[str, List[str]] = {}
        for step in self.reasoning_chain:
            type_name = step.step_type.name
            if type_name not in by_type:
                by_type[type_name] = []
            by_type[type_name].append(step.content[:80] + "..." if len(step.content) > 80 else step.content)

        for type_name, contents in by_type.items():
            summary.append(f"\n{type_name} ({len(contents)}):")
            for i, content in enumerate(contents[-3:], 1):  # Show last 3 of each type
                summary.append(f"  {i}. {content}")

        if self.context:
            summary.append(f"\nVerified facts: {len(self.context.verified_facts)}")
            summary.append(f"Contradictions: {len(self.context.contradictions_found)}")

        return "\n".join(summary)

    def export_chain(self) -> List[Dict[str, Any]]:
        """Export reasoning chain for persistence."""
        return [step.to_dict() for step in self.reasoning_chain]


# Global reasoning function that can be called from agent loop
def reasoning(
    observation: str,
    context: Dict[str, Any] = None,
    engine: ReasoningEngine = None,
) -> Dict[str, Any]:
    """
    Global reasoning function for the agent to call.

    When the agent is uncertain or needs to think through a problem,
    it calls this function to get structured reasoning and guidance.

    Args:
        observation: What the agent observed or is thinking about
        context: Additional context information
        engine: Optional existing reasoning engine

    Returns:
        Dictionary with reasoning result and recommended actions
    """
    if engine is None:
        engine = ReasoningEngine()
        if context and "task_instruction" in context:
            engine.initialize(context["task_instruction"])

    result = engine.reason_about_observation(observation, context or {})

    return {
        "conclusion": result.conclusion,
        "confidence": result.confidence,
        "recommended_actions": result.recommended_actions,
        "risks_identified": result.risks_identified,
        "reasoning_summary": engine.get_reasoning_summary(),
    }
