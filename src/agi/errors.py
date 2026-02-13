"""
Error detection and recovery system for the AGI agent.

Detects when the model is struggling and implements recovery strategies.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Callable


class ErrorType(Enum):
    """Types of errors that can be detected."""
    REPETITION = auto()  # Model repeating itself
    CIRCULAR_REASONING = auto()  # Going in circles
    STALLING = auto()  # Not making progress
    OVERCONFIDENCE = auto()  # Confident but wrong
    UNDERCONFIDENCE = auto()  # Hesitant despite evidence
    CONTEXT_OVERFLOW = auto()  # Too much context
    TOOL_FAILURE = auto()  # Tool not working
    CONTRADICTION = auto()  # Contradicting previous statements
    PREMATURE_COMPLETION = auto()  # Trying to finish too early


class RecoveryStrategy(Enum):
    """Strategies for recovering from errors."""
    REFRESH_CONTEXT = auto()  # Summarize and restart with context
    BREAKDOWN_TASK = auto()  # Split into smaller subtasks
    ASK_FOR_HELP = auto()  # Request guidance (reasoning function)
    VERIFY_STATE = auto()  # Double-check current state
    TRY_ALTERNATIVE = auto()  # Try different approach
    RESET_AND_RETRY = auto()  # Start fresh on this subtask
    EXTERNAL_SEARCH = auto()  # Search for information


@dataclass
class ErrorEvent:
    """An error event detected in agent behavior."""
    error_type: ErrorType
    description: str
    timestamp: float = field(default_factory=time.time)
    severity: int = 5  # 1-10
    context: Dict[str, Any] = field(default_factory=dict)
    suggested_recovery: RecoveryStrategy = RecoveryStrategy.ASK_FOR_HELP


@dataclass
class AgentState:
    """Tracks agent state for error detection."""
    iterations: int = 0
    messages_sent: int = 0
    tool_calls_made: int = 0
    unique_files_read: set = field(default_factory=set)
    last_actions: List[str] = field(default_factory=list)
    completion_attempts: int = 0
    start_time: float = field(default_factory=time.time)

    # Tracking for error detection
    recent_responses: List[str] = field(default_factory=list)
    recent_tools: List[str] = field(default_factory=list)
    hypothesis_changes: int = 0
    current_hypothesis: Optional[str] = None

    def add_action(self, action: str) -> None:
        """Record an action."""
        self.last_actions.append(action)
        if len(self.last_actions) > 10:
            self.last_actions.pop(0)

    def add_response(self, response: str) -> None:
        """Record a response for repetition detection."""
        self.recent_responses.append(response)
        if len(self.recent_responses) > 5:
            self.recent_responses.pop(0)

    def set_hypothesis(self, hypothesis: str) -> None:
        """Update hypothesis and track changes."""
        if self.current_hypothesis != hypothesis:
            self.hypothesis_changes += 1
            self.current_hypothesis = hypothesis

    def time_elapsed(self) -> float:
        """Get time elapsed since start."""
        return time.time() - self.start_time


class ErrorDetector:
    """
    Detects errors and problematic patterns in agent behavior.

    Monitors agent state and identifies when the model might be:
    - Stuck in a loop
    - Making no progress
    - Contradicting itself
    - About to complete prematurely
    """

    def __init__(self):
        self.state = AgentState()
        self.errors_detected: List[ErrorEvent] = []
        self.recovery_history: List[RecoveryStrategy] = []

        # Thresholds
        self.repetition_threshold = 0.8  # Similarity score
        self.stall_iterations = 10
        self.max_completion_attempts = 2
        self.max_hypothesis_changes = 5

    def update(self, **kwargs) -> None:
        """Update state with new information."""
        if "iteration" in kwargs:
            self.state.iterations = kwargs["iteration"]
        if "message" in kwargs:
            self.state.messages_sent += 1
            self.state.add_response(kwargs["message"])
        if "tool_call" in kwargs:
            self.state.tool_calls_made += 1
            self.state.recent_tools.append(kwargs["tool_call"])
            if len(self.state.recent_tools) > 10:
                self.state.recent_tools.pop(0)
        if "file_read" in kwargs:
            self.state.unique_files_read.add(kwargs["file_read"])
        if "action" in kwargs:
            self.state.add_action(kwargs["action"])
        if "completion_attempt" in kwargs:
            self.state.completion_attempts += 1
        if "hypothesis" in kwargs:
            self.state.set_hypothesis(kwargs["hypothesis"])

    def detect_errors(self) -> List[ErrorEvent]:
        """Run all error detection checks."""
        errors = []

        # Check for repetition
        if self._detect_repetition():
            errors.append(ErrorEvent(
                error_type=ErrorType.REPETITION,
                description="Model is repeating similar responses",
                severity=6,
                suggested_recovery=RecoveryStrategy.REFRESH_CONTEXT,
            ))

        # Check for circular reasoning
        if self._detect_circular_reasoning():
            errors.append(ErrorEvent(
                error_type=ErrorType.CIRCULAR_REASONING,
                description="Model is cycling through same hypotheses",
                severity=7,
                suggested_recovery=RecoveryStrategy.TRY_ALTERNATIVE,
            ))

        # Check for stalling
        if self._detect_stalling():
            errors.append(ErrorEvent(
                error_type=ErrorType.STALLING,
                description=f"No progress in last {self.stall_iterations} iterations",
                severity=7,
                suggested_recovery=RecoveryStrategy.BREAKDOWN_TASK,
            ))

        # Check for premature completion
        if self._detect_premature_completion():
            errors.append(ErrorEvent(
                error_type=ErrorType.PREMATURE_COMPLETION,
                description=f"Attempting to complete after only {self.state.iterations} iterations",
                severity=8,
                suggested_recovery=RecoveryStrategy.VERIFY_STATE,
            ))

        # Check for context overflow
        if self._detect_context_overflow():
            errors.append(ErrorEvent(
                error_type=ErrorType.CONTEXT_OVERFLOW,
                description="Context may be overflowing with repetitive information",
                severity=5,
                suggested_recovery=RecoveryStrategy.REFRESH_CONTEXT,
            ))

        # Check for overconfidence in early iterations
        if self._detect_overconfidence():
            errors.append(ErrorEvent(
                error_type=ErrorType.OVERCONFIDENCE,
                description="High confidence despite limited exploration",
                severity=6,
                suggested_recovery=RecoveryStrategy.VERIFY_STATE,
            ))

        self.errors_detected.extend(errors)
        return errors

    def _detect_repetition(self) -> bool:
        """Detect if model is repeating itself via exact match."""
        if len(self.state.recent_responses) < 3:
            return False

        recent = self.state.recent_responses[-3:]
        if recent[0] == recent[1] or recent[1] == recent[2]:
            return True

        return False

    def _detect_circular_reasoning(self) -> bool:
        """Detect if model is cycling through same ideas."""
        # Check if hypothesis has changed too many times
        if self.state.hypothesis_changes > self.max_hypothesis_changes:
            return True

        # Check if same actions are being repeated
        if len(self.state.last_actions) >= 6:
            # Look for A-B-C-A-B-C pattern
            last_6 = self.state.last_actions[-6:]
            if last_6[0] == last_6[3] and last_6[1] == last_6[4] and last_6[2] == last_6[5]:
                return True

        return False

    def _detect_stalling(self) -> bool:
        """Detect if model is making no progress."""
        # Check if no new files have been read in many iterations
        if self.state.iterations > self.stall_iterations:
            # If no new unique files in last N iterations, might be stalling
            return len(self.state.unique_files_read) < self.state.iterations / 5

        # Check if same tools are being called repeatedly without new files
        if len(self.state.recent_tools) >= 5:
            last_5 = self.state.recent_tools[-5:]
            if all(t == last_5[0] for t in last_5):
                return True

        return False

    def _detect_premature_completion(self) -> bool:
        """Detect if model is trying to complete too early."""
        # Trying to complete in first few iterations
        if self.state.completion_attempts > 0 and self.state.iterations < 3:
            return True

        # Multiple completion attempts without new actions
        if self.state.completion_attempts > self.max_completion_attempts:
            return True

        return False

    def _detect_context_overflow(self) -> bool:
        """Detect if context might be overflowing."""
        # Many iterations with many messages
        if self.state.iterations > 50 and self.state.messages_sent > 100:
            return True

        # Many tool calls but few unique files
        if self.state.tool_calls_made > 50 and len(self.state.unique_files_read) < 10:
            return True

        return False

    def _detect_overconfidence(self) -> bool:
        """Detect if model is overconfident despite limited exploration."""
        # High iteration count but low file exploration
        if self.state.iterations > 10 and len(self.state.unique_files_read) < 3:
            return True

        # Multiple hypothesis changes but no clear path
        if self.state.hypothesis_changes > 3 and self.state.iterations < 5:
            return True

        return False

    def get_recovery_recommendation(self) -> Optional[RecoveryStrategy]:
        """Get recommended recovery strategy based on detected errors."""
        if not self.errors_detected:
            return None

        # Get most recent error
        recent_error = self.errors_detected[-1]

        # If same strategy used recently, try alternative
        if recent_error.suggested_recovery in self.recovery_history[-2:]:
            alternatives = [
                RecoveryStrategy.REFRESH_CONTEXT,
                RecoveryStrategy.BREAKDOWN_TASK,
                RecoveryStrategy.TRY_ALTERNATIVE,
                RecoveryStrategy.EXTERNAL_SEARCH,
            ]
            for alt in alternatives:
                if alt != recent_error.suggested_recovery:
                    return alt

        return recent_error.suggested_recovery

    def apply_recovery(self, strategy: RecoveryStrategy, context: Dict[str, Any]) -> str:
        """Apply a recovery strategy and return guidance."""
        self.recovery_history.append(strategy)

        if strategy == RecoveryStrategy.REFRESH_CONTEXT:
            return self._apply_refresh_context(context)
        elif strategy == RecoveryStrategy.BREAKDOWN_TASK:
            return self._apply_breakdown_task(context)
        elif strategy == RecoveryStrategy.ASK_FOR_HELP:
            return self._apply_ask_for_help(context)
        elif strategy == RecoveryStrategy.VERIFY_STATE:
            return self._apply_verify_state(context)
        elif strategy == RecoveryStrategy.TRY_ALTERNATIVE:
            return self._apply_try_alternative(context)
        elif strategy == RecoveryStrategy.RESET_AND_RETRY:
            return self._apply_reset_and_retry(context)
        elif strategy == RecoveryStrategy.EXTERNAL_SEARCH:
            return self._apply_external_search(context)

        return "No specific recovery guidance available."

    def _apply_refresh_context(self, context: Dict[str, Any]) -> str:
        """Apply context refresh strategy."""
        return """
**Context Refresh Recommended**

The conversation may have become cluttered. Consider:
1. Summarizing what you've learned so far
2. Identifying the most important facts and open questions
3. Starting fresh with a focused approach

Key things to preserve:
- Current working hypothesis
- Verified facts
- Open questions

Let go of:
- Old failed attempts
- Redundant explorations
- Conflicting information that has been resolved
"""

    def _apply_breakdown_task(self, context: Dict[str, Any]) -> str:
        """Apply task breakdown strategy."""
        return """
**Task Breakdown Recommended**

The task seems too large or complex. Try:
1. Identify the smallest subtask you can complete now
2. Define clear success criteria for that subtask
3. Complete it and verify before moving on
4. Build up to the full solution incrementally

Ask yourself:
- What is the absolute minimum I need to do next?
- Can I verify this small piece works?
- What would make progress visible?
"""

    def _apply_ask_for_help(self, context: Dict[str, Any]) -> str:
        """Apply ask for help strategy (triggers reasoning function)."""
        return """
**Call the reasoning() function**

You seem uncertain or stuck. Use the reasoning() function to:
1. Analyze what you're observing
2. Generate hypotheses about the problem
3. Get recommended actions
4. Identify risks

Call: reasoning(observation="Describe what you see and what's confusing you")

This will provide structured guidance for your next steps.
"""

    def _apply_verify_state(self, context: Dict[str, Any]) -> str:
        """Apply state verification strategy."""
        return """
**State Verification Recommended**

Before proceeding, verify your current understanding:
1. Re-read the original task carefully
2. Check what files actually exist (not what you think exists)
3. Verify your last action had the expected effect
4. Confirm no unintended side effects occurred

Verification checklist:
- [ ] Task requirements understood
- [ ] Current directory confirmed
- [ ] Files read are correct
- [ ] Last edit was applied correctly
- [ ] No files were accidentally modified
"""

    def _apply_try_alternative(self, context: Dict[str, Any]) -> str:
        """Apply try alternative strategy."""
        return """
**Alternative Approach Recommended**

Your current approach isn't working. Consider:
1. What assumption might be wrong?
2. Is there a completely different way to solve this?
3. Can you work backwards from the expected output?
4. Is there a simpler solution you're overlooking?

Think outside the box:
- Look at the problem from a different angle
- Consider what the task is really asking for
- Check if there's a standard pattern or tool for this
"""

    def _apply_reset_and_retry(self, context: Dict[str, Any]) -> str:
        """Apply reset and retry strategy."""
        return """
**Reset and Retry Recommended**

This subtask has become too tangled. Consider:
1. What was the state before you started this part?
2. Can you revert and try a different path?
3. What have you learned that can guide a fresh attempt?

Fresh start approach:
- Identify what definitely works
- Discard approaches that failed
- Apply lessons learned
- Try the cleanest, simplest solution now
"""

    def _apply_external_search(self, context: Dict[str, Any]) -> str:
        """Apply external search strategy."""
        return """
**External Search Recommended**

You may need information not available in the current context:
1. Search the web for relevant documentation
2. Look up standard solutions to this type of problem
3. Check if there are known patterns for this task
4. Research the specific technologies involved

Use web search to:
- Find documentation for unfamiliar tools
- Look up error messages
- Find examples of similar solutions
- Understand best practices
"""

    def get_status_report(self) -> str:
        """Get current error detection status."""
        lines = [
            "=== Error Detector Status ===",
            f"Iterations: {self.state.iterations}",
            f"Messages sent: {self.state.messages_sent}",
            f"Tool calls: {self.state.tool_calls_made}",
            f"Unique files: {len(self.state.unique_files_read)}",
            f"Completion attempts: {self.state.completion_attempts}",
            f"Hypothesis changes: {self.state.hypothesis_changes}",
            f"Errors detected: {len(self.errors_detected)}",
        ]

        if self.errors_detected:
            lines.append("\nRecent errors:")
            for e in self.errors_detected[-3:]:
                lines.append(f"  - {e.error_type.name}: {e.description}")

        return "\n".join(lines)
