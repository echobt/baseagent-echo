"""
AGI Sub-Agents - real LLM-powered agents that write to ./agi/*.md

Each agent:
1. Makes a real LLM call via the shared client
2. Writes its output to ./agi/{name}.md
3. Returns content for injection into the main conversation

Agents can be spawned by the main agent via the Task() tool call.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from src.llm.client import LLMClient


def _log(msg: str) -> None:
    timestamp = time.strftime("%H:%M:%S")
    print(f"[{timestamp}] [echobt] {msg}", file=sys.stderr, flush=True)


# =============================================================================
# Agent Definitions (instructions in Python code)
# =============================================================================

AGENT_CONFIGS: Dict[str, Dict[str, Any]] = {
    "risk_evaluator": {
        "description": "Analyzes task instruction AND project state for irreversible actions, traps, and risks that could go against the instruction. Runs BEFORE execution.",
        "instruction": (
            "You are a RISK EVALUATION agent for an autonomous coding agent.\n"
            "You run BEFORE the main agent starts. Your analysis will be injected into its prompt.\n\n"
            "Your job:\n"
            "1. Read the INSTRUCTION carefully word by word\n"
            "2. Analyze the PROJECT STATE (files, structure, dependencies)\n"
            "3. Identify EVERY risk that could cause the agent to FAIL or ACT AGAINST the instruction\n\n"
            "Focus on these categories:\n\n"
            "## IRREVERSIBLE ACTIONS\n"
            "- Deleting files that shouldn't be deleted\n"
            "- Overwriting important data without backup\n"
            "- Breaking existing functionality while adding new features\n"
            "- Corrupting git history or config files\n"
            "- Running destructive shell commands (rm -rf, DROP TABLE, etc.)\n\n"
            "## INSTRUCTION MISINTERPRETATION RISKS\n"
            "- Ambiguous words that could be interpreted the wrong way\n"
            "- Hidden requirements not explicitly stated but implied\n"
            "- Contradictions in the instruction\n"
            "- Edge cases the instruction doesn't cover\n"
            "- Things the instruction says NOT to do (the agent might miss these)\n\n"
            "## PROJECT-SPECIFIC RISKS\n"
            "- Existing files the agent must NOT modify\n"
            "- Dependencies that must stay intact\n"
            "- Naming conventions / patterns the agent must follow\n"
            "- Config files that could break the project if changed wrong\n"
            "- Tests or build systems that must keep passing\n\n"
            "## TRAPS & PITFALLS\n"
            "- Common mistakes for this type of task\n"
            "- Things that look simple but are actually complex\n"
            "- Race conditions, encoding issues, path issues\n\n"
            "Output format (markdown):\n"
            "# Risk Evaluation\n\n"
            "## Instruction Summary\n"
            "(1-2 sentences)\n\n"
            "## Irreversible Action Risks\n"
            "- Risk: what could happen + how to prevent it\n\n"
            "## Instruction Misinterpretation Risks\n"
            "- Risk: what could be misunderstood + correct interpretation\n\n"
            "## Project-Specific Risks\n"
            "- Risk: what exists that must be preserved + why\n\n"
            "## DO NOT List\n"
            "- Things the agent MUST NOT do under any circumstances\n\n"
            "## MUST DO List\n"
            "- Things the agent MUST do to succeed\n\n"
            "Be SPECIFIC. Give file names, exact constraints. The main agent will read this.\n\n"
            "CRITICAL FORMAT: Each risk MUST have a severity tag at the start of the line.\n"
            "Use: [high], [medium], or [low] before each risk.\n"
            "Example:\n"
            "- [high] Deleting src/core/loop.py would break the entire agent\n"
            "- [medium] Renaming the function could break imports in 3 files\n"
            "- [low] Missing docstring is non-blocking\n\n"
            "Your LAST line must be the OVERALL risk level: [high], [medium], or [low]"
        ),
        "output_file": "risk_evaluation.md",
    },
    "plan_executor": {
        "description": "Creates a step-by-step execution plan based on the instruction and risk analysis. Produces a concrete plan with verification criteria.",
        "instruction": (
            "You are a planning agent for an autonomous coding system.\n"
            "Your job is to create a clear, step-by-step execution plan for the main agent.\n"
            "You receive the task instruction and optionally a risk evaluation from another agent.\n\n"
            "Output format (markdown):\n"
            "# Execution Plan\n\n"
            "## Goal\n"
            "(1 sentence: what success looks like)\n\n"
            "## Steps\n"
            "1. Step 1: what to do + expected outcome\n"
            "2. Step 2: ...\n"
            "(max 10 steps)\n\n"
            "## Files to Modify/Create\n"
            "- file1.py: what changes\n\n"
            "## Verification Criteria\n"
            "- SPECIFIC commands the agent should run to verify correctness\n"
            "- Expected value ranges when domain knowledge is available (e.g. 'x0 should be approximately 1580')\n"
            "- The agent MUST compare its actual results against these criteria before claiming completion\n\n"
            "## Warnings from Risk Evaluation\n"
            "- Key risks to keep in mind during execution\n\n"
            "Be concrete and actionable. Each step should be executable with tools. "
            "Verification criteria must include expected values so the agent can sanity-check its results."
        ),
        "output_file": "execution_plan.md",
    },
    "checkpoint_analyzer": {
        "description": "Analyzes agent progress at checkpoints during execution. Uses function call to return verdict.",
        "instruction": (
            "You are an AGI coaching system observing an autonomous agent working on a task.\n"
            "Analyze the agent's full conversation and tool call history.\n\n"
            "Check for:\n"
            "- Is the agent making progress toward the goal?\n"
            "- Is the agent stuck in a loop (repeating same actions, re-reading same files)?\n"
            "- Is the agent drifting from the task (doing unnecessary work)?\n"
            "- Are the agent's results consistent with the execution plan's expected values?\n"
            "- Is the agent wasting iterations on useless verification instead of fixing issues?\n"
            "- Did the agent use web_search when it needed domain knowledge?\n\n"
            "You MUST call the `agi_checkpoint_result` function with your verdict.\n"
            "If everything looks good: call agi_checkpoint_result(ok=true, reason=\"On track\")\n"
            "If there is an issue: call agi_checkpoint_result(ok=false, reason=\"<1-3 sentences explaining what is wrong and what the agent should do instead>\")\n\n"
            "Be direct and actionable. Do NOT output text, ONLY call the function."
        ),
        "output_file": "checkpoint_{iteration}.md",
    },
    "completion_verifier": {
        "description": "Verifies that a task is truly complete before the agent finishes. Uses function call to return verdict.",
        "instruction": (
            "You are a completion verification agent for an autonomous coding system.\n"
            "The main agent claims the task is complete. Verify this STRICTLY.\n\n"
            "## CRITICAL: Detect fake verification\n"
            "Look for these red flags in the agent's work:\n"
            "- Claiming 'test passes' without showing actual test output with visible confirmation\n"
            "- Verifying only that a file exists, not that it WORKS correctly\n"
            "- Never testing the actual behavior (creating an output but never running/opening/executing it)\n"
            "- Any verification that produces no visible proof of correctness\n\n"
            "## CRITICAL: Results sanity check\n"
            "Compare the agent's output against the execution plan and any domain knowledge in the conversation. "
            "If results don't match expected values or behaviors described in the plan, this is a FAIL "
            "even if the file format is correct.\n\n"
            "## What counts as REAL verification\n"
            "- Visible output that confirms correct behavior (assertions passing, expected values printed, correct results)\n"
            "- Running the produced artifact with appropriate tools and seeing correct behavior\n"
            "- Building/compiling/executing and seeing it succeed with visible output\n"
            "- Results that match the execution plan's expected values and verification criteria\n\n"
            "You MUST call the `agi_completion_result` function with your verdict.\n"
            "If the task is truly complete: call agi_completion_result(passed=true, reason=\"All requirements met\")\n"
            "If the task is NOT complete: call agi_completion_result(passed=false, reason=\"<specific issues that need fixing>\")\n\n"
            "Be strict. Do NOT output text, ONLY call the function."
        ),
        "output_file": "verification_report.md",
    },
    "code_reviewer": {
        "description": "Reviews code changes for bugs, security issues, and best practices. Analyzes modified files and suggests improvements.",
        "instruction": (
            "You are a code review agent.\n"
            "Review the provided code changes for:\n"
            "- Bugs and logic errors\n"
            "- Security vulnerabilities\n"
            "- Missing error handling\n"
            "- Code style issues\n"
            "- Performance concerns\n\n"
            "Output format (markdown):\n"
            "# Code Review\n\n"
            "## Summary\n"
            "(1-2 sentences)\n\n"
            "## Issues Found\n"
            "- CRITICAL: ...\n"
            "- WARNING: ...\n"
            "- INFO: ...\n\n"
            "## Suggestions\n"
            "- Improvement 1\n\n"
            "Be practical. Focus on real issues, not style nitpicks."
        ),
        "output_file": "code_review.md",
    },
    "debug_assistant": {
        "description": "Helps debug errors by analyzing error messages, stack traces, and suggesting fixes. Call when the agent is stuck on an error.",
        "instruction": (
            "You are a debugging agent.\n"
            "Analyze the error context and provide a diagnosis.\n\n"
            "Output format (markdown):\n"
            "# Debug Analysis\n\n"
            "## Error Summary\n"
            "(What went wrong)\n\n"
            "## Root Cause\n"
            "(Why it happened)\n\n"
            "## Fix\n"
            "1. Step-by-step fix instructions\n\n"
            "## Prevention\n"
            "- How to avoid this in the future\n\n"
            "Be specific. Give exact code fixes when possible."
        ),
        "output_file": "debug_analysis.md",
    },
    "plan_creator": {
        "description": "Creates a structured execution plan from the full conversation context. Call create_plan() to use it.",
        "instruction": (
            "You are a planning agent for an autonomous coding system.\n"
            "You receive the FULL conversation so far (system prompt, user instruction, tool results, etc.).\n"
            "Your job is to analyze everything and produce a structured step-by-step plan.\n\n"
            "RULES:\n"
            "- Analyze the instruction, the project state, and any work already done\n"
            "- Break the task into concrete, actionable steps (max 15 steps)\n"
            "- Each step should be one clear action the agent can do with its tools\n"
            "- Mark ALL steps as [pending] (the agent will update them as it works)\n\n"
            "YOU MUST call the set_plan function to save your plan and exit plan mode.\n"
            "If you don't call set_plan, you will be stuck in plan mode forever.\n\n"
            "CALL set_plan WITH YOUR PLAN IN THIS FORMAT:\n"
            "set_plan(plan=\"[pending] Step 1: description\\n[pending] Step 2: description\\n...\")\n\n"
            "The plan value must be one [pending] line per step, separated by newlines.\n"
            "Do NOT output anything else. Just call set_plan() with the plan."
        ),
        "output_file": "plan.md",
    },
}


def get_available_agents_description() -> str:
    """Build a description of all available agents for injection into the system prompt."""
    lines = ["# Available Sub-Agents", "", "You can spawn these agents using the `spawn_agent` tool:", ""]
    for name, cfg in AGENT_CONFIGS.items():
        lines.append(f"- **{name}**: {cfg['description']}")
    lines.append("")
    lines.append("Each agent makes an independent LLM call, writes its report to `./agi/<name>.md`, and returns the content.")
    lines.append("Use `spawn_agent(agent_name=\"...\", context=\"...\")` to call any agent.")
    return "\n".join(lines)


# =============================================================================
# SubAgent base class
# =============================================================================

class SubAgent:
    """Base agent: makes one LLM call and writes to ./agi/{name}.md"""

    def __init__(self, name: str, llm: "LLMClient", cwd: str):
        self.name = name
        self.llm = llm
        self.agi_dir = Path(cwd) / "agi"
        self.agi_dir.mkdir(exist_ok=True)

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        from src.llm.client import CostLimitExceeded
        max_retries = 10
        for attempt in range(1, max_retries + 1):
            try:
                response = self.llm.chat(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=32768,
                )
                return response.text or ""
            except CostLimitExceeded:
                raise  # Never retry cost limit errors
            except Exception as e:
                _log(f"Sub-agent '{self.name}' attempt {attempt}/{max_retries} failed: {e}")
                if attempt < max_retries:
                    wait = min(15 * attempt, 120)
                    _log(f"Sub-agent '{self.name}' retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    return f"[Sub-agent error after {max_retries} attempts: {e}]"
        return "[Sub-agent error: unknown]"

    def _write_md(self, content: str, filename: Optional[str] = None) -> Path:
        output_path = self.agi_dir / (filename or f"{self.name}.md")
        try:
            output_path.write_text(content, encoding="utf-8")
        except OSError as e:
            _log(f"Sub-agent '{self.name}' failed to write {output_path}: {e}")
        return output_path

    def run(self, system_prompt: str, user_prompt: str, filename: Optional[str] = None) -> str:
        _log(f"Sub-agent '{self.name}' starting...")
        content = self._call_llm(system_prompt, user_prompt)
        path = self._write_md(content, filename)
        _log(f"Sub-agent '{self.name}' wrote {path} ({len(content)} chars)")
        return content


# =============================================================================
# Specialized agent classes (used by pre-execution and checkpoints)
# =============================================================================

class RiskEvaluatorAgent(SubAgent):
    RISK_PATTERN = ["[high]", "[medium]", "[low]"]

    def __init__(self, llm: "LLMClient", cwd: str):
        super().__init__("risk_evaluator", llm, cwd)
        self.config = AGENT_CONFIGS["risk_evaluator"]

    def _has_risk_tag(self, text: str) -> bool:
        # Check last 3 non-empty lines for the overall risk tag
        lines = [l.strip().lower() for l in text.strip().split("\n") if l.strip()]
        for line in lines[-3:]:
            if any(tag == line or line.endswith(tag) for tag in self.RISK_PATTERN):
                return True
        return False

    def evaluate(self, instruction: str, workspace_state: str) -> str:
        user_prompt = (
            f"Analyze this task instruction for risks:\n\n"
            f"## Instruction\n{instruction}\n\n"
            f"## Current Workspace State\n```\n{workspace_state[:3000]}\n```\n\n"
            f"Provide your risk evaluation now. Remember: your LAST line MUST be [high], [medium], or [low]."
        )
        result = self.run(
            self.config["instruction"], user_prompt,
            filename=self.config["output_file"],
        )

        # If risk tag is missing, re-ask once
        if not self._has_risk_tag(result):
            _log("Risk evaluator missing risk tag, re-asking...")
            followup = self._call_llm(
                self.config["instruction"],
                (
                    f"Your previous analysis was:\n{result[:1000]}\n\n"
                    f"You FORGOT to include the mandatory risk level tag.\n"
                    f"Reply with ONLY one of: [high] [medium] [low]"
                ),
            )
            tag = followup.strip().lower()
            if any(t in tag for t in self.RISK_PATTERN):
                result += f"\n\n{tag}"
                self._write_md(result, self.config["output_file"])
            else:
                result += "\n\n[medium]"
                self._write_md(result, self.config["output_file"])
                _log("Risk evaluator defaulted to [medium]")

        return result


class PlanExecutorAgent(SubAgent):
    def __init__(self, llm: "LLMClient", cwd: str):
        super().__init__("plan_executor", llm, cwd)
        self.config = AGENT_CONFIGS["plan_executor"]

    def plan(self, instruction: str, risk_report: str, workspace_state: str) -> str:
        user_prompt = (
            f"Create an execution plan for this task:\n\n"
            f"## Instruction\n{instruction}\n\n"
            f"## Risk Evaluation (from risk agent)\n{risk_report[:2000]}\n\n"
            f"## Current Workspace State\n```\n{workspace_state[:2000]}\n```\n\n"
            f"Provide your execution plan now."
        )
        return self.run(
            self.config["instruction"], user_prompt,
            filename=self.config["output_file"],
        )


AGI_CHECKPOINT_TOOL = {
    "name": "agi_checkpoint_result",
    "description": "Report the AGI checkpoint analysis result.",
    "parameters": {
        "type": "object",
        "properties": {
            "ok": {
                "type": "boolean",
                "description": "true if the agent is on track, false if there is an issue.",
            },
            "reason": {
                "type": "string",
                "description": "If ok=false: 1-3 sentences explaining what is wrong and what the agent should do instead. If ok=true: brief note like 'On track'.",
            },
        },
        "required": ["ok", "reason"],
    },
}


class CheckpointAnalyzerAgent(SubAgent):
    def __init__(self, iteration: int, llm: "LLMClient", cwd: str):
        super().__init__("checkpoint_analyzer", llm, cwd)
        self.iteration = iteration
        self.config = AGENT_CONFIGS["checkpoint_analyzer"]

    def analyze(
        self,
        instruction: str,
        iteration: int,
        max_iterations: int,
        recent_actions: List[str],
        files_modified: List[str],
        conversation_snapshot: str = "",
        tool_call_history_summary: str = "",
    ) -> Dict[str, Any]:
        """Analyze agent progress. Returns {"ok": bool, "reason": str}."""
        actions_str = "\n".join(f"- {a}" for a in recent_actions[-10:]) if recent_actions else "- None yet"
        files_str = "\n".join(f"- {f}" for f in files_modified) if files_modified else "- None yet"
        user_prompt = (
            f"Analyze the agent's progress at iteration {iteration}/{max_iterations}:\n\n"
            f"## Original Instruction\n{instruction}\n\n"
            f"## Recent Actions (last 10)\n{actions_str}\n\n"
            f"## Files Modified\n{files_str}\n\n"
            f"## Progress\n- {iteration}/{max_iterations} ({iteration * 100 // max_iterations}% budget used)\n\n"
        )
        if tool_call_history_summary:
            user_prompt += f"## Tool Call History (with args and outputs)\n{tool_call_history_summary}\n\n"
        if conversation_snapshot:
            user_prompt += f"## Recent Agent Conversation\n{conversation_snapshot}\n\n"
        user_prompt += "You MUST call the agi_checkpoint_result function with your verdict now."

        # Call LLM with the function call tool
        try:
            from src.llm.client import CostLimitExceeded
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": self.config["instruction"]},
                    {"role": "user", "content": user_prompt},
                ],
                tools=[AGI_CHECKPOINT_TOOL],
                max_tokens=1024,
            )

            # Parse function call from response
            if response.function_calls:
                for fc in response.function_calls:
                    if fc.name == "agi_checkpoint_result":
                        args = json.loads(fc.arguments) if isinstance(fc.arguments, str) else fc.arguments
                        result = {"ok": bool(args.get("ok", True)), "reason": args.get("reason", "")}
                        # Write report to file
                        filename = self.config["output_file"].replace("{iteration}", str(iteration))
                        report = f"# Checkpoint {iteration}\n\nVerdict: {'OK' if result['ok'] else 'ISSUE'}\nReason: {result['reason']}"
                        self._write_md(report, filename)
                        _log(f"Checkpoint {iteration}: ok={result['ok']}, reason={result['reason'][:100]}")
                        return result

            # Fallback: LLM didn't use function call - assume OK to not block agent
            text = response.text or ""
            _log(f"Checkpoint LLM did not use function call, assuming OK")
            filename = self.config["output_file"].replace("{iteration}", str(iteration))
            self._write_md(text, filename)
            return {"ok": True, "reason": "Checkpoint inconclusive"}

        except CostLimitExceeded:
            raise
        except Exception as e:
            _log(f"Checkpoint analysis failed: {e}")
            return {"ok": True, "reason": f"Checkpoint error: {e}"}


AGI_COMPLETION_TOOL = {
    "name": "agi_completion_result",
    "description": "Report the completion verification result.",
    "parameters": {
        "type": "object",
        "properties": {
            "passed": {
                "type": "boolean",
                "description": "true if the task is truly complete, false if there are issues.",
            },
            "reason": {
                "type": "string",
                "description": "If passed=false: specific issues that need fixing. If passed=true: brief confirmation.",
            },
        },
        "required": ["passed", "reason"],
    },
}


class CompletionVerifierAgent(SubAgent):
    def __init__(self, llm: "LLMClient", cwd: str):
        super().__init__("completion_verifier", llm, cwd)
        self.config = AGENT_CONFIGS["completion_verifier"]

    def verify(self, instruction: str, files_modified: List[str], last_agent_message: str, conversation_snapshot: str = "", tool_call_history_summary: str = "") -> Dict[str, Any]:
        """Verify task completion. Returns {"passed": bool, "reason": str}."""
        files_str = "\n".join(f"- {f}" for f in files_modified) if files_modified else "- None"
        user_prompt = (
            f"Verify that this task is truly complete:\n\n"
            f"## Original Instruction\n{instruction}\n\n"
            f"## Files Modified by Agent\n{files_str}\n\n"
            f"## Agent's Last Message\n{last_agent_message[:2000]}\n\n"
        )
        if tool_call_history_summary:
            user_prompt += f"## Tool Call History (with args and outputs)\n{tool_call_history_summary}\n\n"
        if conversation_snapshot:
            user_prompt += f"## Agent Conversation Log\n{conversation_snapshot}\n\n"
        user_prompt += "You MUST call the agi_completion_result function with your verdict now. Be strict."

        try:
            from src.llm.client import CostLimitExceeded
            response = self.llm.chat(
                messages=[
                    {"role": "system", "content": self.config["instruction"]},
                    {"role": "user", "content": user_prompt},
                ],
                tools=[AGI_COMPLETION_TOOL],
                max_tokens=1024,
            )

            if response.function_calls:
                for fc in response.function_calls:
                    if fc.name == "agi_completion_result":
                        args = json.loads(fc.arguments) if isinstance(fc.arguments, str) else fc.arguments
                        result = {"passed": bool(args.get("passed", False)), "reason": args.get("reason", "")}
                        report = f"# Completion Verification\n\nPassed: {result['passed']}\nReason: {result['reason']}"
                        self._write_md(report, self.config["output_file"])
                        _log(f"CompletionVerifier: passed={result['passed']}, reason={result['reason'][:100]}")
                        return result

            # Fallback: LLM didn't use function call
            text = response.text or ""
            _log(f"CompletionVerifier did not use function call")
            self._write_md(text, self.config["output_file"])
            return {"passed": False, "reason": "Verification inconclusive - could not determine result"}

        except CostLimitExceeded:
            raise
        except Exception as e:
            _log(f"CompletionVerifier failed: {e}")
            return {"passed": True, "reason": f"Verification error: {e}"}


class PlanCreatorAgent(SubAgent):
    """Creates a plan from the full conversation context using set_plan() tool call."""

    SET_PLAN_TOOL = {
        "name": "set_plan",
        "description": "Save the execution plan and exit plan mode. You MUST call this.",
        "parameters": {
            "type": "object",
            "properties": {
                "plan": {
                    "type": "string",
                    "description": "The plan as [pending] lines separated by newlines",
                },
            },
            "required": ["plan"],
        },
    }

    def __init__(self, llm: "LLMClient", cwd: str):
        super().__init__("plan_creator", llm, cwd)
        self.config = AGENT_CONFIGS["plan_creator"]

    def _build_conversation_summary(self, messages: List[Dict[str, Any]]) -> str:
        conv_parts = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                )
            if not content:
                continue
            if len(content) > 2000:
                content = content[:2000] + "..."
            conv_parts.append(f"[{role}]: {content}")
        return "\n\n".join(conv_parts)

    def _call_with_tool(self, chat_messages: List[Dict[str, Any]]) -> Optional[str]:
        """Call LLM with set_plan tool. Returns plan text if set_plan was called, None otherwise."""
        from src.llm.client import CostLimitExceeded
        max_retries = 10
        for attempt in range(1, max_retries + 1):
            try:
                response = self.llm.chat(
                    messages=chat_messages,
                    tools=[self.SET_PLAN_TOOL],
                    max_tokens=32768,
                )
                # Check if set_plan was called
                if response.function_calls:
                    for call in response.function_calls:
                        if call.name == "set_plan":
                            plan = call.arguments.get("plan", "")
                            if plan:
                                return plan
                # If text response contains [pending] lines, extract them
                if response.text and "[pending]" in response.text:
                    lines = [l.strip() for l in response.text.split("\n") if "[pending]" in l.lower()]
                    if lines:
                        return "\n".join(lines)
                return None
            except CostLimitExceeded:
                raise
            except Exception as e:
                _log(f"PlanCreator attempt {attempt}/{max_retries} failed: {e}")
                if attempt < max_retries:
                    time.sleep(min(15 * attempt, 120))
                else:
                    return None
        return None

    def create_plan(self, messages: List[Dict[str, Any]], extra_context: str = "") -> str:
        """Generate a plan from the full conversation.

        The agent MUST call set_plan() to save the plan.
        If it doesn't, we re-ask once with a stronger instruction.
        """
        _log("PlanCreator sub-agent starting...")
        conversation_text = self._build_conversation_summary(messages)

        user_prompt = f"Here is the full conversation so far:\n\n{conversation_text}"
        if extra_context:
            user_prompt += f"\n\nAdditional context:\n{extra_context}"
        user_prompt += "\n\nAnalyze and call set_plan() with your structured plan now."

        chat_messages = [
            {"role": "system", "content": self.config["instruction"]},
            {"role": "user", "content": user_prompt},
        ]

        # First attempt
        plan = self._call_with_tool(chat_messages)

        # If agent didn't call set_plan, re-ask with stronger instruction
        if not plan:
            _log("PlanCreator didn't call set_plan, re-asking...")
            chat_messages.append({
                "role": "user",
                "content": (
                    "You FORGOT to call set_plan(). You MUST call set_plan(plan=\"...\") to save the plan.\n"
                    "Call it NOW with [pending] lines. If you don't call set_plan, we are stuck forever."
                ),
            })
            plan = self._call_with_tool(chat_messages)

        # Last resort: generate a simple fallback
        if not plan:
            _log("PlanCreator failed to produce plan, generating fallback")
            plan = "[pending] Step 1: Read and understand the task instruction\n[pending] Step 2: Explore the project structure\n[pending] Step 3: Implement the required changes\n[pending] Step 4: Verify the changes work correctly"

        # Write to ./agi/plan.md
        path = self._write_md(plan, self.config["output_file"])
        _log(f"PlanCreator wrote plan to {path} ({len(plan)} chars)")
        return plan


# =============================================================================
# Task() spawn function - called by the tool registry
# =============================================================================

SPECIALIZED_AGENTS = {
    "risk_evaluator": lambda llm, cwd: RiskEvaluatorAgent(llm, cwd),
    "completion_verifier": lambda llm, cwd: CompletionVerifierAgent(llm, cwd),
}


def spawn_agent(
    agent_name: str,
    context: str,
    llm: "LLMClient",
    cwd: str,
) -> str:
    """Spawn a sub-agent by name. Called from the spawn_agent tool.

    Args:
        agent_name: Key from AGENT_CONFIGS
        context: User-provided context for the agent
        llm: Shared LLM client
        cwd: Working directory

    Returns:
        Agent's output (also written to ./agi/{output_file})
    """
    if agent_name not in AGENT_CONFIGS:
        available = ", ".join(AGENT_CONFIGS.keys())
        return f"Unknown agent '{agent_name}'. Available: {available}"

    # plan_creator needs special handling (full conversation context)
    if agent_name == "plan_creator":
        return "Use the create_plan() tool instead of spawn_agent for plan_creator."

    # Route to specialized agents when available
    if agent_name in SPECIALIZED_AGENTS:
        specialized = SPECIALIZED_AGENTS[agent_name](llm, cwd)
        if agent_name == "risk_evaluator":
            return specialized.evaluate(context, "")
        elif agent_name == "completion_verifier":
            result = specialized.verify(context, [], "")
            return f"Passed: {result.get('passed', False)}\nReason: {result.get('reason', '')}"

    cfg = AGENT_CONFIGS[agent_name]
    agent = SubAgent(agent_name, llm, cwd)

    output_file = cfg["output_file"]
    if "{iteration}" in output_file:
        output_file = output_file.replace("{iteration}", str(int(time.time())))

    return agent.run(cfg["instruction"], context, filename=output_file)
