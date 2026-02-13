"""
Main agent loop - the heart of the SuperAgent system.

Implements the agentic loop that:
1. Receives instruction via --instruction argument
2. Calls LLM with tools (using Chutes API)
3. Executes tool calls
4. Loops until task is complete
5. Emits JSONL events throughout

Context management strategy:
- Token-based overflow detection (not message count)
- Tool output pruning (clear old outputs first)
- AI compaction when needed (summarize conversation)
- Stable system prompt for cache hits
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.core.compaction import (
    manage_context,
)
from src.llm.client import CostLimitExceeded, LLMError
from src.output.jsonl import (
    ItemCompletedEvent,
    ItemStartedEvent,
    ThreadStartedEvent,
    TurnCompletedEvent,
    TurnFailedEvent,
    TurnStartedEvent,
    emit,
    make_agent_message_item,
    make_command_execution_item,
    next_item_id,
    reset_item_counter,
)
from src.prompts.system import get_system_prompt
from src.utils.truncate import middle_out_truncate

# AGI Orchestration imports
from src.agi.orchestrator import create_agi_orchestrator
from src.agi.errors import ErrorDetector, RecoveryStrategy
from src.agi.quality_harness import QualityHarness
from src.agi.reasoning import ReasoningStepType
from src.agi.verification import VerificationAgent
from src.agi.sub_agents import (
    RiskEvaluatorAgent,
    PlanExecutorAgent,
    CheckpointAnalyzerAgent,
    CompletionVerifierAgent,
    get_available_agents_description,
)

if TYPE_CHECKING:
    from src.llm.client import LLMClient
    from src.tools.registry import ToolRegistry


def _log(msg: str) -> None:
    """Log to stderr."""
    timestamp = time.strftime("%H:%M:%S")
    print(f"[{timestamp}] [echobt] {msg}", file=sys.stderr, flush=True)


ARTIFACTS_DIR = Path("/tmp/agent/artifacts")


def _ensure_artifacts_dir() -> Path:
    """Create and return the artifacts directory."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACTS_DIR


def _save_artifact(filename: str, content: str) -> Path:
    """Save content to an artifact file. Returns the path."""
    d = _ensure_artifacts_dir()
    p = d / filename
    p.write_text(content, encoding="utf-8")
    return p


def _write_conversation_snapshot(messages: List[Dict[str, Any]], max_messages: int = 20) -> str:
    """Write recent conversation to an artifact file and return the content."""
    recent = messages[-max_messages:]
    parts = []
    for msg in recent:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
        if not content:
            continue
        if len(content) > 3000:
            content = content[:3000] + "\n[...truncated...]"
        parts.append(f"### [{role}]\n{content}")
    snapshot = "\n\n---\n\n".join(parts)
    _save_artifact("conversation_snapshot.md", snapshot)
    return snapshot


def _write_tool_history_artifact(tool_call_history: List[Dict[str, Any]], last_n: int = 30) -> str:
    """Write recent tool call history to artifact and return summary string."""
    recent = tool_call_history[-last_n:]
    parts = []
    for entry in recent:
        status = "OK" if entry["success"] else "FAIL"
        args_str = ", ".join(f'{k}="{v}"' for k, v in entry["args_summary"].items())
        output_preview = entry["output_preview"].replace("\n", "\\n")
        parts.append(
            f"### Iteration {entry['iteration']}: {entry['tool']} [{status}]\n"
            f"Args: {args_str}\n"
            f"Output: {output_preview}"
        )
    summary = "\n\n".join(parts)
    _save_artifact("tool_call_history.md", summary)
    return summary



# ============================================================================
# AGI Coaching helpers
# ============================================================================

def _extract_plan_criteria(plan_report: str) -> str:
    """Extract Verification Criteria and Warnings sections from execution plan."""
    sections = []
    current_section = None
    current_lines = []

    for line in plan_report.split("\n"):
        stripped = line.strip()
        if stripped.startswith("## Verification") or stripped.startswith("## Warnings"):
            if current_section and current_lines:
                sections.append(f"## {current_section}\n" + "\n".join(current_lines))
            current_section = stripped.lstrip("#").strip()
            current_lines = []
        elif stripped.startswith("## ") and current_section:
            if current_lines:
                sections.append(f"## {current_section}\n" + "\n".join(current_lines))
            current_section = None
            current_lines = []
        elif current_section:
            current_lines.append(line)

    if current_section and current_lines:
        sections.append(f"## {current_section}\n" + "\n".join(current_lines))

    return "\n\n".join(sections) if sections else ""


def _build_full_conversation_artifact(
    messages: List[Dict[str, Any]],
    tool_call_history: List[Dict[str, Any]],
    instruction: str,
    iteration: int,
    max_iterations: int,
    files_modified: List[Path],
) -> str:
    """Build a full conversation log artifact with instruction, agent messages, and tool calls.

    Format:
    ==== INSTRUCTION ====
    ...
    ==== AGENT: doing read_file('file') ====
    Response: (truncated) ...
    ==== AGENT MESSAGE ====
    ...
    """
    parts = []

    # Header
    parts.append(f"==== INSTRUCTION ====\n{instruction}")
    parts.append(f"\n==== PROGRESS: {iteration}/{max_iterations} iterations, {len(files_modified)} files modified ====\n")

    # Build interleaved conversation from messages
    for msg in messages[1:]:  # skip system prompt
        role = msg.get("role", "")
        content = msg.get("content", "")

        if isinstance(content, list):
            content = " ".join(
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            )

        # Tool calls in assistant messages
        tool_calls = msg.get("tool_calls", [])

        if role == "assistant":
            if tool_calls:
                calls_desc = []
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    name = fn.get("name", "?")
                    args_raw = fn.get("arguments", "{}")
                    try:
                        args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
                        key_parts = []
                        for k, v in (args if isinstance(args, dict) else {}).items():
                            sv = str(v)[:100]
                            key_parts.append(f"{k}={sv}")
                        args_str = ", ".join(key_parts)
                    except Exception:
                        args_str = str(args_raw)[:150]
                    calls_desc.append(f"{name}({args_str})")
                parts.append(f"==== AGENT: {'; '.join(calls_desc)} ====")
            if content:
                truncated = content[:500] + "..." if len(content) > 500 else content
                parts.append(f"Agent says: {truncated}")

        elif role == "tool":
            truncated = content[:300] + "..." if len(content) > 300 else content
            parts.append(f"  -> Result: {truncated}")

        elif role == "user":
            if content and not content.startswith("[AGI") and not content.startswith("<system"):
                truncated = content[:300] + "..." if len(content) > 300 else content
                parts.append(f"==== USER ====\n{truncated}")

        elif role == "system" and content:
            if content.startswith("[AGI"):
                truncated = content[:200] + "..." if len(content) > 200 else content
                parts.append(f"  [system note]: {truncated}")

    full_log = "\n\n".join(parts)

    # Save as artifact
    _save_artifact("full_conversation_log.md", full_log)

    return full_log





def _run_multi_agent_verification(
    orchestrator: Any,
    ctx: Any,
    files_modified: List[Path],
) -> Dict[str, Any]:
    """Run multi-agent verification before completion. Returns dict with 'can_complete' and 'issues'."""
    issues = []

    # 1. Quality Harness (syntax, security, completeness)
    if files_modified:
        quality_report = orchestrator.run_quality_validation(files_modified)
        if not quality_report.get("can_complete", True):
            blockers = quality_report.get("blockers", [])
            for b in blockers:
                issues.append(f"Quality: {b}")

    # 2. Verification Agent (files exist, imports valid, JSON valid)
    verification_agent = orchestrator.verification_agent
    v_report = verification_agent.verify_task_completion(
        ctx.instruction, files_modified
    )
    if v_report.has_failures():
        for r in v_report.results:
            if r.status.name == "FAILED":
                issues.append(f"Verification: {r.message}")

    # 3. Reasoning Engine reflection (circular reasoning, declining confidence)
    reasoning_engine = orchestrator.reasoning_engine
    reflection = reasoning_engine.reflect_and_improve()
    if not reflection.success:
        for risk in reflection.risks_identified[:3]:
            issues.append(f"Reasoning: {risk}")

    can_complete = len(issues) == 0

    return {"can_complete": can_complete, "issues": issues}


def _add_cache_control_to_message(
    msg: Dict[str, Any],
    cache_control: Dict[str, str],
) -> Dict[str, Any]:
    """Add cache_control to a message, converting to multipart if needed."""
    content = msg.get("content")

    if isinstance(content, list):
        has_cache = any(isinstance(p, dict) and "cache_control" in p for p in content)
        if has_cache:
            return msg

        new_content = list(content)
        for i in range(len(new_content) - 1, -1, -1):
            part = new_content[i]
            if isinstance(part, dict) and part.get("type") == "text":
                new_content[i] = {**part, "cache_control": cache_control}
                break
        return {**msg, "content": new_content}

    if isinstance(content, str):
        return {
            **msg,
            "content": [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": cache_control,
                }
            ],
        }

    return msg


def _apply_caching(
    messages: List[Dict[str, Any]],
    enabled: bool = True,
) -> List[Dict[str, Any]]:
    """
    Apply prompt caching like OpenCode does:
    - Cache first 2 system messages (stable prefix)
    - Cache last 2 non-system messages (extends cache to cover conversation history)

    How Anthropic caching works:
    - Cache is based on IDENTICAL PREFIX
    - A cache_control breakpoint tells Anthropic to cache everything BEFORE it
    - By marking the last messages, we cache the entire conversation history
    - Each new request only adds new messages after the cached prefix

    Anthropic limits:
    - Maximum 4 cache_control breakpoints
    - Minimum tokens per breakpoint: 1024 (Sonnet), 4096 (Opus 4.5 on Bedrock)

    Reference: OpenCode transform.ts applyCaching()
    """
    if not enabled or not messages:
        return messages

    cache_control = {"type": "ephemeral"}

    # Separate system and non-system message indices
    system_indices = []
    non_system_indices = []

    for i, msg in enumerate(messages):
        if msg.get("role") == "system":
            system_indices.append(i)
        else:
            non_system_indices.append(i)

    # Determine which messages to cache:
    # 1. First 2 system messages (stable system prompt)
    # 2. Last 2 non-system messages (extends cache to conversation history)
    # Total: up to 4 breakpoints (Anthropic limit)
    indices_to_cache = set()

    # Add first 2 system messages
    for idx in system_indices[:2]:
        indices_to_cache.add(idx)

    # Add last 2 non-system messages
    for idx in non_system_indices[-2:]:
        indices_to_cache.add(idx)

    # Build result with cache_control added to selected messages
    result = []
    for i, msg in enumerate(messages):
        if i in indices_to_cache:
            result.append(_add_cache_control_to_message(msg, cache_control))
        else:
            result.append(msg)

    cached_system = len([i for i in indices_to_cache if i in system_indices])
    cached_final = len([i for i in indices_to_cache if i in non_system_indices])

    if indices_to_cache:
        _log(
            f"Prompt caching: {cached_system} system + {cached_final} final messages marked ({len(indices_to_cache)} breakpoints)"
        )

    return result


def run_agent_loop(
    llm: "LLMClient",
    tools: "ToolRegistry",
    ctx: Any,
    config: Dict[str, Any],
) -> None:
    """
    Run the main agent loop with full AGI capabilities.

    Args:
        llm: LLM client
        tools: Tool registry with available tools
        ctx: Agent context with instruction, shell(), done()
        config: Configuration dictionary
    """
    # Reset item counter for fresh session
    reset_item_counter()

    # Generate session ID
    session_id = f"sess_{int(time.time() * 1000)}"

    # 1. Emit thread.started
    emit(ThreadStartedEvent(thread_id=session_id))

    # 2. Emit turn.started
    emit(TurnStartedEvent())

    # 3. Build initial messages
    cwd = Path(ctx.cwd)
    system_prompt = get_system_prompt(cwd=cwd)

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ctx.instruction},
    ]

    # Expose LLM and messages to ctx so tools (create_plan, spawn_agent) can access them
    ctx._llm = llm
    ctx._messages = messages

    # 4. Get initial terminal state
    initial_result = ctx.shell("pwd && ls -la")
    max_output_tokens = config.get("max_output_tokens", 2500)
    initial_state = middle_out_truncate(initial_result.output, max_tokens=max_output_tokens)

    messages.append(
        {
            "role": "user",
            "content": f"Current directory and files:\n```\n{initial_state}\n```",
        }
    )

    # 5. Initialize tracking
    total_input_tokens = 0
    total_output_tokens = 0
    total_cached_tokens = 0
    pending_completion = False
    verification_attempts = 0
    max_verification_attempts = 3
    completion_attempts = 0  # counts every "no tool calls" response, never resets
    last_agent_message = ""
    plan_report_saved = ""  # stored for later use in verification
    files_modified: List[Path] = []  # Track modified files for quality harness

    max_iterations = config.get("max_iterations", 200)

    # 5b. Initialize AGI orchestration
    agi_enabled = config.get("agi_enabled", True)
    orchestrator = None
    error_detector = None
    quality_harness = None
    agi_analysis_interval = config.get("agi_analysis_interval", 10)

    tool_call_history: List[Dict[str, Any]] = []


    if agi_enabled:
        orchestrator = create_agi_orchestrator(llm, tools, ctx, config)
        orchestrator.initialize_task(ctx.instruction)
        error_detector = orchestrator.error_detector
        quality_harness = orchestrator.quality_harness
    cache_enabled = config.get("cache_enabled", True)

    # 5c. Inject available agents description into conversation
    if agi_enabled:
        agents_desc = get_available_agents_description()
        messages.append({
            "role": "system",
            "content": agents_desc,
        })
        _log("Injected available agents description")

    # 5d. Pre-execution agents (risk evaluation + plan) BEFORE main loop
    pre_exec_enabled = config.get("pre_execution_agents_enabled", True)
    if agi_enabled and pre_exec_enabled:
        _log("=" * 50)
        _log("PRE-EXECUTION AGENTS")
        _log("=" * 50)

        # Risk Evaluator
        _log("Running RiskEvaluator agent...")
        risk_start = time.time()
        risk_agent = RiskEvaluatorAgent(llm, ctx.cwd)
        risk_report = risk_agent.evaluate(ctx.instruction, initial_state)
        _log(f"RiskEvaluator done in {time.time() - risk_start:.1f}s")
        # Show risk summary
        for line in risk_report.split("\n"):
            line = line.strip()
            if line.startswith("[high]") or line.startswith("[medium]") or line.startswith("[low]") or line.startswith("- ["):
                pass
            elif line.startswith("##"):
                pass

        # Plan Executor (receives risk report)
        _log("Running PlanExecutor agent...")
        plan_start = time.time()
        plan_agent = PlanExecutorAgent(llm, ctx.cwd)
        plan_report = plan_agent.plan(ctx.instruction, risk_report, initial_state)
        plan_report_saved = plan_report
        _log(f"PlanExecutor done in {time.time() - plan_start:.1f}s")
        # Show plan summary
        for line in plan_report.split("\n"):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("- ") or line.startswith("##")):
                pass
        _log("=" * 50)

        # Inject both into conversation
        messages.append({
            "role": "system",
            "content": (
                f"[AGI Pre-Execution Analysis]\n\n"
                f"## Risk Evaluation\n{risk_report}\n\n"
                f"## Execution Plan\n{plan_report}"
            ),
        })
        _log("Pre-execution analysis injected into conversation")

    # 6. Main loop
    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        _log(f"Iteration {iteration}/{max_iterations}")

        try:
            # ================================================================
            # Context Management (replaces sliding window)
            # ================================================================
            # Check token usage and apply pruning/compaction if needed
            context_messages = manage_context(
                messages=messages,
                system_prompt=system_prompt,
                llm=llm,
            )

            # If compaction happened, update our messages reference
            if len(context_messages) < len(messages):
                _log(f"Context compacted: {len(messages)} -> {len(context_messages)} messages")
                messages = context_messages

            # ================================================================
            # Apply caching (system prompt only for stability)
            # ================================================================
            cached_messages = _apply_caching(context_messages, enabled=cache_enabled)

            # Get tool specs
            tool_specs = tools.get_tools_for_llm()

            # ================================================================
            # Call LLM with retry logic
            # ================================================================
            max_retries = 10
            response = None
            last_error = None

            for attempt in range(1, max_retries + 1):
                try:
                    _log(f"LLM call (attempt {attempt}/{max_retries}, {len(cached_messages)} messages)...")
                    llm_start = time.time()
                    response = llm.chat(
                        cached_messages,
                        tools=tool_specs,
                        max_tokens=config.get("max_tokens", 32768),
                        extra_body={
                            "reasoning": {"effort": config.get("reasoning_effort", "xhigh")},
                        },
                    )
                    llm_elapsed = time.time() - llm_start

                    # Track token usage from response
                    tok_info = ""
                    if hasattr(response, "tokens") and response.tokens:
                        tokens = response.tokens
                        if isinstance(tokens, dict):
                            total_input_tokens += tokens.get("input", 0)
                            total_output_tokens += tokens.get("output", 0)
                            total_cached_tokens += tokens.get("cached", 0)
                            tok_info = ""

                    _log(f"LLM ok {llm_elapsed:.1f}s reason={response.finish_reason}")
                    break  # Success, exit retry loop

                except CostLimitExceeded:
                    raise  # Don't retry cost limit errors

                except LLMError as e:
                    last_error = e
                    error_msg = str(e.message) if hasattr(e, "message") else str(e)
                    _log(f"LLM error (attempt {attempt}/{max_retries}): {e.code} - {error_msg}")

                    # Don't retry authentication errors
                    if e.code in ("authentication_error", "invalid_api_key"):
                        raise

                    # Retry all infrastructure errors (up to max_retries)
                    if attempt < max_retries:
                        wait_time = min(15 * attempt, 120)
                        _log(f"Retrying in {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        raise

                except Exception as e:
                    last_error = e
                    error_msg = str(e)
                    _log(
                        f"Unexpected error (attempt {attempt}/{max_retries}): {type(e).__name__}: {error_msg}"
                    )

                    if attempt < max_retries:
                        wait_time = min(15 * attempt, 120)
                        _log(f"Retrying in {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        raise

        except CostLimitExceeded as e:
            _log(f"Cost limit exceeded: {e}")
            emit(TurnFailedEvent(error={"message": f"Cost limit exceeded: {e}"}))
            ctx.done()
            return

        except LLMError as e:
            _log(f"LLM error (fatal): {e.code} - {e.message}")
            emit(TurnFailedEvent(error={"message": str(e)}))
            ctx.done()
            return

        except Exception as e:
            _log(f"Unexpected error (fatal): {type(e).__name__}: {e}")
            emit(TurnFailedEvent(error={"message": str(e)}))
            ctx.done()
            return

        # Process response text
        response_text = response.text or ""

        if response_text:
            last_agent_message = response_text
            # Verbose: show agent message (truncated if long)
            display_text = response_text[:500] + "..." if len(response_text) > 500 else response_text
            _log(f"Agent replied")

            # Emit agent message
            item_id = next_item_id()
            emit(ItemCompletedEvent(item=make_agent_message_item(item_id, response_text)))

        # Check for function calls
        has_function_calls = (
            response.has_function_calls()
            if hasattr(response, "has_function_calls")
            else bool(response.function_calls)
        )

        if has_function_calls:
            call_names = [c.name for c in response.function_calls]
            _log(f"Function calls: {call_names}")
        else:
            _log(f"No function calls (finish_reason={response.finish_reason})")

        if not has_function_calls:
            # No tool calls - agent thinks it's done
            _log("No tool calls in response")
            completion_attempts += 1

            # Global circuit breaker: if agent said "done" too many times total, force complete
            if completion_attempts >= 4:
                _log(f"Completion circuit breaker: agent responded without tools {completion_attempts} times, forcing completion")
                break

            if pending_completion:
                verification_attempts += 1

                # Circuit breaker: after N failed verification cycles, force complete
                if verification_attempts > max_verification_attempts:
                    _log(f"Verification circuit breaker: {verification_attempts} attempts, forcing completion")
                    break

                # Agent already self-verified once. Now run multi-agent verification.
                all_issues = []

                # 1. Run existing multi-agent verification (quality harness + reasoning)
                if orchestrator:
                    _log(f"Running multi-agent verification (attempt {verification_attempts}/{max_verification_attempts})...")
                    verification = _run_multi_agent_verification(orchestrator, ctx, files_modified)
                    if not verification["can_complete"]:
                        all_issues.extend(verification["issues"])

                # 2. Run CompletionVerifier sub-agent (real LLM call)
                if agi_enabled:
                    _log("Running CompletionVerifier sub-agent...")
                    tool_history_summary = _write_tool_history_artifact(tool_call_history)
                    full_conv_log = _build_full_conversation_artifact(
                        messages=messages,
                        tool_call_history=tool_call_history,
                        instruction=ctx.instruction,
                        iteration=iteration,
                        max_iterations=max_iterations,
                        files_modified=files_modified,
                    )
                    verifier = CompletionVerifierAgent(llm, ctx.cwd)
                    files_str_list = [str(f) for f in files_modified]
                    verify_result = verifier.verify(
                        instruction=ctx.instruction,
                        files_modified=files_str_list,
                        last_agent_message=last_agent_message,
                        conversation_snapshot=full_conv_log,
                        tool_call_history_summary=tool_history_summary,
                    )
                    if not verify_result.get("passed", False):
                        all_issues.append(f"CompletionVerifier: {verify_result.get('reason', 'Unknown issue')}")
                        _log(f"CompletionVerifier sub-agent: FAIL - {verify_result.get('reason', '')[:150]}")
                    else:
                        _log("CompletionVerifier sub-agent: PASS")

                if all_issues:
                    _log(f"Verification BLOCKED completion: {len(all_issues)} issues")
                    messages.append({"role": "assistant", "content": response_text})

                    issues_str = "\n".join(f"- {issue}" for issue in all_issues)
                    messages.append({
                        "role": "user",
                        "content": f"""<system-reminder>
# Multi-Agent Verification BLOCKED Completion (attempt {verification_attempts}/{max_verification_attempts})

The AGI verification system detected issues that must be fixed:

{issues_str}

## Original Task (re-read):
{ctx.instruction}

You MUST fix ALL issues above before completing. Do not mark task complete until all agents agree.
Do NOT repeat the same verification you already did. Take a DIFFERENT approach to fix the issues.
If your results don't match expected values, investigate WHY (check data format, units, conversion, etc.).
Use `web_search` if you need domain knowledge to understand what's wrong.
Proceed to fix the issues now.
</system-reminder>""",
                    })
                    pending_completion = False
                    continue

                _log("Task completion confirmed by all agents")
                break
            else:
                # First time without tool calls - ask for self-verification
                pending_completion = True
                messages.append({"role": "assistant", "content": response_text})

                plan_criteria = _extract_plan_criteria(plan_report_saved) if plan_report_saved else ""
                plan_section = ""
                if plan_criteria:
                    plan_section = f"""
## Your Execution Plan's Verification Criteria:
{plan_criteria}

Compare your actual results against these criteria. If they don't match, investigate why before claiming completion.
"""

                verification_prompt = f"""<system-reminder>
# Self-Verification Required - CRITICAL

You indicated the task might be complete. Before finishing, you MUST verify:

## Original Task (re-read carefully):
{ctx.instruction}
{plan_section}
## Checklist:
1. Re-read the ENTIRE original task word by word
2. For EACH requirement, verify it was completed by running REAL commands that produce VISIBLE output
3. Do NOT assume something works - actually verify the BEHAVIOR, not just that a file exists
4. If you cannot run the original test suite, write your OWN verification that tests the actual behavior
5. Check what tools are available in the environment and use them to verify
6. Compare your results against the execution plan criteria above - do they match?
7. If ANYTHING is missing or broken: fix it now
8. If a test script or validation file exists in the environment, READ ITS SOURCE CODE to understand what it actually checks, then verify your output will pass those checks.
9. If your results seem unexpected or you are unsure about domain knowledge, use web_search to verify your understanding before claiming completion.

WARNING: Empty output from a test is NOT confirmation of success. If running a test produces no output, READ the test file to understand what it checks and verify manually.
WARNING: If your results don't match what you'd expect from the task description, investigate WHY before claiming completion.

You are in HEADLESS mode - do NOT ask questions. Make reasonable decisions and proceed.
</system-reminder>"""

                messages.append({"role": "user", "content": verification_prompt})
                _log("Requesting self-verification before completion")
                continue

        # Reset pending completion flag (agent is still working)
        pending_completion = False

        # Add assistant message with tool calls
        assistant_msg: Dict[str, Any] = {"role": "assistant", "content": response_text}

        # Build tool_calls for message history
        tool_calls_data = []
        for call in response.function_calls:
            tool_calls_data.append(
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": (
                            json.dumps(call.arguments)
                            if isinstance(call.arguments, dict)
                            else call.arguments
                        ),
                    },
                }
            )

        if tool_calls_data:
            assistant_msg["tool_calls"] = tool_calls_data

        messages.append(assistant_msg)

        # AGI: Update error detector with new information
        if error_detector:
            error_detector.update(
                iteration=iteration,
                message=response_text,
                action=f"tool_calls:{[c.name for c in response.function_calls]}"
            )

        # Execute each tool call
        for call in response.function_calls:
            tool_name = call.name
            tool_args = call.arguments if isinstance(call.arguments, dict) else {}

            # Verbose: show tool call with args (truncate long values)
            args_display = {}
            for k, v in tool_args.items():
                sv = str(v)
                args_display[k] = sv[:200] + "..." if len(sv) > 200 else sv
            _log(f">>> {tool_name}")

            # Emit item.started
            item_id = next_item_id()
            emit(
                ItemStartedEvent(
                    item=make_command_execution_item(
                        item_id=item_id,
                        command=f"{tool_name}({tool_args})",
                        status="in_progress",
                    )
                )
            )

            # Execute tool
            result = tools.execute(ctx, tool_name, tool_args)

            # Track file modifications for quality harness
            if tool_name in ("write_file", "apply_patch", "hashline_edit") and result.success:
                file_path = tool_args.get("file_path", "")
                if file_path:
                    fp = Path(file_path)
                    if not fp.is_absolute():
                        fp = Path(ctx.cwd) / fp
                    if fp not in files_modified:
                        files_modified.append(fp)
                        _log(f"Tracking modified file: {fp}")

            # Truncate output using middle-out (keeps beginning and end)
            output = middle_out_truncate(result.output, max_tokens=max_output_tokens)

            # If truncated, save full output as artifact
            if output != result.output and result.output:
                artifact_name = f"tool_{iteration}_{tool_name}.txt"
                artifact_path = _save_artifact(artifact_name, result.output)
                output += f"\n\n[Full output saved to {artifact_path} - use read_file to access]"
                _log(f"Artifact saved: {artifact_path}")

            # Track tool call in history
            tool_call_history.append({
                "iteration": iteration,
                "tool": tool_name,
                "args_summary": {k: str(v)[:120] for k, v in tool_args.items()},
                "success": result.success,
                "output_preview": output[:200],
            })

            # Verbose: show tool result (truncated)
            status_icon = "OK" if result.success else "FAIL"
            _log(f"<<< {tool_name} [{status_icon}]")

            # Emit item.completed
            emit(
                ItemCompletedEvent(
                    item=make_command_execution_item(
                        item_id=item_id,
                        command=f"{tool_name}",
                        status="completed" if result.success else "failed",
                        aggregated_output=output,
                        exit_code=0 if result.success else 1,
                    )
                )
            )

            # Handle image injection
            if result.inject_content:
                # Add image to next user message
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Image from {tool_name}:"},
                            result.inject_content,
                        ],
                    }
                )

            # Add tool result to messages
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": output,
                }
            )

            # AGI: Update error detector with tool result
            if error_detector:
                file_read = tool_args.get("file_path", "") if isinstance(tool_args, dict) else ""
                update_kwargs = {
                    "tool_call": tool_name,
                    "action": f"{tool_name}:{tool_args.keys() if isinstance(tool_args, dict) else 'unknown'}",
                }
                if file_read:
                    update_kwargs["file_read"] = file_read
                error_detector.update(**update_kwargs)

        # ================================================================
        # AGI: Full checkpoint analysis every N iterations (sub-agent)
        # ================================================================
        if agi_enabled and orchestrator and iteration % agi_analysis_interval == 0:
            _log(f"AGI checkpoint at iteration {iteration} (sub-agent)")

            # Collect recent actions from error detector
            recent_actions = []
            if error_detector and hasattr(error_detector, "state"):
                recent_actions = error_detector.state.last_actions[-10:]

            files_str_list = [str(f) for f in files_modified]

            tool_history_summary = _write_tool_history_artifact(tool_call_history)
            full_conv_log = _build_full_conversation_artifact(
                messages=messages,
                tool_call_history=tool_call_history,
                instruction=ctx.instruction,
                iteration=iteration,
                max_iterations=max_iterations,
                files_modified=files_modified,
            )

            checkpoint_agent = CheckpointAnalyzerAgent(iteration, llm, ctx.cwd)
            checkpoint_result = checkpoint_agent.analyze(
                instruction=ctx.instruction,
                iteration=iteration,
                max_iterations=max_iterations,
                recent_actions=recent_actions,
                files_modified=files_str_list,
                conversation_snapshot=full_conv_log,
                tool_call_history_summary=tool_history_summary,
            )
            if checkpoint_result and not checkpoint_result.get("ok", True):
                reason = checkpoint_result.get("reason", "Unknown issue detected")
                messages.append({
                    "role": "user",
                    "content": f"<system-reminder>[AGI Coaching] {reason}</system-reminder>",
                })
                _log(f"AGI checkpoint ISSUE, coaching injected: {reason[:150]}")
            else:
                _log(f"AGI checkpoint OK at iteration {iteration}")

            # Build full conversation artifact for debugging/review
            _build_full_conversation_artifact(
                messages=messages,
                tool_call_history=tool_call_history,
                instruction=ctx.instruction,
                iteration=iteration,
                max_iterations=max_iterations,
                files_modified=files_modified,
            )
            _log(f"Full conversation artifact written to /tmp/agent/artifacts/full_conversation_log.md")

            # Web search is available via the web_search tool - the LLM decides when to use it

    # 7. Emit turn.completed
    emit(
        TurnCompletedEvent(
            usage={
                "input_tokens": total_input_tokens,
                "cached_input_tokens": total_cached_tokens,
                "output_tokens": total_output_tokens,
            }
        )
    )

    _log(f"Loop complete after {iteration} iterations")
    _log(
        f"Done. iterations={iteration}"
    )
    ctx.done()
