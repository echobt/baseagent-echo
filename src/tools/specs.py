"""Tool specifications for SuperAgent - defines JSON schemas for all tools."""

from __future__ import annotations

from typing import Any

# Shell command tool
SHELL_COMMAND_SPEC: dict[str, Any] = {
    "name": "shell_command",
    "description": """Runs a shell command and returns its output.
Always set the `workdir` param when using this tool. Do not use `cd` unless absolutely necessary.
Use `rg` (ripgrep) for searching text or files as it's much faster than grep.""",
    "parameters": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to execute",
            },
            "workdir": {
                "type": "string",
                "description": "The working directory to execute the command in",
            },
            "timeout_ms": {
                "type": "number",
                "description": "The timeout for the command in milliseconds",
            },
        },
        "required": ["command"],
    },
}

# Read file tool
READ_FILE_SPEC: dict[str, Any] = {
    "name": "read_file",
    "description": """Reads a local file with 1-indexed line numbers.
Returns file content with line numbers in format 'L{number}: {content}'.
Supports reading specific ranges with offset and limit parameters.""",
    "parameters": {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Absolute or relative path to the file",
            },
            "offset": {
                "type": "number",
                "description": "The line number to start reading from (1-indexed, default: 1)",
            },
            "limit": {
                "type": "number",
                "description": "The maximum number of lines to return (default: 2000)",
            },
        },
        "required": ["file_path"],
    },
}

# List directory tool
LIST_DIR_SPEC: dict[str, Any] = {
    "name": "list_dir",
    "description": """Lists entries in a local directory with type indicators.
Directories are marked with '/', symlinks with '@'.
Supports recursive listing with configurable depth.""",
    "parameters": {
        "type": "object",
        "properties": {
            "dir_path": {
                "type": "string",
                "description": "Absolute or relative path to the directory to list",
            },
            "offset": {
                "type": "number",
                "description": "The entry number to start listing from (1-indexed, default: 1)",
            },
            "limit": {
                "type": "number",
                "description": "The maximum number of entries to return (default: 50)",
            },
            "depth": {
                "type": "number",
                "description": "The maximum directory depth to traverse (default: 2)",
            },
        },
        "required": ["dir_path"],
    },
}

# Grep files tool
GREP_FILES_SPEC: dict[str, Any] = {
    "name": "grep_files",
    "description": """Finds files whose contents match the pattern.
Uses ripgrep (rg) for fast searching.
Returns file paths sorted by modification time.""",
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regular expression pattern to search for",
            },
            "include": {
                "type": "string",
                "description": "Optional glob to filter which files are searched (e.g., '*.py', '*.{ts,tsx}')",
            },
            "path": {
                "type": "string",
                "description": "Directory or file path to search. Defaults to working directory.",
            },
            "limit": {
                "type": "number",
                "description": "Maximum number of file paths to return (default: 100)",
            },
        },
        "required": ["pattern"],
    },
}

# Apply patch tool
APPLY_PATCH_SPEC: dict[str, Any] = {
    "name": "apply_patch",
    "description": """Applies file patches to create, update, or delete files.

Patch format:
*** Begin Patch
*** Add File: <path>
+line to add
*** Update File: <path>
@@ context line
-old line
+new line
*** Delete File: <path>
*** End Patch

Rules:
- Use @@ with context to identify where to make changes
- Prefix new lines with + (even for new files)
- Prefix removed lines with -
- Use 3 lines of context before and after changes
- File paths must be relative, never absolute""",
    "parameters": {
        "type": "object",
        "properties": {
            "patch": {
                "type": "string",
                "description": "The patch content following the format described above",
            },
        },
        "required": ["patch"],
    },
}

# View image tool
VIEW_IMAGE_SPEC: dict[str, Any] = {
    "name": "view_image",
    "description": """View a local image from the filesystem.
Only use this if given a full filepath by the user, and the image isn't already attached.
Supported formats: PNG, JPEG, GIF, WebP, BMP.
The image will be loaded and attached to the conversation for analysis.""",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Local filesystem path to the image file",
            },
        },
        "required": ["path"],
    },
}

# Write file tool
WRITE_FILE_SPEC: dict[str, Any] = {
    "name": "write_file",
    "description": """Write content to a file.
Creates the file if it doesn't exist, or overwrites if it does.
Parent directories are created automatically.""",
    "parameters": {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to the file to write",
            },
            "content": {
                "type": "string",
                "description": "Content to write to the file",
            },
        },
        "required": ["file_path", "content"],
    },
}

# Create plan tool - spawns a sub-agent to generate an execution plan
CREATE_PLAN_SPEC: dict[str, Any] = {
    "name": "create_plan",
    "description": """Create an execution plan by spawning a planning sub-agent.
The sub-agent receives the FULL conversation context and generates a structured plan.
Call this ONCE at the beginning of a task to get a plan.
Then use update_plan() to update step statuses as you progress.

The plan will be written to ./agi/plan.md and injected into the conversation.""",
    "parameters": {
        "type": "object",
        "properties": {
            "context": {
                "type": "string",
                "description": "Optional additional context or constraints for the plan",
            },
        },
        "required": [],
    },
}

# Update plan tool - update step statuses as you progress
UPDATE_PLAN_SPEC: dict[str, Any] = {
    "name": "update_plan",
    "description": """Updates the task plan to track progress.
Use this after create_plan() to mark steps as completed or in_progress.
Format: each step has a status [pending], [in_progress], or [completed].""",
    "parameters": {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "description": {
                            "type": "string",
                            "description": "Short description of the step",
                        },
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed"],
                            "description": "Current status of the step",
                        },
                    },
                    "required": ["description", "status"],
                },
                "description": "List of plan steps with their status",
            },
            "explanation": {
                "type": "string",
                "description": "Optional explanation of why the plan changed",
            },
        },
        "required": ["steps"],
    },
}

# Hashline edit tool - content-addressable line editing
HASHLINE_EDIT_SPEC: dict[str, Any] = {
    "name": "hashline_edit",
    "description": """Edit files using content-addressable line hashes for stable, verifiable modifications.

Each line is tagged with a short hash (2-3 chars) like "1:a3|function hello() {".
This provides stable identifiers - reference lines by hash, not content or line numbers.

If the file changes since reading, the hash won't match and the edit is rejected.
This prevents corruption from concurrent modifications or stale context.

Operations:
- read: Read file with hashline format (e.g., "1:a3|content")
- replace: Replace line by hash ("replace line 2:f1 with 'new content'")
- insert_after: Insert after line with given hash
- insert_before: Insert before line with given hash
- delete: Delete line by hash
- replace_range: Replace lines from start_hash to end_hash
- batch: Apply multiple edits atomically (all succeed or none)

Example:
  Original: "1:a3|def hello():\n2:f1|  return 'world'\n3:0e|"
  Edit: replace line "2:f1" with "  return 'universe'"
  Result: "1:a3|def hello():\n2:b2|  return 'universe'\n3:0e|"

Benefits:
- No need to reproduce content as "anchor" - just use the hash
- Detects file changes automatically (hash mismatch)
- More reliable than line numbers (which shift)
- More precise than fuzzy matching""",
    "parameters": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["read", "replace", "insert_after", "insert_before", "delete", "replace_range", "batch"],
                "description": "The edit operation to perform",
            },
            "file_path": {
                "type": "string",
                "description": "Path to the file to edit",
            },
            "target_hash": {
                "type": "string",
                "description": "Hash of the target line (2-3 chars from hashline format)",
            },
            "target_line": {
                "type": "number",
                "description": "Optional line number hint for disambiguation when multiple lines have same hash",
            },
            "end_hash": {
                "type": "string",
                "description": "For replace_range: hash of the end line",
            },
            "end_line": {
                "type": "number",
                "description": "For replace_range: end line number hint",
            },
            "content": {
                "type": "string",
                "description": "New content for replace/insert operations",
            },
            "offset": {
                "type": "number",
                "description": "For read: starting line number (1-indexed, default: 1)",
            },
            "limit": {
                "type": "number",
                "description": "For read: maximum lines to return (default: 2000)",
            },
            "edits": {
                "type": "array",
                "description": "For batch: list of edit operations to apply atomically",
                "items": {"type": "object"},
            },
        },
        "required": ["operation", "file_path"],
    },
}

# Reasoning function - structured thinking for complex problems
REASONING_SPEC: dict[str, Any] = {
    "name": "reasoning",
    "description": """Call this function when you need to think through a complex observation or problem.

This provides structured reasoning to help you:
1. Analyze what you're observing
2. Generate hypotheses about the problem
3. Get recommended next actions
4. Identify risks and pitfalls

USE THIS WHEN:
- You're uncertain about what to do next
- You detect an error or unexpected behavior
- The task seems ambiguous or confusing
- You've tried multiple approaches without success
- You want to verify your understanding before acting

The function will:
- Analyze your observation
- Suggest what it might mean
- Recommend concrete actions
- Warn about potential risks

Example:
  You see: "git status shows deleted files but I didn't delete them"
  Call: reasoning(observation="git status shows deleted files...")
  Get back: analysis, hypotheses, recommended actions, risks

Then proceed with the recommended actions.""",
    "parameters": {
        "type": "object",
        "properties": {
            "observation": {
                "type": "string",
                "description": "What you observed or are thinking about. Be specific.",
            },
            "context": {
                "type": "object",
                "description": "Optional additional context (key-value pairs)",
            },
        },
        "required": ["observation"],
    },
}

# Web search tool - searches the internet using Firecrawl
WEB_SEARCH_SPEC: dict[str, Any] = {
    "name": "web_search",
    "description": """Search the web for information using Firecrawl.

Use this when you need to:
- Find documentation for unfamiliar technologies
- Look up error messages and solutions
- Research best practices and patterns
- Find examples of similar problems
- Get up-to-date information not available locally

Returns search results with titles, URLs, descriptions, and optionally full page content in markdown.""",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query string. Be specific for better results.",
            },
            "limit": {
                "type": "number",
                "description": "Maximum number of results to return (default: 5, max: 10)",
            },
        },
        "required": ["query"],
    },
}

# Spawn agent tool - launch a sub-agent to handle a specific task
SPAWN_AGENT_SPEC: dict[str, Any] = {
    "name": "spawn_agent",
    "description": """Spawn a specialized sub-agent to handle a specific task autonomously.

Each sub-agent makes an independent LLM call, writes its report to ./agi/<name>.md,
and returns the content. Use this to delegate analysis, review, or verification tasks.

Available agents:
- risk_evaluator: Analyzes instruction for traps, ambiguities, and risks
- plan_executor: Creates step-by-step execution plan
- checkpoint_analyzer: Analyzes progress and detects loops/issues
- completion_verifier: Verifies task is truly complete
- code_reviewer: Reviews code for bugs, security, best practices
- debug_assistant: Analyzes errors and suggests fixes

Example: spawn_agent(agent_name="code_reviewer", context="Review the changes in src/main.py: ...")""",
    "parameters": {
        "type": "object",
        "properties": {
            "agent_name": {
                "type": "string",
                "description": "Name of the agent to spawn (risk_evaluator, plan_executor, checkpoint_analyzer, completion_verifier, code_reviewer, debug_assistant)",
            },
            "context": {
                "type": "string",
                "description": "Context and task description for the agent. Be specific about what you want analyzed.",
            },
        },
        "required": ["agent_name", "context"],
    },
}

# Scrape URL tool - scrape a specific URL and get content as markdown
SCRAPE_URL_SPEC: dict[str, Any] = {
    "name": "scrape_url",
    "description": """Scrape a specific URL and retrieve its content as clean markdown.

Use this when you need to:
- Read the content of a specific web page
- Get documentation from a known URL
- Extract content from a page found via web_search
- Read articles, guides, or reference material

Returns the page content as markdown with metadata (title, description).""",
    "parameters": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The URL to scrape.",
            },
        },
        "required": ["url"],
    },
}

# All tool specs
TOOL_SPECS: dict[str, dict[str, Any]] = {
    "shell_command": SHELL_COMMAND_SPEC,
    "read_file": READ_FILE_SPEC,
    "write_file": WRITE_FILE_SPEC,
    "list_dir": LIST_DIR_SPEC,
    "grep_files": GREP_FILES_SPEC,
    "apply_patch": APPLY_PATCH_SPEC,
    "view_image": VIEW_IMAGE_SPEC,
    "create_plan": CREATE_PLAN_SPEC,
    "update_plan": UPDATE_PLAN_SPEC,
    "hashline_edit": HASHLINE_EDIT_SPEC,
    "reasoning": REASONING_SPEC,
    "web_search": WEB_SEARCH_SPEC,
    "scrape_url": SCRAPE_URL_SPEC,
    "spawn_agent": SPAWN_AGENT_SPEC,
}


def get_all_tools() -> list[dict[str, Any]]:
    """Get all tool specifications as a list.

    Returns:
        List of tool specification dicts
    """
    return list(TOOL_SPECS.values())


def get_tool_spec(name: str) -> dict[str, Any] | None:
    """Get a specific tool specification.

    Args:
        name: Name of the tool

    Returns:
        Tool specification dict or None if not found
    """
    return TOOL_SPECS.get(name)
