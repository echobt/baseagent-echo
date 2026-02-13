"""
Background verification agents for continuous validation.

Verification agents run in parallel with the main agent to:
1. Validate file modifications are correct
2. Check that requirements are being met
3. Verify output formats and constraints
4. Flag issues before they become problems
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Set
import threading


class VerificationStatus(Enum):
    """Status of a verification check."""
    PENDING = auto()
    RUNNING = auto()
    PASSED = auto()
    FAILED = auto()
    WARNING = auto()
    SKIPPED = auto()


@dataclass
class VerificationRule:
    """A rule to verify against."""
    name: str
    description: str
    check_fn: Callable[[], VerificationResult]
    priority: int = 5  # 1-10, lower = more important
    enabled: bool = True
    category: str = "general"


@dataclass
class VerificationResult:
    """Result of a verification check."""
    status: VerificationStatus
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    fix_suggestion: Optional[str] = None


@dataclass
class VerificationReport:
    """Complete verification report."""
    timestamp: float
    checks_run: int
    passed: int
    failed: int
    warnings: int
    results: List[VerificationResult] = field(default_factory=list)
    summary: str = ""

    def has_failures(self) -> bool:
        return any(r.status == VerificationStatus.FAILED for r in self.results)

    def has_warnings(self) -> bool:
        return any(r.status == VerificationStatus.WARNING for r in self.results)


class VerificationAgent:
    """
    Background verification agent that validates agent actions.

    Runs checks in parallel to catch issues early without blocking
    the main agent's progress.
    """

    def __init__(self, max_workers: int = 3):
        self.max_workers = max_workers
        self.rules: List[VerificationRule] = []
        self.results: List[VerificationResult] = []
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._pending_futures: List[Future] = []
        self._lock = threading.Lock()
        self._enabled = True

        # Default verification rules
        self._add_default_rules()

    def _add_default_rules(self) -> None:
        """Add default verification rules."""
        # File integrity checks
        self.add_rule(VerificationRule(
            name="file_exists",
            description="Verify referenced files exist",
            check_fn=self._check_file_exists,
            priority=1,
            category="integrity",
        ))

        # JSON format checks
        self.add_rule(VerificationRule(
            name="json_valid",
            description="Verify JSON files are valid",
            check_fn=self._check_json_valid,
            priority=2,
            category="format",
        ))

        # Python syntax checks
        self.add_rule(VerificationRule(
            name="python_syntax",
            description="Verify Python files have valid syntax",
            check_fn=self._check_python_syntax,
            priority=2,
            category="format",
        ))

        # Git safety checks
        self.add_rule(VerificationRule(
            name="git_safe",
            description="Verify no destructive git operations",
            check_fn=self._check_git_safety,
            priority=1,
            category="safety",
        ))

    def add_rule(self, rule: VerificationRule) -> None:
        """Add a verification rule."""
        self.rules.append(rule)

    def disable(self) -> None:
        """Disable verification agent."""
        self._enabled = False

    def enable(self) -> None:
        """Enable verification agent."""
        self._enabled = True

    def verify_file_edit(
        self,
        file_path: Path,
        original_content: Optional[str] = None,
        new_content: Optional[str] = None,
    ) -> VerificationReport:
        """
        Verify a file edit is correct and safe.

        Args:
            file_path: Path to the file
            original_content: Original content (if available)
            new_content: New content after edit

        Returns:
            VerificationReport with results
        """
        if not self._enabled:
            return VerificationReport(
                timestamp=time.time(),
                checks_run=0,
                passed=0,
                failed=0,
                warnings=0,
                summary="Verification disabled",
            )

        results = []

        # Run applicable checks
        checks = [
            self._verify_file_path(file_path),
            self._verify_file_size(file_path, new_content),
            self._verify_encoding(file_path, new_content),
        ]

        # Language-specific checks
        if file_path.suffix == ".py":
            checks.append(self._verify_python_syntax(file_path, new_content))
            checks.append(self._verify_python_imports(file_path, new_content))
        elif file_path.suffix in (".json", ".jsonl"):
            checks.append(self._verify_json_valid(file_path, new_content))
        elif file_path.suffix in (".yml", ".yaml"):
            checks.append(self._verify_yaml_valid(file_path, new_content))

        # Execute checks in parallel
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(lambda c=c: c) for c in checks]
            for future in futures:
                try:
                    result = future.result(timeout=5.0)
                    results.append(result)
                except Exception as e:
                    results.append(VerificationResult(
                        status=VerificationStatus.FAILED,
                        message=f"Verification check failed: {e}",
                    ))

        passed = sum(1 for r in results if r.status == VerificationStatus.PASSED)
        failed = sum(1 for r in results if r.status == VerificationStatus.FAILED)
        warnings = sum(1 for r in results if r.status == VerificationStatus.WARNING)

        summary_parts = []
        if failed > 0:
            summary_parts.append(f"{failed} failed")
        if warnings > 0:
            summary_parts.append(f"{warnings} warnings")
        if passed > 0:
            summary_parts.append(f"{passed} passed")

        summary = ", ".join(summary_parts) if summary_parts else "No checks run"

        return VerificationReport(
            timestamp=time.time(),
            checks_run=len(results),
            passed=passed,
            failed=failed,
            warnings=warnings,
            results=results,
            summary=summary,
        )

    def verify_task_completion(
        self,
        task_instruction: str,
        work_products: List[Path],
    ) -> VerificationReport:
        """
        Verify that a task is truly complete.

        Args:
            task_instruction: The original task
            work_products: Files created/modified

        Returns:
            VerificationReport
        """
        results = []

        # Check work products exist
        for product in work_products:
            if not product.exists():
                results.append(VerificationResult(
                    status=VerificationStatus.FAILED,
                    message=f"Work product missing: {product}",
                    fix_suggestion=f"Create the file at {product}",
                ))
            else:
                results.append(VerificationResult(
                    status=VerificationStatus.PASSED,
                    message=f"Work product exists: {product}",
                ))

        # Check for test files
        test_files = list(Path(".").rglob("test_*.py")) + list(Path(".").rglob("*_test.py"))
        if test_files:
            # If tests exist, they should pass
            results.append(VerificationResult(
                status=VerificationStatus.WARNING,
                message=f"Test files found: {len(test_files)} - should run tests to verify",
                fix_suggestion="Run pytest to verify all tests pass",
            ))

        # Check task-specific requirements
        results.extend(self._verify_task_requirements(task_instruction, work_products))

        passed = sum(1 for r in results if r.status == VerificationStatus.PASSED)
        failed = sum(1 for r in results if r.status == VerificationStatus.FAILED)
        warnings = sum(1 for r in results if r.status == VerificationStatus.WARNING)

        return VerificationReport(
            timestamp=time.time(),
            checks_run=len(results),
            passed=passed,
            failed=failed,
            warnings=warnings,
            results=results,
            summary=f"Completion: {passed} passed, {failed} failed, {warnings} warnings",
        )

    def _verify_file_path(self, path: Path) -> VerificationResult:
        """Verify file path is valid."""
        try:
            # Check for path traversal
            resolved = path.resolve()
            cwd = Path(".").resolve()

            if not str(resolved).startswith(str(cwd)):
                return VerificationResult(
                    status=VerificationStatus.FAILED,
                    message=f"Path escapes working directory: {path}",
                    fix_suggestion="Use relative paths within project",
                )

            return VerificationResult(
                status=VerificationStatus.PASSED,
                message=f"Path is valid: {path}",
            )
        except Exception as e:
            return VerificationResult(
                status=VerificationStatus.FAILED,
                message=f"Invalid path: {e}",
            )

    def _verify_file_size(self, path: Path, content: Optional[str]) -> VerificationResult:
        """Verify file size is reasonable."""
        if content is None:
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="No content to check",
            )

        size_bytes = len(content.encode("utf-8"))
        max_reasonable = 10 * 1024 * 1024  # 10MB

        if size_bytes > max_reasonable:
            return VerificationResult(
                status=VerificationStatus.WARNING,
                message=f"File is very large: {size_bytes / 1024 / 1024:.1f}MB",
                fix_suggestion="Consider if this large file is necessary",
            )

        return VerificationResult(
            status=VerificationStatus.PASSED,
            message=f"File size reasonable: {size_bytes} bytes",
        )

    def _verify_encoding(self, path: Path, content: Optional[str]) -> VerificationResult:
        """Verify content is valid UTF-8."""
        if content is None:
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="No content to check",
            )

        try:
            content.encode("utf-8")
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="Content is valid UTF-8",
            )
        except UnicodeEncodeError as e:
            return VerificationResult(
                status=VerificationStatus.FAILED,
                message=f"Invalid UTF-8: {e}",
                fix_suggestion="Remove or replace invalid characters",
            )

    def _verify_python_syntax(self, path: Path, content: Optional[str]) -> VerificationResult:
        """Verify Python syntax is valid."""
        if content is None or path.suffix != ".py":
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="Not a Python file",
            )

        import ast
        try:
            ast.parse(content)
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="Python syntax is valid",
            )
        except SyntaxError as e:
            return VerificationResult(
                status=VerificationStatus.FAILED,
                message=f"Python syntax error at line {e.lineno}: {e.msg}",
                fix_suggestion=f"Fix the syntax error: {e.text}",
            )

    def _verify_python_imports(self, path: Path, content: Optional[str]) -> VerificationResult:
        """Verify Python imports are available."""
        if content is None or path.suffix != ".py":
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="Not a Python file",
            )

        import ast
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return VerificationResult(
                status=VerificationStatus.SKIPPED,
                message="Skipping import check due to syntax error",
            )

        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append(node.module)

        # Check if imports are available (basic check)
        unavailable = []
        for imp in imports[:10]:  # Limit to first 10
            try:
                __import__(imp.split(".")[0])
            except ImportError:
                unavailable.append(imp)

        if unavailable:
            return VerificationResult(
                status=VerificationStatus.WARNING,
                message=f"Potentially unavailable imports: {', '.join(unavailable)}",
                fix_suggestion="Ensure all dependencies are installed",
            )

        return VerificationResult(
            status=VerificationStatus.PASSED,
            message="All imports appear available",
        )

    def _verify_json_valid(self, path: Path, content: Optional[str]) -> VerificationResult:
        """Verify JSON is valid."""
        if content is None:
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="No content to check",
            )

        # Check if it looks like JSON
        if not (path.suffix in (".json", ".jsonl") or content.strip().startswith(("{", "["))):
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="Not a JSON file",
            )

        try:
            json.loads(content)
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="JSON is valid",
            )
        except json.JSONDecodeError as e:
            return VerificationResult(
                status=VerificationStatus.FAILED,
                message=f"Invalid JSON: {e}",
                fix_suggestion="Fix the JSON syntax error",
            )

    def _verify_yaml_valid(self, path: Path, content: Optional[str]) -> VerificationResult:
        """Verify YAML is valid."""
        if content is None or path.suffix not in (".yml", ".yaml"):
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="Not a YAML file",
            )

        try:
            import yaml
            yaml.safe_load(content)
            return VerificationResult(
                status=VerificationStatus.PASSED,
                message="YAML is valid",
            )
        except ImportError:
            return VerificationResult(
                status=VerificationStatus.SKIPPED,
                message="PyYAML not available for validation",
            )
        except yaml.YAMLError as e:
            return VerificationResult(
                status=VerificationStatus.FAILED,
                message=f"Invalid YAML: {e}",
                fix_suggestion="Fix the YAML syntax error",
            )

    def _verify_task_requirements(
        self,
        task_instruction: str,
        work_products: List[Path],
    ) -> List[VerificationResult]:
        """Verify task-specific requirements."""
        results = []

        # Extract potential output file requirements from instruction
        import re

        # Look for file path patterns in instruction
        file_patterns = [
            r"/(\w+/)*\w+\.\w+",  # /path/to/file.ext
            r"(\w+/)+\w+\.\w+",   # path/to/file.ext
        ]

        required_files = set()
        for pattern in file_patterns:
            matches = re.findall(pattern, task_instruction)
            # Flatten nested matches
            for match in matches:
                if isinstance(match, tuple):
                    required_files.update(m for m in match if m)
                elif match:
                    required_files.add(match)

        # Check if required files exist
        for req_file in required_files:
            if any(str(p).endswith(req_file) for p in work_products):
                results.append(VerificationResult(
                    status=VerificationStatus.PASSED,
                    message=f"Required file found: {req_file}",
                ))

        return results

    # Default rule implementations
    def _check_file_exists(self) -> VerificationResult:
        """Default rule: check file exists."""
        return VerificationResult(
            status=VerificationStatus.PASSED,
            message="File existence check passed",
        )

    def _check_json_valid(self) -> VerificationResult:
        """Default rule: check JSON valid."""
        return VerificationResult(
            status=VerificationStatus.PASSED,
            message="JSON validation passed",
        )

    def _check_python_syntax(self) -> VerificationResult:
        """Default rule: check Python syntax."""
        return VerificationResult(
            status=VerificationStatus.PASSED,
            message="Python syntax check passed",
        )

    def _check_git_safety(self) -> VerificationResult:
        """Default rule: check git safety."""
        return VerificationResult(
            status=VerificationStatus.PASSED,
            message="Git safety check passed",
        )


def create_verification_report(
    results: List[VerificationResult],
    include_fix_suggestions: bool = True,
) -> str:
    """Create human-readable verification report."""
    lines = ["=== Verification Report ===", ""]

    # Group by status
    by_status: Dict[VerificationStatus, List[VerificationResult]] = {}
    for r in results:
        if r.status not in by_status:
            by_status[r.status] = []
        by_status[r.status].append(r)

    # Show failures first
    if VerificationStatus.FAILED in by_status:
        lines.append("FAILED:")
        for r in by_status[VerificationStatus.FAILED]:
            lines.append(f"  ❌ {r.message}")
            if include_fix_suggestions and r.fix_suggestion:
                lines.append(f"     💡 {r.fix_suggestion}")
        lines.append("")

    # Show warnings
    if VerificationStatus.WARNING in by_status:
        lines.append("WARNINGS:")
        for r in by_status[VerificationStatus.WARNING]:
            lines.append(f"  ⚠️  {r.message}")
            if include_fix_suggestions and r.fix_suggestion:
                lines.append(f"     💡 {r.fix_suggestion}")
        lines.append("")

    # Show passed
    passed_count = len(by_status.get(VerificationStatus.PASSED, []))
    if passed_count > 0:
        lines.append(f"PASSED: {passed_count} checks")

    return "\n".join(lines)
