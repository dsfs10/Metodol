"""Isolated repository workspaces (Git worktree or Docker container) and agent tools."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

MAX_TOOL_OUTPUT_CHARS = 12_000

TEST_COMMAND_RE = re.compile(
    r"(^|\s|&&|;|\|)(pytest|py\.test|tox|nosetests|python3?\s+-m\s+(pytest|unittest)|\.?/runtests\.py|python3?\s+.*runtests\.py)\b"
)
SYNTAX_OR_IMPORT_ERROR_RE = re.compile(
    r"(SyntaxError|IndentationError|TabError|ImportError|ModuleNotFoundError):"
)


def is_test_command(command: str) -> bool:
    return bool(TEST_COMMAND_RE.search(command))


@dataclass
class ToolExecutionResult:
    tool_name: str
    ok: bool
    output: str
    exit_code: int | None = None
    is_test_run: bool = False
    has_syntax_or_tool_error: bool = False


def _truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    omitted = len(text) - limit
    return f"{text[:half]}\n... [{omitted} characters omitted] ...\n{text[-half:]}"


class RepoWorkspace:
    """Base interface for an isolated repository checkout at a fixed base commit."""

    def __init__(self, repo_dir: Path, command_timeout: int = 120) -> None:
        self.repo_dir = repo_dir.resolve()
        self.command_timeout = command_timeout

    def _safe_path(self, relative_path: str) -> Path:
        candidate = (self.repo_dir / relative_path).resolve()
        try:
            candidate.relative_to(self.repo_dir)
        except ValueError as error:
            raise ValueError(f"caminho fora do repositório não permitido: {relative_path}") from error
        return candidate

    def run_shell(self, command: str) -> ToolExecutionResult:
        raise NotImplementedError

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> ToolExecutionResult:
        try:
            target = self._safe_path(path)
            if not target.is_file():
                return ToolExecutionResult(
                    tool_name="read_file",
                    ok=False,
                    output=f"Error: file not found: {path}",
                    has_syntax_or_tool_error=True,
                )
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, int(start_line))
            end = min(len(lines), max(start, int(end_line)))
            numbered = [f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)]
            header = f"File: {path} (lines {start}-{end} of {len(lines)})\n"
            return ToolExecutionResult(
                tool_name="read_file",
                ok=True,
                output=_truncate(header + "\n".join(numbered)),
            )
        except Exception as error:  # noqa: BLE001
            return ToolExecutionResult(
                tool_name="read_file",
                ok=False,
                output=f"Error reading {path}: {error}",
                has_syntax_or_tool_error=True,
            )

    def search_code(self, pattern: str, path: str = ".") -> ToolExecutionResult:
        try:
            target = self._safe_path(path)
            rel = str(target.relative_to(self.repo_dir))
            proc = subprocess.run(
                ["git", "grep", "-n", "-I", "-E", pattern, "--", rel],
                cwd=self.repo_dir,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0:
                return ToolExecutionResult(
                    tool_name="search_code",
                    ok=True,
                    output=_truncate(proc.stdout.strip() or "(no matches)"),
                    exit_code=0,
                )
            if proc.returncode == 1:
                return ToolExecutionResult(
                    tool_name="search_code",
                    ok=True,
                    output="(no matches)",
                    exit_code=1,
                )
            return ToolExecutionResult(
                tool_name="search_code",
                ok=False,
                output=_truncate(proc.stderr.strip() or f"git grep failed (exit {proc.returncode})"),
                exit_code=proc.returncode,
                has_syntax_or_tool_error=True,
            )
        except Exception as error:  # noqa: BLE001
            return ToolExecutionResult(
                tool_name="search_code",
                ok=False,
                output=f"Error searching code: {error}",
                has_syntax_or_tool_error=True,
            )

    def edit_file(self, path: str, old_text: str, new_text: str) -> ToolExecutionResult:
        try:
            target = self._safe_path(path)
            if not target.is_file():
                return ToolExecutionResult(
                    tool_name="edit_file",
                    ok=False,
                    output=f"Error: file not found: {path}",
                    has_syntax_or_tool_error=True,
                )
            content = target.read_text(encoding="utf-8")
            occurrences = content.count(old_text)
            if occurrences == 0:
                return ToolExecutionResult(
                    tool_name="edit_file",
                    ok=False,
                    output=f"Error: old_text not found in {path}. Verify exact indentation and lines.",
                    has_syntax_or_tool_error=True,
                )
            if occurrences > 1:
                return ToolExecutionResult(
                    tool_name="edit_file",
                    ok=False,
                    output=(
                        f"Error: old_text matched {occurrences} times in {path}. "
                        "Provide more surrounding context so the match is unique."
                    ),
                    has_syntax_or_tool_error=True,
                )
            updated = content.replace(old_text, new_text, 1)
            target.write_text(updated, encoding="utf-8")
            return ToolExecutionResult(
                tool_name="edit_file",
                ok=True,
                output=f"Successfully updated {path}.",
            )
        except Exception as error:  # noqa: BLE001
            return ToolExecutionResult(
                tool_name="edit_file",
                ok=False,
                output=f"Error editing {path}: {error}",
                has_syntax_or_tool_error=True,
            )

    def get_patch(self) -> str:
        proc = subprocess.run(
            ["git", "diff"],
            cwd=self.repo_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout

    def diff_stat(self) -> str:
        proc = subprocess.run(
            ["git", "diff", "--stat"],
            cwd=self.repo_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() or "(no uncommitted changes)"

    def cleanup(self) -> None:
        pass


class LocalGitWorkspace(RepoWorkspace):
    """Isolated temporary git worktree checked out at exact base_commit."""

    def __init__(
        self,
        repository: str,
        base_commit: str,
        cache_dir: Path,
        command_timeout: int = 120,
        source_repo_path: Path | None = None,
    ) -> None:
        self.repository = repository
        self.base_commit = base_commit
        self.cache_dir = cache_dir
        self._temp_dir = Path(tempfile.mkdtemp(prefix="sup_exp_wt_"))
        self._mirror_dir = self._ensure_repo_cache(repository, cache_dir, source_repo_path)

        subprocess.run(
            ["git", "-C", str(self._mirror_dir), "worktree", "add", "--detach", str(self._temp_dir), base_commit],
            check=True,
            capture_output=True,
            text=True,
        )
        super().__init__(self._temp_dir, command_timeout=command_timeout)

    @staticmethod
    def _ensure_repo_cache(repository: str, cache_dir: Path, source_repo_path: Path | None) -> Path:
        if source_repo_path is not None:
            return source_repo_path.resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe_name = repository.replace("/", "__")
        repo_path = cache_dir / safe_name
        if not repo_path.exists():
            url = f"https://github.com/{repository}.git"
            subprocess.run(["git", "clone", "--bare", url, str(repo_path)], check=True)
        return repo_path

    def run_shell(self, command: str) -> ToolExecutionResult:
        test_run = is_test_command(command)
        try:
            proc = subprocess.run(
                ["bash", "-lc", command],
                cwd=self.repo_dir,
                capture_output=True,
                text=True,
                timeout=self.command_timeout,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            combined = proc.stdout
            if proc.stderr:
                combined = f"{combined}\n[stderr]\n{proc.stderr}" if combined else proc.stderr
            has_syntax_err = bool(SYNTAX_OR_IMPORT_ERROR_RE.search(combined))
            return ToolExecutionResult(
                tool_name="run_shell",
                ok=(proc.returncode == 0),
                output=_truncate(f"[exit_code={proc.returncode}]\n{combined.strip()}"),
                exit_code=proc.returncode,
                is_test_run=test_run,
                has_syntax_or_tool_error=has_syntax_err,
            )
        except subprocess.TimeoutExpired:
            return ToolExecutionResult(
                tool_name="run_shell",
                ok=False,
                output=f"Error: command timed out after {self.command_timeout}s: {command}",
                exit_code=124,
                is_test_run=test_run,
                has_syntax_or_tool_error=True,
            )

    def cleanup(self) -> None:
        subprocess.run(
            ["git", "-C", str(self._mirror_dir), "worktree", "remove", "--force", str(self._temp_dir)],
            capture_output=True,
            check=False,
        )
        if self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)


class DockerWorkspace(LocalGitWorkspace):
    """Containerized execution workspace: edits mounted worktree, executes commands in Docker."""

    def __init__(
        self,
        repository: str,
        base_commit: str,
        cache_dir: Path,
        docker_image: str = "python:3.11-slim",
        command_timeout: int = 120,
        source_repo_path: Path | None = None,
    ) -> None:
        super().__init__(
            repository=repository,
            base_commit=base_commit,
            cache_dir=cache_dir,
            command_timeout=command_timeout,
            source_repo_path=source_repo_path,
        )
        self.docker_image = docker_image
        self.container_id = self._start_container()

    def _start_container(self) -> str:
        proc = subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--network",
                "none",
                "-v",
                f"{self.repo_dir}:/workspace",
                "-w",
                "/workspace",
                self.docker_image,
                "sleep",
                "infinity",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()

    def run_shell(self, command: str) -> ToolExecutionResult:
        test_run = is_test_command(command)
        try:
            proc = subprocess.run(
                ["docker", "exec", self.container_id, "bash", "-lc", command],
                capture_output=True,
                text=True,
                timeout=self.command_timeout,
            )
            combined = proc.stdout
            if proc.stderr:
                combined = f"{combined}\n[stderr]\n{proc.stderr}" if combined else proc.stderr
            has_syntax_err = bool(SYNTAX_OR_IMPORT_ERROR_RE.search(combined))
            return ToolExecutionResult(
                tool_name="run_shell",
                ok=(proc.returncode == 0),
                output=_truncate(f"[exit_code={proc.returncode}]\n{combined.strip()}"),
                exit_code=proc.returncode,
                is_test_run=test_run,
                has_syntax_or_tool_error=has_syntax_err,
            )
        except subprocess.TimeoutExpired:
            return ToolExecutionResult(
                tool_name="run_shell",
                ok=False,
                output=f"Error: container command timed out after {self.command_timeout}s: {command}",
                exit_code=124,
                is_test_run=test_run,
                has_syntax_or_tool_error=True,
            )

    def cleanup(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.container_id], capture_output=True, check=False)
        super().cleanup()
