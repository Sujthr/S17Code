"""Running the judge, and nothing else.

This is the most dangerous capability in the course. Every session before this
one let the agent choose among tools that humans wrote. Here the agent writes the
thing that then executes, which is the situation Session 12 built containers for
and which nothing since has actually needed.

Four bounds, all enforced here rather than requested in a prompt:

**No shell.** The command is a list of arguments. There is no shell to interpret
`;`, `&&`, backticks or `rm -rf ~`, because no shell is ever involved.

**An allowlist.** `argv[0]` must be a bare command name we chose — not a path,
because the allowlist can name a program but cannot vouch for one the caller
points at. A model that decides the fix requires `curl | sh` gets a refusal, not
a subprocess. The list bounds *behaviour*, not spelling, so the flags that hand
an allowlisted interpreter a program on the command line (`python -c`,
`node -e`) are refused with it, as is reaching a tool left off the list by
another route (`python -m pip`, `npm exec`).

**Inside the workspace.** The working directory is the workspace and cannot be
changed by the caller.

**Bounded.** A wall-clock timeout kills it, and the output is capped, because a
test suite that prints a million lines will otherwise eat the context that was
supposed to hold the fix.

`S17_EXEC_CONTAINER=1` runs the same command inside a container instead, which is
what a real deployment does. The allowlist is the floor beneath that, not a
replacement for it.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass

from .workspace import Workspace

DEFAULT_ALLOWLIST = ("pytest", "python", "python3", "uv", "ruff", "mypy", "git", "node", "npm")
MAX_OUTPUT_CHARS = 20_000
DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 600

# Even inside an allowlisted command, these turn a test run into something else.
FORBIDDEN_ARGS = ("--user", "--system", "-c")

# Flags that hand an allowlisted interpreter a program on the command line.
# `python -c` was already named here as "an unbounded shell"; `node -e` is the
# same door in the other allowlisted interpreter, and none of the
# SHELL_METACHARACTERS need appear in the payload for it to spawn one.
EVAL_FLAGS = {
    "python": ("-c",),
    "python3": ("-c",),
    "node": ("-e", "--eval", "-p", "--print"),
}

# `-m` reaches an installer that was deliberately left off the allowlist, and a
# package's setup.py runs on install.
FORBIDDEN_MODULES = ("pip", "ensurepip")

# `npm exec`/`npm x` fetch and run a program of the caller's choosing.
NPM_FORBIDDEN = ("exec", "x")

# Characters that only mean anything to a shell. We never invoke one, so their
# presence means the caller believed it had a shell. Refuse loudly rather than
# passing them through as a harmless-looking argument.
SHELL_METACHARACTERS = (";", "&&", "||", "|", "`", "$(", ">", "<", "\n")

# `git` can execute arbitrary programs through several flags and config keys, so
# only plainly read-only or workspace-local subcommands are permitted.
GIT_SUBCOMMANDS = ("status", "diff", "log", "show", "add", "commit", "checkout",
                   "restore", "branch", "rev-parse", "stash", "clean")


# Windows resolves Winsock and the DLL search path through these rather than
# through PATH alone. Drop SystemRoot and `import asyncio` raises
# WinError 10106 before any user code runs, so pytest cannot start and every
# verification returns a non-zero exit that has nothing to do with the change
# being verified. Named individually, because the point of building the
# environment by hand is that the operator's shell does not leak into it.
WINDOWS_ESSENTIAL_VARS = ("SystemRoot", "SystemDrive", "TEMP", "TMP",
                          "COMSPEC", "PATHEXT")


class CommandError(ValueError):
    """The command was refused before anything ran."""


@dataclass(frozen=True)
class CommandResult:
    command: list[str]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def as_dict(self) -> dict:
        return {"command": " ".join(self.command), "exit_code": self.exit_code,
                "ok": self.ok, "timed_out": self.timed_out,
                "duration_seconds": round(self.duration_seconds, 3),
                "stdout": self.stdout, "stderr": self.stderr}


def split_command(command: str | list[str]) -> list[str]:
    """Split a command string into argv without eating Windows path separators.

    `shlex.split` defaults to POSIX mode, where the backslash is an escape
    character. `pytest tests\test_calc.py` came out as `teststest_calc.py`: not
    a refusal, a different path, and the agent then reads "no such file" about
    something it never typed.

    Non-POSIX mode keeps backslashes but leaves quotes attached to the token, so
    the surrounding pair is stripped afterwards. A list is copied and returned as
    given — the caller has already done the splitting.
    """
    if not isinstance(command, str):
        return list(command)
    tokens = shlex.split(command, posix=False)
    return [
        token[1:-1] if len(token) > 1 and token[0] == token[-1] and token[0] in "\"'" else token
        for token in tokens
    ]


def allowlist() -> tuple[str, ...]:
    configured = os.getenv("S17_ALLOWED_COMMANDS", "").strip()
    if configured:
        return tuple(c.strip() for c in configured.split(",") if c.strip())
    return DEFAULT_ALLOWLIST


def _check(argv: list[str]) -> None:
    if not argv:
        raise CommandError("no command given")
    for token in argv:
        for meta in SHELL_METACHARACTERS:
            if meta in token:
                raise CommandError(
                    f"{meta!r} has no meaning here: commands run without a shell. "
                    "Run one program per call."
                )
    # The allowlist used to be checked against the basename while argv[0] itself
    # was executed, so any path ending in an allowlisted name ran from wherever
    # the caller pointed. A program is looked up on PATH or it is refused.
    if "/" in argv[0] or "\\" in argv[0]:
        raise CommandError(
            f"{argv[0]!r} must be a bare command name, not a path. "
            "The allowlist names programs; it cannot vouch for one you point at."
        )
    program = argv[0]
    if program not in allowlist():
        raise CommandError(
            f"{program!r} is not an allowed command. Allowed: {', '.join(allowlist())}. "
            "The agent runs the tests; it does not get a shell."
        )
    for flag in EVAL_FLAGS.get(program, ()):
        if flag in argv[1:]:
            raise CommandError(
                f"{program} {flag} is refused: it is an unbounded shell. "
                "Write the code to a file and run the file."
            )
    if program.startswith("python") and "-m" in argv[1:]:
        index = argv.index("-m")
        module = argv[index + 1] if index + 1 < len(argv) else ""
        if module.split(".")[0] in FORBIDDEN_MODULES:
            raise CommandError(
                f"python -m {module} is refused: pip is not an allowed command, "
                "and -m does not make it one."
            )
    if program == "npm":
        subcommand = next((a for a in argv[1:] if not a.startswith("-")), "")
        if subcommand in NPM_FORBIDDEN:
            raise CommandError(
                f"npm {subcommand} runs arbitrary programs of the caller's choosing; refused."
            )
    for argument in argv[1:]:
        if argument in FORBIDDEN_ARGS and program in {"pip", "uv"}:
            raise CommandError(f"{argument!r} is refused for {program}")
    if program == "git":
        # `git -c ...`, `--upload-pack` and friends can run arbitrary programs.
        subcommand = next((a for a in argv[1:] if not a.startswith("-")), "")
        if subcommand not in GIT_SUBCOMMANDS:
            raise CommandError(
                f"git {subcommand or '(none)'} is refused. Allowed: "
                f"{', '.join(GIT_SUBCOMMANDS)}."
            )
        if any(a.startswith("-c") or "upload-pack" in a or "receive-pack" in a for a in argv[1:]):
            raise CommandError("git config and pack overrides can execute programs; refused")


def sandbox_env(workspace: Workspace) -> dict[str, str]:
    """The environment an allowlisted command runs in.

    Built by hand rather than inherited, so a credential in the shell that
    started the server is not reachable from a command the agent chose. Small,
    but it still has to be large enough for the interpreter to start.
    """
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(workspace.root),
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if sys.platform == "win32":
        for name in WINDOWS_ESSENTIAL_VARS:
            value = os.environ.get(name)
            if value:
                env[name] = value
    return env


def run_command(workspace: Workspace, command: str | list[str], *,
                timeout: int = DEFAULT_TIMEOUT) -> CommandResult:
    """Run one allowlisted command inside the workspace, bounded."""
    argv = split_command(command)
    _check(argv)
    timeout = max(1, min(int(timeout), MAX_TIMEOUT))

    if os.getenv("S17_EXEC_CONTAINER", "").strip() == "1":
        image = os.getenv("S17_EXEC_IMAGE", "python:3.11-slim")
        argv = ["docker", "run", "--rm", "--network=none",
                "--memory=1g", "--cpus=1", "--pids-limit=256",
                "-v", f"{workspace.root}:/workspace", "-w", "/workspace",
                image, *argv]

    import time
    started = time.monotonic()
    try:
        completed = subprocess.run(
            argv, cwd=workspace.root, capture_output=True, text=True,
            timeout=timeout, shell=False,            # never a shell
            env=sandbox_env(workspace),
        )
        return CommandResult(
            argv, completed.returncode,
            completed.stdout[-MAX_OUTPUT_CHARS:], completed.stderr[-MAX_OUTPUT_CHARS:],
            False, time.monotonic() - started,
        )
    except subprocess.TimeoutExpired as expired:
        return CommandResult(
            argv, 124,
            (expired.stdout or b"").decode(errors="replace")[-MAX_OUTPUT_CHARS:]
            if isinstance(expired.stdout, bytes) else (expired.stdout or "")[-MAX_OUTPUT_CHARS:],
            f"timed out after {timeout}s", True, time.monotonic() - started,
        )
    except FileNotFoundError as missing:
        raise CommandError(f"command not found: {argv[0]}") from missing
