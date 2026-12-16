"""Core data types, error classes and exit codes for gpt-agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
EXIT_API = 3
EXIT_PROTOCOL = 4
EXIT_WORKSPACE = 5
EXIT_INCOMPLETE = 6
EXIT_TIMEOUT = 124
EXIT_INTERRUPTED = 130


class AgentError(Exception):
    """Base class for errors that map to a documented CLI exit code."""

    exit_code = EXIT_INTERNAL
    code = "internal_error"

    def __init__(self, message: str, *, code: Optional[str] = None):
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class UsageError(AgentError):
    exit_code = EXIT_USAGE
    code = "usage_error"


class APIError(AgentError):
    exit_code = EXIT_API
    code = "api_error"


class ProtocolError(AgentError):
    exit_code = EXIT_PROTOCOL
    code = "protocol_error"


class SessionError(AgentError):
    exit_code = EXIT_WORKSPACE
    code = "session_error"


class RequestTimeout(AgentError):
    exit_code = EXIT_TIMEOUT
    code = "timeout"


@dataclass
class AssistantTurn:
    content: Optional[str]
    finish_reason: Optional[str] = None
    usage: Optional[dict[str, Any]] = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class RunResult:
    status: str  # completed | incomplete | error | interrupted
    reason: str = ""
    answer: Optional[str] = None
    steps: int = 0
    usage: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None
    exit_code: int = EXIT_OK

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": self.status,
            "reason": self.reason,
            "answer": self.answer,
            "steps": self.steps,
            "usage": self.usage,
            "exit_code": self.exit_code,
        }
        if self.error is not None:
            data["error"] = self.error
        return data
