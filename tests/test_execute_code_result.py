# Copyright (c) 2025-2026 Datalayer, Inc.
#
# BSD 3-Clause License

"""What the code printed comes back once: as stdout, not also as an "output" twin."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from code_sandboxes.models import CodeError, Logs, OutputMessage
from code_sandboxes.models import ExecutionResult as Execution

from agent_codemode import server

PRINTED = "row\n" * 2000


def _execution(stdout: str = PRINTED, stderr: str = "", **kwargs: Any) -> Execution:
    return Execution(
        logs=Logs(
            stdout=[OutputMessage(line=stdout)] if stdout else [],
            stderr=[OutputMessage(line=stderr, error=True)] if stderr else [],
        ),
        **kwargs,
    )


class _Executor:
    _setup_done = True
    sandbox_client = None

    def __init__(self, execution: Execution | None = None, fail: bool = False) -> None:
        self.execution = execution or _execution()
        self.fail = fail

    async def execute(self, code: str, timeout: float = 30.0) -> Execution:
        if self.fail:
            raise RuntimeError("sandbox gone")
        return self.execution

    async def execute_skill(self, name: str, arguments: Any = None) -> Execution:
        return await self.execute(name)


async def _toolset_execute(executor: _Executor) -> dict[str, Any]:
    toolset_module = pytest.importorskip("agent_codemode.toolset")
    if not toolset_module.PYDANTIC_AI_AVAILABLE:
        pytest.skip("pydantic-ai is not installed")

    async def _executing(_: bool) -> None:
        return None

    fake = SimpleNamespace(_executor=executor, _set_runtime_executing=_executing)
    return await toolset_module.CodemodeToolset._execute_code(fake, "print('row')")


@pytest.mark.asyncio
async def test_the_toolset_answers_what_was_printed_once() -> None:
    result = await _toolset_execute(_Executor())

    assert result["stdout"] == PRINTED
    assert "output" not in result
    assert json.dumps(result).count("row") == PRINTED.count("row")


@pytest.mark.asyncio
async def test_the_toolset_keeps_stderr_and_the_code_error() -> None:
    execution = _execution(
        stdout="",
        stderr="Traceback ...",
        code_error=CodeError(name="ValueError", value="bad", traceback="Traceback ..."),
    )
    result = await _toolset_execute(_Executor(execution))

    assert result["success"] is False
    assert result["stderr"] == "Traceback ..."
    assert result["code_error"]
    assert result["error"]


@pytest.mark.asyncio
async def test_the_toolset_says_why_the_sandbox_failed() -> None:
    result = await _toolset_execute(_Executor(fail=True))

    assert result == {
        "success": False,
        "result": None,
        "stdout": "",
        "stderr": "",
        "execution_time": 0,
        "error": "sandbox gone",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handle, arguments",
    [
        (server.handle_execute_code, {"code": "print('row')"}),
        (server.handle_run_skill, {"name": "rows"}),
    ],
)
async def test_the_server_answers_what_was_printed_once(
    monkeypatch: pytest.MonkeyPatch, handle: Any, arguments: dict[str, Any]
) -> None:
    monkeypatch.setattr(server, "get_executor", lambda: _Executor())

    result = await handle(arguments)

    assert result["stdout"] == PRINTED
    assert "output" not in result
