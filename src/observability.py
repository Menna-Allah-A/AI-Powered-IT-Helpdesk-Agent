"""Minimal logging and measurement for agent runs.

Every employee message produces ONE JSON line in logs/events.jsonl with the
agent path, tool calls, number of agent steps (about one LLM call each),
latency and any error. Console logging is left untouched.
"""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from llama_index.core.agent.workflow import AgentInput, ToolCall

LOG_FILE = Path("logs/events.jsonl")

logger = logging.getLogger("helpdesk")


def setup_logging(log_file=LOG_FILE):
    """Send the 'helpdesk' logger to a JSONL file (replaces old handlers)."""
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False  # keep these lines out of the console


def _write_event(event):
    logger.info(json.dumps(event, ensure_ascii=False))


async def run_agent_logged(agent, message, *, label, **run_kwargs):
    """Run an agent or workflow exactly like agent.run(), and log one event.

    label      -> which system is running, e.g. "coordinator" or "swarm"
    run_kwargs -> passed through unchanged (memory=..., ctx=...)
    """
    started = time.perf_counter()
    agent_path = []   # agent names in the order they took a step
    tool_calls = []
    llm_steps = 0
    error = None

    handler = agent.run(user_msg=message, **run_kwargs)

    try:
        async for event in handler.stream_events():
            if isinstance(event, AgentInput):
                llm_steps += 1
                if not agent_path or agent_path[-1] != event.current_agent_name:
                    agent_path.append(event.current_agent_name)
            elif isinstance(event, ToolCall):
                tool_calls.append(event.tool_name)

        return await handler

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise

    finally:
        _write_event({
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "label": label,
            "message": message[:200],
            "agent_path": agent_path,
            "handoffs": max(len(agent_path) - 1, 0),
            "tool_calls": tool_calls,
            "llm_steps": llm_steps,
            "latency_s": round(time.perf_counter() - started, 2),
            "status": "error" if error else "ok",
            "error": error,
        })
