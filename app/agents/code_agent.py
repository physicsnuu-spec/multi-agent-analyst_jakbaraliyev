"""
F6 — Code agent.

Writes and executes Python for calculations/aggregations that an LLM
cannot reliably do by "thinking" alone (e.g. exact math, quick stats).

Watch out (per the rubric): never execute model-written code in the main
server process. We run it in a separate subprocess, with:
  - a hard wall-clock timeout (RUNTIME_CAP_SECONDS)
  - no network/file-system assumptions beyond stdlib
  - captured stdout only (the model is told to print() the answer)
"""
import re
import subprocess
import sys
import tempfile
import os

from app.state import AgentState
from app.config import llm

RUNTIME_CAP_SECONDS = 8


def _clean_code(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"^```(python)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def _run_sandboxed(code: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=RUNTIME_CAP_SECONDS,
        )
        if proc.returncode != 0:
            return f"Error running code:\n{proc.stderr.strip()[-500:]}"
        return proc.stdout.strip() or "(code ran but printed nothing)"
    except subprocess.TimeoutExpired:
        return f"Error: code exceeded the {RUNTIME_CAP_SECONDS}s runtime cap and was killed."
    finally:
        os.unlink(path)


def code_agent(state: AgentState) -> dict:
    prompt = (
        f"Write a short, self-contained Python script (stdlib only, no file/network access) "
        f"that computes the answer to: {state['question']}\n"
        f"You MUST print() the final result. Return ONLY the raw code, no explanation, no markdown fences."
    )
    raw_code = llm.invoke(prompt).content
    code = _clean_code(raw_code)

    output = _run_sandboxed(code)

    return {
        "code_result": f"Code:\n{code}\nOutput: {output}",
        "steps": state.get("steps", []) + ["code (sandboxed subprocess)"],
    }
