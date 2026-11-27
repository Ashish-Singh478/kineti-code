"""Generate compilable C++17 simulations from calculated physics metrics."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv(Path(__file__).resolve().with_name(".env"))

MAX_RATE_LIMIT_RETRIES = 3
RATE_LIMIT_WAIT_SECONDS = 1.0

_SYSTEM_PROMPT = """You generate a complete physics simulation in C++17.
Output ONLY compilable C++17 source code: no Markdown fences, explanations, or prose.
Use fixed time-step integration and print time, x, and y for every step to stdout.
Put the exact numeric values from the supplied physics JSON into clearly named constants
near the top of the source. Include bounce and restitution logic only when
num_bounces is greater than zero. Follow the user's additional requirements.
The source must contain int main() and compile with -std=c++17."""

_USER_PROMPT = """Physics metrics (use these exact values):
{physics_json}

User's simulation requirements:
{user_prompt}

{compiler_feedback}"""


def _response_text(response: Any) -> tuple[str, Any]:
    """Extract response text and finish metadata from a Gemini message."""
    content = getattr(response, "content", response)
    metadata = getattr(response, "response_metadata", {})
    if isinstance(content, str):
        return content, metadata
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                text_parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
            else:
                text = getattr(part, "text", None)
                if isinstance(text, str):
                    text_parts.append(text)
        return "".join(text_parts), metadata
    return "", metadata


def _log_invalid_response(raw_response: str, metadata: Any) -> None:
    """Print bounded model-output diagnostics for backend troubleshooting."""
    finish_reason = (
        metadata.get("finish_reason")
        if isinstance(metadata, dict)
        else getattr(metadata, "finish_reason", None)
    )
    print(
        "[llm_generator] Invalid Gemini response "
        f"(finish_reason={finish_reason!r})\n"
        f"First 500 characters:\n{raw_response[:500]}\n"
        f"Last 300 characters:\n{raw_response[-300:]}"
    )


def _clean_cpp(response: str, metadata: Any = None) -> str:
    """Extract only the C++ source from a model response."""
    code = response.strip()
    fenced = re.search(
        r"```(?:cpp|c\+\+)?\s*(.*?)```", code, flags=re.IGNORECASE | re.DOTALL
    )
    if fenced:
        code = fenced.group(1).strip()
    else:
        code = re.sub(r"^\s*```(?:cpp|c\+\+)?\s*", "", code, flags=re.IGNORECASE)
        code = re.sub(r"\s*```\s*$", "", code)
    if re.search(r"\bint\s+main\s*\(", code) is None:
        _log_invalid_response(response, metadata)
        print("[llm_generator] Failed check: r'\\bint\\s+main\\s*\\('")
        print(f"[llm_generator] Exact text tested:\n{code}")
        raise ValueError("The LLM response does not contain int main.")
    return code


def _compiler_error(code: str) -> str | None:
    """Return a compiler diagnostic, or None when g++ is unavailable/succeeds."""
    compiler = shutil.which("g++")
    if compiler is None:
        return None
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".cpp", encoding="utf-8", delete=False
        ) as source:
            source.write(code)
            temporary_path = source.name
        result = subprocess.run(
            [compiler, "-std=c++17", "-fsyntax-only", temporary_path],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode == 0:
            return None
        diagnostic = (result.stderr or result.stdout).strip()
        return diagnostic or "g++ rejected the generated source without diagnostics."
    except subprocess.TimeoutExpired:
        return "g++ syntax checking timed out after 30 seconds."
    finally:
        if temporary_path is not None:
            try:
                Path(temporary_path).unlink()
            except OSError:
                pass


def _is_rate_limited(error: Exception) -> bool:
    """Identify provider errors representing HTTP/resource status 429."""
    if getattr(error, "status_code", None) == 429:
        return True
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    return "429" in str(error) or "rate limit" in str(error).lower()


def _invoke_with_rate_limit_retry(chain: Any, values: dict[str, str]) -> Any:
    """Invoke the chain and retry rate-limit responses at most three times."""
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return chain.invoke(values)
        except Exception as exc:
            if not _is_rate_limited(exc) or attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            time.sleep(RATE_LIMIT_WAIT_SECONDS)
    raise RuntimeError("LLM invocation failed unexpectedly.")


def _invoke_and_clean(chain: Any, values: dict[str, str]) -> str:
    """Invoke Gemini and retry once when the response is empty or lacks main."""
    for attempt in range(2):
        response = _invoke_with_rate_limit_retry(chain, values)
        raw_response, metadata = _response_text(response)
        if raw_response.strip() and re.search(r"\bint\s+main\s*\(", raw_response):
            return _clean_cpp(raw_response, metadata)
        _log_invalid_response(raw_response, metadata)
        if attempt == 1:
            if not raw_response.strip():
                raise ValueError("The LLM response is empty.")
            raise ValueError("The LLM response does not contain int main.")
    raise RuntimeError("LLM response handling failed unexpectedly.")


def generate_cpp(physics: dict[str, Any], user_prompt: str) -> str:
    """Generate and syntax-check a C++17 simulation for the supplied metrics."""
    if not isinstance(physics, dict) or not physics:
        raise ValueError("physics must be a non-empty dictionary.")
    if not isinstance(user_prompt, str) or not user_prompt.strip():
        raise ValueError("user_prompt must be a non-empty string.")

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not configured.")
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    try:
        llm = ChatGoogleGenerativeAI(
            google_api_key=api_key,
            model=model_name,
            temperature=0,
            max_output_tokens=8192,
        )
        prompt = ChatPromptTemplate.from_messages(
            [("system", _SYSTEM_PROMPT), ("human", _USER_PROMPT)]
        )
        chain = prompt | llm
        physics_json = json.dumps(physics, sort_keys=True, separators=(",", ":"))
        code = _invoke_and_clean(
            chain,
            {
                "physics_json": physics_json,
                "user_prompt": user_prompt.strip(),
                "compiler_feedback": "",
            },
        )
        compiler_feedback = _compiler_error(code)
        if compiler_feedback is not None:
            code = _invoke_and_clean(
                chain,
                {
                    "physics_json": physics_json,
                    "user_prompt": user_prompt.strip(),
                    "compiler_feedback": (
                        "The first generated source failed g++ syntax checking. "
                        "Fix it and output the complete source again. Compiler "
                        f"diagnostic:\n{compiler_feedback}"
                    ),
                },
            )
            second_error = _compiler_error(code)
            if second_error is not None:
                raise RuntimeError(
                    f"Generated C++ failed syntax checking after one retry: {second_error}"
                )
        return code
    except (ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f"LLM C++ generation failed: {exc}") from exc


if __name__ == "__main__":
    from physics_engine import PhysicsCalculator
    from vision_engine import VisionTracker

    video = Path(__file__).resolve().parent / "test_video.mp4"
    tracker = VisionTracker()
    physics = PhysicsCalculator(tracker.track(video)).calculate()
    print(generate_cpp(physics, "Simulate the projectile and print each state."))