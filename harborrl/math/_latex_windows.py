"""Bound one Windows math_verify call without its unpicklable spawn target."""
import json
import subprocess
import sys
from contextlib import redirect_stdout

# One deadline for interpreter startup, both parses and comparison.
_TIMEOUT_SECONDS = 15


def verify_windows(response, reference):
    request = json.dumps({"response": response, "reference": reference}).encode("ascii")
    try:
        # run kills and waits for the child before raising TimeoutExpired.
        child = subprocess.run(
            [sys.executable, __file__], input=request, capture_output=True, timeout=_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"math_latex_v1 timed out after {_TIMEOUT_SECONDS}s") from exc
    except OSError as exc:
        raise ValueError(f"math_latex_v1 could not start Python verifier: {exc}") from exc
    if child.returncode:
        lines = child.stderr.decode("utf-8", errors="replace").splitlines()
        detail = lines[-1][:500] if lines else "no error details"
        raise ValueError(f"math_latex_v1 verifier failed (exit {child.returncode}): {detail}")
    try:
        result = json.loads(child.stdout)
    except (ValueError, RecursionError) as exc:
        raise ValueError("math_latex_v1 verifier returned invalid JSON") from exc
    if result == [None, None]:
        return None, None
    if not (isinstance(result, list) and len(result) == 2 and isinstance(result[0], bool)
            and isinstance(result[1], str) and len(result[1]) <= 100):
        raise ValueError("math_latex_v1 verifier returned an invalid result")
    return result


def _score(response, reference):
    try:
        from math_verify import parse, verify
    except ImportError as exc:
        raise ImportError(f"math_latex_v1 requires the math_verify package: {exc}") from exc

    # Only the parent enforces the deadline. Surface library errors separately
    # from a successful parse that extracted no answer.
    gold = parse("$" + reference.strip() + "$", parsing_timeout=None, raise_on_error=True)
    answer = parse(response, parsing_timeout=None, raise_on_error=True)
    if not gold or not answer:
        return None, None
    correct = verify(gold, answer, timeout_seconds=None, raise_on_error=True)
    extracted = answer[0] if isinstance(answer, list) else answer
    return bool(correct), str(extracted)[:100]


if __name__ == "__main__":
    request = json.load(sys.stdin.buffer)
    with redirect_stdout(sys.stderr):
        result = _score(request["response"], request["reference"])
    print(json.dumps(result))
