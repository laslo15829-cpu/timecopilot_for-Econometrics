"""One call in a new Python process, stopped at a time limit.

The optional models run there: a neural network or a foundation model cannot be
stopped inside this process, and a GPU already used here works there too.

`python -c` rather than `multiprocessing`: the user's script is not run again
in the new process (it needs no `if __name__ == "__main__"` guard), and a
process that dies, for lack of memory for example, ends the call at once.
"""

import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cloudpickle

_COMMAND = "from timecopilot.evaluation.process import _child; _child()"


def call_until(seconds: float, function: Callable, *args) -> Any:
    """`function(*args)`, computed in a new process.

    Raises:
        TimeoutError: The call did not end within `seconds`; it is stopped.
        RuntimeError: The process died without an answer.
        Exception: What `function` raised.
    """
    if seconds <= 0:
        raise TimeoutError
    with tempfile.TemporaryDirectory() as folder:
        call, answer = Path(folder, "call.pkl"), Path(folder, "answer.pkl")
        call.write_bytes(cloudpickle.dumps((function, args)))
        env = os.environ | {"PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        try:
            done = subprocess.run(
                [sys.executable, "-c", _COMMAND, str(call), str(answer)],
                env=env,
                stdin=subprocess.DEVNULL,
                timeout=seconds,
            )
        except subprocess.TimeoutExpired:
            raise TimeoutError from None
        if not answer.exists():
            raise RuntimeError(f"its process stopped (exit code {done.returncode})")
        ok, value = cloudpickle.loads(answer.read_bytes())
    if not ok:
        raise value
    return value


def _child() -> None:
    """The new process: read the call, write what it returns or raises."""
    call, answer = map(Path, sys.argv[1:])
    try:
        function, args = cloudpickle.loads(call.read_bytes())
        result = cloudpickle.dumps((True, function(*args)))
    except Exception as error:  # noqa: BLE001 - raised again by call_until
        try:
            result = cloudpickle.dumps((False, error))
            cloudpickle.loads(result)
        except Exception:  # noqa: BLE001 - an error that cannot be sent as is
            result = cloudpickle.dumps(
                (False, RuntimeError(f"{type(error).__name__}: {error}"))
            )
    answer.write_bytes(result)
